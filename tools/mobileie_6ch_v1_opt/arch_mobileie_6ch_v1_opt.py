#!/usr/bin/env python3
"""Progressive V1-Based MobileIE-6Ch Ablation Architecture (Steps 1 -> 2 -> 3 / 4).

Built strictly on top of the proven `MobileIE-6Ch V1` multi-scale reparameterized feature
encoder-decoder (`1x <-> H/2 <-> H/4 <-> H/8 (+H/32)`), systematically incorporating untried
strengths from previously benchmarked models while preserving 100% pure single-branch `Conv2d`
deployment (`0` BatchNorms after `.slim()`, Opset-13 static ONNX, Hexagon HTP & Orin TRT native):

  - Step 1 (`step=1`): V1 Backbone + L3IE-YUV/HVI-CIDNet YUV Decoupling & YLAFA Y-Guided Chroma
                       Restoration + FastLLVE/Zero-DCE/SCI Strictly Monotonic Smooth Curve Head
                       (mathematically incapable of carving blotchy ink-black shadows or blackening
                       255 headlights, while removing yellow-brown/purple floor mud).
  - Step 2 (`step=2`): Step 1 + Multinex Multi-Cue Illumination Prior Stack `[R, G, B, Y, V_max, Span]`
                       (zero division, preserving surviving single-channel steps in <6 DN extreme dark)
                       + Strengthened 3-Block `1x` Full-Resolution Directional Detail Trunk (`c1=20`).
  - Step 3 (`step=3`): Step 2 + SNR-Aware Explicit Spatial SNR & Impulse Prior Gate (gating `1x`
                       short-range texture vs `H/2..H/8` long-range denoised context without 39M
                       Transformer) + DarkIR / L3IE-YUV Multi-Dilation `[d=1, 2, 4]` Anti-2DNR-Clump
                       Context at `H/2` & `H/4`.
  - Step 4 (`step=4`): Same `step=3` deployment architecture trained with offline Frozen VGG-19
                       perceptual texture loss + `[1.6..8.5 DN]` extreme-dark Stage-4 calibration.
"""
from __future__ import annotations

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
V1_DIR = os.path.abspath(os.path.join(THIS_DIR, "../mobileie_6ch"))
if V1_DIR not in sys.path:
    sys.path.insert(0, V1_DIR)

from arch_mobileie_6ch import MBRConv5, MBRConv3, MBRConv1, LinearFST, LinearFSTS


class SafeHDPA(nn.Module):
    """Hierarchical Dual-Path Attention with BN-free 1x1 global channel branch (zero B=1/small-batch drift)."""

    def __init__(self, channels: int, rep_scale: int = 4, slim: bool = False):
        super().__init__()
        self.att_g = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1, 1, 0),
            nn.Sigmoid(),
        )
        if slim:
            self.att_l = nn.Sequential(
                nn.Conv2d(1, channels, 3, 1, 1),
                nn.Sigmoid(),
            )
        else:
            self.att_l = nn.Sequential(
                MBRConv3(1, channels, rep_scale=rep_scale),
                nn.Sigmoid(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        if h % 32 == 0 and w % 32 == 0:
            g_in = F.avg_pool2d(x, 32, 32)
        elif h % 8 == 0 and w % 8 == 0:
            g_in = F.avg_pool2d(x, 8, 8)
        else:
            g_in = x
        xg = self.att_g(g_in) * x
        max_out, _ = torch.max(xg, dim=1, keepdim=True)
        return xg * self.att_l(max_out)


class MultiDilationContext(nn.Module):
    """DarkIR / L3IE-YUV inspired parallel dilation (d=1, 2, 4) pure Conv2d context block (zero FFT / zero MatMul)."""

    def __init__(self, channels: int):
        super().__init__()
        self.dw1 = nn.Conv2d(channels, channels, 3, 1, 1, dilation=1, groups=channels)
        self.dw2 = nn.Conv2d(channels, channels, 3, 1, 2, dilation=2, groups=channels)
        self.dw4 = nn.Conv2d(channels, channels, 3, 1, 4, dilation=4, groups=channels)
        self.pw = nn.Conv2d(channels * 3, channels, 1, 1, 0)
        self.act = nn.PReLU(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([self.dw1(x), self.dw2(x), self.dw4(x)], dim=1)
        return x + self.act(self.pw(cat))


class YLAFAChromaHead(nn.Module):
    """L3IE-YUV inspired Y-Guided Local-Aware Frequency Attention for half-res Chrominance (Cb, Cr)."""

    def __init__(self, y_ch_h2: int, ctx_ch_h8: int, uv_ch: int = 16, rep_scale: int = 4, slim: bool = False, use_v1_step1_bias: bool = False):
        super().__init__()
        self.use_v1_step1_bias = use_v1_step1_bias
        Conv3 = (lambda ic, oc: nn.Conv2d(ic, oc, 3, 1, 1)) if slim else (lambda ic, oc: MBRConv3(ic, oc, rep_scale=rep_scale))
        Conv1 = (lambda ic, oc: nn.Conv2d(ic, oc, 1, 1, 0)) if slim else (lambda ic, oc: MBRConv1(ic, oc, rep_scale=rep_scale))

        # H/8 coarse dark AWB color-cast neutralizer (kills ET yellow-brown/green mud & Lijing purple mud)
        self.awb_h8 = Conv3(ctx_ch_h8, 2)

        # H/2 Y-guided frequency-separated UV restoration
        self.uv_in = Conv3(2, uv_ch)
        self.uv_act = nn.PReLU(uv_ch)
        self.y_guide = Conv1(y_ch_h2, uv_ch * 2)
        self.lf_refine = Conv3(uv_ch, uv_ch)
        self.lf_act = nn.PReLU(uv_ch)
        self.hf_gate = Conv3(uv_ch * 2, uv_ch)
        self.uv_out = Conv3(uv_ch, 4)  # 2 channels UV attenuation gate + 2 channels clean UV residual

    def forward(self, cb_in: torch.Tensor, cr_in: torch.Tensor, d2_y: torch.Tensor, e8_ctx: torch.Tensor):
        h, w = cb_in.shape[-2:]
        uv_full = torch.cat([cb_in, cr_in], dim=1)
        uv_h2 = F.avg_pool2d(uv_full, 2, 2)

        # Coarse H/8 dark AWB de-cast shift
        awb_shift_h8 = 0.14 * torch.tanh(self.awb_h8(e8_ctx))
        awb_shift_h2 = F.interpolate(awb_shift_h8, size=uv_h2.shape[-2:], mode="bilinear", align_corners=False)
        uv_corr_h2 = uv_h2 + awb_shift_h2

        # Separate H/2 UV features into low-freq tone & high-freq chroma noise
        u0 = self.uv_act(self.uv_in(uv_corr_h2))
        u_lf = F.avg_pool2d(u0, 5, 1, 2, count_include_pad=False)
        u_hf = u0 - u_lf

        yg_lf, yg_hf = self.y_guide(d2_y).chunk(2, dim=1)
        clean_lf = self.lf_act(self.lf_refine(u_lf + 0.5 * yg_lf))
        # Y edges gate genuine object color boundaries while suppressing flat-floor chroma speckles
        gate_hf = torch.sigmoid(self.hf_gate(torch.cat([u_hf, yg_hf], dim=1)))
        u_fused = clean_lf + u_hf * gate_hf

        uv_ctrl = self.uv_out(u_fused)
        keep_bias = 1.0 if self.use_v1_step1_bias else 0.0
        keep_h2 = torch.sigmoid(uv_ctrl[:, :2] + keep_bias)
        res_scale = 0.10 if self.use_v1_step1_bias else 0.12
        res_h2 = res_scale * torch.tanh(uv_ctrl[:, 2:])

        uv_clean_h2 = uv_corr_h2 * keep_h2 + res_h2
        uv_out = F.interpolate(uv_clean_h2, size=(h, w), mode="bilinear", align_corners=False)
        return uv_out[:, 0:1], uv_out[:, 1:2], awb_shift_h8


def extract_input_priors(x: torch.Tensor, step: int):
    """Compute exact BT.601 YCbCr + optional Multinex V_max/Span & SNR-Aware local SNR priors (pure standard ops)."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b

    if step == 1:
        inp = x
        snr_priors = None
        return inp, y, cb, cr, snr_priors

    # Step >= 2: Multinex IlluminationExtractor non-division cues (V_max & Chroma Span)
    vmax = torch.maximum(r, torch.maximum(g, b))
    vmin = torch.minimum(r, torch.minimum(g, b))
    span = vmax - vmin
    inp = torch.cat([x, y, vmax, span], dim=1)  # 6 channels

    if step == 2:
        return inp, y, cb, cr, None

    # Step >= 3: SNR-Aware explicit local SNR map + isolated hot-pixel impulse indicator
    vm_lp3 = F.avg_pool2d(vmax, 3, 1, 1, count_include_pad=False)
    vm_lp5 = F.avg_pool2d(vmax, 5, 1, 2, count_include_pad=False)
    y_lp5 = F.avg_pool2d(y, 5, 1, 2, count_include_pad=False)

    # Local structural deviation vs calibrated dark ISP noise floor -> smooth SNR in [0, 1]
    struct_dev = (vm_lp3 - vm_lp5).abs() + 0.5 * (vmax - vm_lp3).abs()
    noise_sigma = 0.012 + 0.05 * torch.clamp(y_lp5, 0.0, 0.25)
    snr_map = torch.clamp(struct_dev / noise_sigma, 0.0, 2.0) * 0.5

    # Isolated 1-px hot/dead spike indicator: large |vmax - vm_lp3| when surrounding 3x3->5x5 is flat
    spike_excess = F.relu((vmax - vm_lp3).abs() - 2.2 * (vm_lp3 - vm_lp5).abs() - 0.015)
    impulse_map = torch.clamp(spike_excess * 12.0, 0.0, 1.0)
    snr_priors = torch.cat([snr_map, impulse_map, y_lp5], dim=1)  # 3 channels
    return inp, y, cb, cr, snr_priors


def apply_monotonic_curve_and_reconstruct(
    y_in: torch.Tensor,
    curve5_h8: torch.Tensor,
    y_heads_1x: torch.Tensor,
    cb_out: torch.Tensor,
    cr_out: torch.Tensor,
    h: int,
    w: int,
):
    """FastLLVE / Zero-DCE / SCI 4-stage strictly monotonic curve (up to 13.6x true contrast!) + 255 lamp lock."""
    c_sm = F.avg_pool2d(curve5_h8, 3, 1, 1, count_include_pad=False)
    c_up = F.interpolate(c_sm, size=(h, w), mode="bilinear", align_corners=False)

    if curve5_h8.shape[1] == 4:
        a1 = -0.18 + 1.10 * torch.sigmoid(c_up[:, 0:1])
        a2 = -0.18 + 1.10 * torch.sigmoid(c_up[:, 1:2])
        a3 = -0.18 + 1.10 * torch.sigmoid(c_up[:, 2:3])
        toe = 0.14 * torch.sigmoid(c_up[:, 3:4] - 1.2)
        delta_pre = 0.055 * torch.tanh(y_heads_1x[:, 0:1])
        y_clean = torch.clamp(y_in + delta_pre, 0.0, 1.0)
        y1 = y_clean + a1 * y_clean * (1.0 - y_clean)
        y2 = y1 + a2 * y1 * (1.0 - y1)
        y3 = y2 + a3 * y2 * (1.0 - y2)
        y_base = torch.clamp(y3 + toe * (1.0 - y3) * (1.0 - y3), 0.0, 1.0)
        raw_det = torch.tanh(y_heads_1x[:, 1:2])
        neg_lim = 0.045 + 0.095 * torch.clamp(y_in * 8.0, 0.0, 1.0)
        delta_post = torch.where(raw_det >= 0.0, 0.14 * raw_det, neg_lim * raw_det)
        lamp_keep = 1.0 - torch.clamp((y_in - 0.90) / 0.09, 0.0, 1.0)
        delta_post = delta_post * (1.0 - 0.75 * (1.0 - lamp_keep))
        y_out = torch.clamp(y_base + delta_post, 0.0, 1.0)
        r = y_out + 1.402 * cr_out
        g = y_out - 0.344136 * cb_out - 0.714136 * cr_out
        b = y_out + 1.772 * cb_out
        return torch.clamp(torch.cat([r, g, b], dim=1), 0.0, 1.0), y_base, delta_pre, delta_post, a1 + a2 + a3, toe

    # 4 stages with a_i in [-0.16, +0.92] -> max dark slope (1.92)^4 = 13.6x while derivative >= (0.08)^4 > 0 everywhere!
    a1 = -0.16 + 1.08 * torch.sigmoid(c_up[:, 0:1])
    a2 = -0.16 + 1.08 * torch.sigmoid(c_up[:, 1:2])
    a3 = -0.16 + 1.08 * torch.sigmoid(c_up[:, 2:3])
    a4 = -0.16 + 1.08 * torch.sigmoid(c_up[:, 3:4])
    # Gentle non-negative dark shadow-toe in [0.0, 0.085] (prevents dead-black pits without gray fog contrast washout!)
    toe = 0.085 * torch.sigmoid(c_up[:, 4:5] - 1.2)

    # Pure white 255 headlight core lock (y_in > 0.88 smoothly locks delta_pre & delta_post -> 0 so 255 stays 255!)
    lamp_lock = 1.0 - torch.clamp((y_in - 0.88) / 0.10, 0.0, 1.0)

    # 1. Pre-curve feature-based de-clumping & hot-pixel cleanup on Y_in
    delta_pre = (0.050 * torch.tanh(y_heads_1x[:, 0:1])) * lamp_lock
    y_clean = torch.clamp(y_in + delta_pre, 0.0, 1.0)

    # 2. 4-stage strictly monotonic quadratic exposure curve
    y1 = y_clean + a1 * y_clean * (1.0 - y_clean)
    y2 = y1 + a2 * y1 * (1.0 - y1)
    y3 = y2 + a3 * y2 * (1.0 - y2)
    y4 = y3 + a4 * y3 * (1.0 - y3)
    y_base = torch.clamp(y4 + toe * (1.0 - y4) * (1.0 - y4), 0.0, 1.0)

    # 3. Post-curve multi-scale feature detail refinement with asymmetric dark-shadow protection
    raw_det = torch.tanh(y_heads_1x[:, 1:2])
    neg_lim = 0.055 + 0.095 * torch.clamp(y_in * 8.0, 0.0, 1.0)
    delta_post = (0.16 * F.relu(raw_det) - neg_lim * F.relu(-raw_det)) * lamp_lock

    y_out = torch.clamp(y_base + delta_post, 0.0, 1.0)

    # Lock saturated pure-white 255 headlight cores against chroma AWB drift too so min(R,G,B)=255!
    cb_use = cb_out * lamp_lock
    cr_use = cr_out * lamp_lock
    r = y_out + 1.402 * cr_use
    g = y_out - 0.344136 * cb_use - 0.714136 * cr_use
    b = y_out + 1.772 * cb_use
    rgb_out = torch.clamp(torch.cat([r, g, b], dim=1), 0.0, 1.0)
    return rgb_out, y_base, delta_pre, delta_post, a1 + a2 + a3 + a4, toe


class MobileIE6ChV1Opt(nn.Module):
    """Training-time Multi-Branch Reparameterized V1-Opt Network supporting Steps 1, 2, and 3/4."""

    def __init__(
        self,
        step: int = 1,
        c1: int | None = None,
        c2: int = 24,
        c3: int = 36,
        c4: int = 44,
        c_ctx: int = 16,
        c_head: int = 20,
        rep_scale: int = 4,
    ):
        super().__init__()
        assert step in (1, 2, 3, 4)
        self.arch_step = min(step, 3)  # Step 4 uses Step 3 architecture + perceptual/extreme-dark training
        if c1 is None:
            c1 = 16 if self.arch_step == 1 else 20
        in_ch = 3 if self.arch_step == 1 else 6
        self.cfg = (self.arch_step, c1, c2, c3, c4, c_ctx, c_head)
        self.unshuffle = nn.PixelUnshuffle(2)

        # 1. Full-resolution 1x directional detail trunk
        self.head_5x5 = MBRConv5(in_ch, c1, rep_scale=rep_scale)
        self.head_act = nn.PReLU(c1)
        self.head_fst = LinearFST(MBRConv3(c1, c1, rep_scale=rep_scale), c1)
        self.head_act2 = nn.PReLU(c1)

        if self.arch_step >= 2:
            # Multinex-inspired deepened zero-downsampling 1x full-resolution residual blocks
            self.hr_blk2 = LinearFST(MBRConv5(c1, c1, rep_scale=rep_scale), c1)
            self.hr_act2 = nn.PReLU(c1)
            self.hr_blk3 = LinearFST(MBRConv3(c1, c1, rep_scale=rep_scale), c1)
            self.hr_act3 = nn.PReLU(c1)
            self.hr_hdpa = SafeHDPA(c1, rep_scale=rep_scale, slim=False)

        # 2. Scale H/2
        self.s2_in = MBRConv3(12 + c1, c2, rep_scale=rep_scale)
        self.s2_act = nn.PReLU(c2)
        self.s2_fst = LinearFST(MBRConv3(c2, c2, rep_scale=rep_scale), c2)
        self.s2_act2 = nn.PReLU(c2)
        if self.arch_step >= 3:
            self.s2_dil = MultiDilationContext(c2)

        # 3. Scale H/4
        self.s4_in = MBRConv3(c2, c3, rep_scale=rep_scale)
        self.s4_act = nn.PReLU(c3)
        self.s4_fst = LinearFST(MBRConv3(c3, c3, rep_scale=rep_scale), c3)
        self.s4_act2 = nn.PReLU(c3)
        if self.arch_step >= 3:
            self.s4_dil = MultiDilationContext(c3)

        # 4. Scale H/8 + H/32 global context
        self.s8_in = MBRConv3(c3, c4, rep_scale=rep_scale)
        self.s8_act = nn.PReLU(c4)
        self.s8_fst = LinearFST(MBRConv3(c4, c4, rep_scale=rep_scale), c4)
        self.s8_act2 = nn.PReLU(c4)

        self.ctx32_down = MBRConv3(c4, c_ctx, rep_scale=rep_scale)
        self.ctx32_act = nn.PReLU(c_ctx)
        self.ctx32_up = MBRConv1(c_ctx, c4, rep_scale=rep_scale)
        self.s8_hdpa = SafeHDPA(c4, rep_scale=rep_scale, slim=False)

        curve_ch = 4 if self.arch_step == 1 else 5
        self.s8_curve4 = MBRConv3(c4, curve_ch, rep_scale=rep_scale)

        # 5. Multi-scale feature decoder H/8 -> H/4 -> H/2
        self.up4_proj = MBRConv1(c4, c3, rep_scale=rep_scale)
        self.dec4 = MBRConv3(c3, c3, rep_scale=rep_scale)
        self.dec4_act = nn.PReLU(c3)

        self.up2_proj = MBRConv1(c3, c2, rep_scale=rep_scale)
        self.dec2 = MBRConv3(c2, c2, rep_scale=rep_scale)
        self.dec2_act = nn.PReLU(c2)

        # YLAFA Y-Guided Half-Res Chroma Restoration Head
        self.ylafa_uv = YLAFAChromaHead(c2, c4, uv_ch=16, rep_scale=rep_scale, slim=False, use_v1_step1_bias=(self.arch_step == 1))

        # 6. SNR-Aware Explicit Spatial Gate (Step >= 3) + 1x Feature Fusion & Luminance Detail Head
        if self.arch_step >= 3:
            self.snr_gate = nn.Sequential(
                MBRConv3(3 + c1, c1, rep_scale=rep_scale),
                nn.Sigmoid(),
            )
            self.ctx_gate = nn.Sequential(
                MBRConv3(3 + c2, c2, rep_scale=rep_scale),
                nn.Sigmoid(),
            )

        self.fuse_1x = MBRConv3(c1 + c2, c_head, rep_scale=rep_scale)
        self.fuse_act = nn.PReLU(c_head)
        self.hdpa_1x = SafeHDPA(c_head, rep_scale=rep_scale, slim=False)
        self.tail_y2 = MBRConv3(c_head, 2, rep_scale=rep_scale)

        self._init_heads()

    def _init_heads(self):
        with torch.no_grad():
            nn.init.zeros_(self.s8_curve4.conv_out.weight)
            if self.arch_step == 1:
                self.s8_curve4.conv_out.bias.copy_(torch.tensor([0.2, 0.2, 0.0, -1.5]))
            else:
                self.s8_curve4.conv_out.bias.copy_(torch.tensor([0.2, 0.2, 0.1, 0.0, -1.5]))
            nn.init.zeros_(self.tail_y2.conv_out.weight)
            nn.init.zeros_(self.tail_y2.conv_out.bias)
            nn.init.zeros_(self.ylafa_uv.awb_h8.conv_out.weight)
            nn.init.zeros_(self.ylafa_uv.awb_h8.conv_out.bias)
            nn.init.zeros_(self.ylafa_uv.uv_out.conv_out.weight)
            nn.init.zeros_(self.ylafa_uv.uv_out.conv_out.bias)

    def forward_full(self, x: torch.Tensor):
        h, w = x.shape[-2:]
        inp, y_in, cb_in, cr_in, snr_priors = extract_input_priors(x, self.arch_step)

        # 1x stream
        f1_0 = self.head_act(self.head_5x5(inp))
        f1 = self.head_act2(f1_0 + self.head_fst(f1_0))
        if self.arch_step >= 2:
            f1 = self.hr_act2(f1 + self.hr_blk2(f1))
            f1 = self.hr_act3(f1 + self.hr_blk3(f1))
            f1 = self.hr_hdpa(f1)

        # H/2 stream
        x_un = self.unshuffle(x)
        e2 = self.s2_act(self.s2_in(torch.cat([x_un, F.avg_pool2d(f1, 2, 2)], dim=1)))
        e2 = self.s2_act2(e2 + self.s2_fst(e2))
        if self.arch_step >= 3:
            e2 = self.s2_dil(e2)

        # H/4 stream
        e4 = self.s4_act(self.s4_in(F.avg_pool2d(e2, 2, 2)))
        e4 = self.s4_act2(e4 + self.s4_fst(e4))
        if self.arch_step >= 3:
            e4 = self.s4_dil(e4)

        # H/8 + H/32 stream
        e8 = self.s8_act(self.s8_in(F.avg_pool2d(e4, 2, 2)))
        e8 = self.s8_act2(e8 + self.s8_fst(e8))
        c32 = self.ctx32_up(self.ctx32_act(self.ctx32_down(F.avg_pool2d(e8, 4, 4))))
        e8 = self.s8_hdpa(e8 + F.interpolate(c32, size=e8.shape[-2:], mode="bilinear", align_corners=False))

        curve4_h8 = self.s8_curve4(e8)

        # Multi-scale decoder H/8 -> H/4 -> H/2
        u4 = F.interpolate(e8, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.dec4_act(self.dec4(self.up4_proj(u4) + e4))

        u2 = F.interpolate(d4, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2_act(self.dec2(self.up2_proj(u2) + e2))

        # YLAFA Y-guided chrominance restoration
        cb_out, cr_out, awb_shift = self.ylafa_uv(cb_in, cr_in, d2, e8)

        # 1x fusion (with optional SNR-Aware explicit spatial gating)
        u1 = F.interpolate(d2, size=(h, w), mode="bilinear", align_corners=False)
        if self.arch_step >= 3:
            g_short = self.snr_gate(torch.cat([snr_priors, f1], dim=1))
            g_long = self.ctx_gate(torch.cat([snr_priors, u1], dim=1))
            # SNR-Aware attenuation in dead <4 DN / impulse zones; full 1x detail in textured zones!
            snr_allow = torch.clamp(snr_priors[:, 0:1] * 1.6 + snr_priors[:, 2:3] * 6.0, 0.12, 1.0) * (
                1.0 - 0.75 * snr_priors[:, 1:2]
            )
            f1_use = f1 * (0.15 + 1.15 * g_short) * snr_allow
            u1_use = u1 * (0.60 + 0.85 * g_long)
        else:
            f1_use, u1_use = f1, u1

        f_out = self.hdpa_1x(self.fuse_act(self.fuse_1x(torch.cat([f1_use, u1_use], dim=1))))
        y_heads_1x = self.tail_y2(f_out)

        rgb_out, y_base, delta_pre, delta_post, alpha_sum, toe = apply_monotonic_curve_and_reconstruct(
            y_in, curve4_h8, y_heads_1x, cb_out, cr_out, h, w
        )
        return {
            "rgb": rgb_out,
            "y_base": y_base,
            "delta_pre": delta_pre,
            "delta_post": delta_post,
            "alpha_sum": alpha_sum,
            "toe": toe,
            "awb_shift": awb_shift,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_full(x)["rgb"]

    def slim(self) -> "MobileIE6ChV1OptSlim":
        """Collapse all MBRConv5/MBRConv3/MBRConv1 + BN branches into single standard Conv2d layers."""
        self.eval()
        net_slim = MobileIE6ChV1OptSlim(*self.cfg).to(next(self.parameters()).device)
        sd = net_slim.state_dict()
        for name, mod in self.named_modules():
            if isinstance(mod, (MBRConv5, MBRConv3, MBRConv1)):
                w_key = f"{name}.weight"
                b_key = f"{name}.bias"
                if w_key in sd:
                    w, b = mod.slim()
                    sd[w_key] = w
                    sd[b_key] = b
            elif isinstance(mod, LinearFST):
                sd[f"{name}.w_lin"] = mod.w_lin.detach().clone()
                sd[f"{name}.weight1"] = mod.weight1.detach().clone()
                sd[f"{name}.weight2"] = mod.weight2.detach().clone()
                sd[f"{name}.bias"] = mod.bias.detach().clone()
            elif isinstance(mod, nn.PReLU):
                sd[f"{name}.weight"] = mod.weight.detach().clone()
            elif isinstance(mod, nn.Conv2d):
                w_key = f"{name}.weight"
                b_key = f"{name}.bias"
                if w_key in sd:
                    sd[w_key] = mod.weight.detach().clone()
                    if mod.bias is not None and b_key in sd:
                        sd[b_key] = mod.bias.detach().clone()
        net_slim.load_state_dict(sd, strict=True)
        net_slim.eval()
        return net_slim


class MobileIE6ChV1OptSlim(nn.Module):
    """Inference-time pure single-branch Conv2d deployment model (0 BatchNorms, Opset-13 ONNX native)."""

    def __init__(
        self,
        arch_step: int = 1,
        c1: int = 16,
        c2: int = 24,
        c3: int = 36,
        c4: int = 44,
        c_ctx: int = 16,
        c_head: int = 20,
    ):
        super().__init__()
        self.arch_step = arch_step
        self.cfg = (arch_step, c1, c2, c3, c4, c_ctx, c_head)
        in_ch = 3 if arch_step == 1 else 6
        self.unshuffle = nn.PixelUnshuffle(2)

        self.head_5x5 = nn.Conv2d(in_ch, c1, 5, 1, 2)
        self.head_act = nn.PReLU(c1)
        self.head_fst = LinearFSTS(nn.Conv2d(c1, c1, 3, 1, 1), c1)
        self.head_act2 = nn.PReLU(c1)

        if arch_step >= 2:
            self.hr_blk2 = LinearFSTS(nn.Conv2d(c1, c1, 5, 1, 2), c1)
            self.hr_act2 = nn.PReLU(c1)
            self.hr_blk3 = LinearFSTS(nn.Conv2d(c1, c1, 3, 1, 1), c1)
            self.hr_act3 = nn.PReLU(c1)
            self.hr_hdpa = SafeHDPA(c1, slim=True)

        self.s2_in = nn.Conv2d(12 + c1, c2, 3, 1, 1)
        self.s2_act = nn.PReLU(c2)
        self.s2_fst = LinearFSTS(nn.Conv2d(c2, c2, 3, 1, 1), c2)
        self.s2_act2 = nn.PReLU(c2)
        if arch_step >= 3:
            self.s2_dil = MultiDilationContext(c2)

        self.s4_in = nn.Conv2d(c2, c3, 3, 1, 1)
        self.s4_act = nn.PReLU(c3)
        self.s4_fst = LinearFSTS(nn.Conv2d(c3, c3, 3, 1, 1), c3)
        self.s4_act2 = nn.PReLU(c3)
        if arch_step >= 3:
            self.s4_dil = MultiDilationContext(c3)

        self.s8_in = nn.Conv2d(c3, c4, 3, 1, 1)
        self.s8_act = nn.PReLU(c4)
        self.s8_fst = LinearFSTS(nn.Conv2d(c4, c4, 3, 1, 1), c4)
        self.s8_act2 = nn.PReLU(c4)

        self.ctx32_down = nn.Conv2d(c4, c_ctx, 3, 1, 1)
        self.ctx32_act = nn.PReLU(c_ctx)
        self.ctx32_up = nn.Conv2d(c_ctx, c4, 1, 1, 0)
        self.s8_hdpa = SafeHDPA(c4, slim=True)

        self.s8_curve4 = nn.Conv2d(c4, 4 if arch_step == 1 else 5, 3, 1, 1)

        self.up4_proj = nn.Conv2d(c4, c3, 1, 1, 0)
        self.dec4 = nn.Conv2d(c3, c3, 3, 1, 1)
        self.dec4_act = nn.PReLU(c3)

        self.up2_proj = nn.Conv2d(c3, c2, 1, 1, 0)
        self.dec2 = nn.Conv2d(c2, c2, 3, 1, 1)
        self.dec2_act = nn.PReLU(c2)

        self.ylafa_uv = YLAFAChromaHead(c2, c4, uv_ch=16, slim=True, use_v1_step1_bias=(arch_step == 1))

        if arch_step >= 3:
            self.snr_gate = nn.Sequential(
                nn.Conv2d(3 + c1, c1, 3, 1, 1),
                nn.Sigmoid(),
            )
            self.ctx_gate = nn.Sequential(
                nn.Conv2d(3 + c2, c2, 3, 1, 1),
                nn.Sigmoid(),
            )

        self.fuse_1x = nn.Conv2d(c1 + c2, c_head, 3, 1, 1)
        self.fuse_act = nn.PReLU(c_head)
        self.hdpa_1x = SafeHDPA(c_head, slim=True)
        self.tail_y2 = nn.Conv2d(c_head, 2, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        inp, y_in, cb_in, cr_in, snr_priors = extract_input_priors(x, self.arch_step)

        f1_0 = self.head_act(self.head_5x5(inp))
        f1 = self.head_act2(f1_0 + self.head_fst(f1_0))
        if self.arch_step >= 2:
            f1 = self.hr_act2(f1 + self.hr_blk2(f1))
            f1 = self.hr_act3(f1 + self.hr_blk3(f1))
            f1 = self.hr_hdpa(f1)

        x_un = self.unshuffle(x)
        e2 = self.s2_act(self.s2_in(torch.cat([x_un, F.avg_pool2d(f1, 2, 2)], dim=1)))
        e2 = self.s2_act2(e2 + self.s2_fst(e2))
        if self.arch_step >= 3:
            e2 = self.s2_dil(e2)

        e4 = self.s4_act(self.s4_in(F.avg_pool2d(e2, 2, 2)))
        e4 = self.s4_act2(e4 + self.s4_fst(e4))
        if self.arch_step >= 3:
            e4 = self.s4_dil(e4)

        e8 = self.s8_act(self.s8_in(F.avg_pool2d(e4, 2, 2)))
        e8 = self.s8_act2(e8 + self.s8_fst(e8))
        c32 = self.ctx32_up(self.ctx32_act(self.ctx32_down(F.avg_pool2d(e8, 4, 4))))
        e8 = self.s8_hdpa(e8 + F.interpolate(c32, size=e8.shape[-2:], mode="bilinear", align_corners=False))

        curve4_h8 = self.s8_curve4(e8)

        u4 = F.interpolate(e8, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.dec4_act(self.dec4(self.up4_proj(u4) + e4))

        u2 = F.interpolate(d4, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2_act(self.dec2(self.up2_proj(u2) + e2))

        cb_out, cr_out, _ = self.ylafa_uv(cb_in, cr_in, d2, e8)

        u1 = F.interpolate(d2, size=(h, w), mode="bilinear", align_corners=False)
        if self.arch_step >= 3:
            g_short = self.snr_gate(torch.cat([snr_priors, f1], dim=1))
            g_long = self.ctx_gate(torch.cat([snr_priors, u1], dim=1))
            # SNR-Aware attenuation in dead <4 DN / impulse zones; full 1x detail in textured zones!
            snr_allow = torch.clamp(snr_priors[:, 0:1] * 1.6 + snr_priors[:, 2:3] * 6.0, 0.12, 1.0) * (
                1.0 - 0.75 * snr_priors[:, 1:2]
            )
            f1_use = f1 * (0.15 + 1.15 * g_short) * snr_allow
            u1_use = u1 * (0.60 + 0.85 * g_long)
        else:
            f1_use, u1_use = f1, u1

        f_out = self.hdpa_1x(self.fuse_act(self.fuse_1x(torch.cat([f1_use, u1_use], dim=1))))
        y_heads_1x = self.tail_y2(f_out)

        rgb_out, _, _, _, _, _ = apply_monotonic_curve_and_reconstruct(
            y_in, curve4_h8, y_heads_1x, cb_out, cr_out, h, w
        )
        return rgb_out


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x = torch.rand(2, 3, 256, 256)
    for st in (1, 2, 3):
        net = MobileIE6ChV1Opt(step=st).eval()
        sl = net.slim().eval()
        diff = float((net(x) - sl(x)).abs().max().item())
        has_bn = any(isinstance(m, nn.BatchNorm2d) for m in sl.modules())
        print(f"[Step {st}] train_params={count_params(net):,} -> slim_params={count_params(sl):,} | slim_diff={diff:.2e} | has_bn={has_bn}")
        assert diff < 1e-5 and not has_bn
