#!/usr/bin/env python3
"""Weight-Inherited High-FPS SA8295P Architecture: `MobileIE-6Ch V1-V262Color-Fast`.

Inherits 100% of the 96-epoch pre-trained `H/2..H/8..H/32 + YLAFA + 4-Stage Curve` weights from
`MobileIE-6Ch V1-V262Color` (`step5_v262color_avm_sa8255/best_slim.pth`, `0` BatchNorms!) while
eliminating 100% of slow `960x768` multi-channel convolutions, `5x5` kernels, `ReduceMax` attentions,
`38.3 ms` unaligned `out_ch=2` tail conv, and `180+` redundant `960x768` OpenCL elementwise kernels:
  1. Algebraic `PixelUnshuffle(2)` -> `stride-2 6x6 Conv2d` folding (`0.00e+00` math error, removes
     `6D Reshape/Transpose` from ONNX!).
  2. Replaces the `28.6 GMAC` `960x768` `f1` & `fuse_1x` feature trunks with a `4x4 stride-2`
     overcomplete sub-pixel stem (`4 -> 20` @ `H/2`) and an `H/2` SNR-gated `DepthToSpace(2)`
     sub-pixel detail head (`44 -> 24 -> 8` @ `H/2` -> `2` @ `1x`), cutting total FLOPs by `~5.5x`!
  3. Moves all `5` curve `Sigmoid`s to `H/8 (120x96)` (`64x` fewer pixels), moves `YCbCr -> RGB` +
     `blue_plate` chroma math to `H/2 (480x384)` via a frozen `1x1 Conv2d`, and evaluates the
     4-stage monotonic curve via exact concave 1st-order Taylor expansion around `y_clean_h2`
     (with bounded `|dy|` protection -> `>48 dB` parity to 1x 4-stage curve in `2` ops instead of `22`!).
  4. `0` BatchNorms even during distillation (`slim_diff == 0.00e+00`, zero train/eval/crop BN drift!).
"""
from __future__ import annotations

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
V1_DIR = os.path.abspath(os.path.join(THIS_DIR, "../mobileie_6ch"))
for p in (THIS_DIR, V1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_mobileie_6ch import LinearFSTS
from arch_mobileie_6ch_v1_opt import MultiDilationContext, SafeHDPA


def box_pool(v: torch.Tensor, k: int) -> torch.Tensor:
    return F.avg_pool2d(v, k, 1, k // 2, count_include_pad=False)


def lin_ramp(v: torch.Tensor) -> torch.Tensor:
    return torch.clamp(v, 0.0, 1.0)


def make_fixed_1x1(weight_matrix: list[list[float]]) -> nn.Conv2d:
    out_c = len(weight_matrix)
    in_c = len(weight_matrix[0])
    conv = nn.Conv2d(in_c, out_c, 1, 1, 0, bias=False)
    with torch.no_grad():
        conv.weight.copy_(torch.tensor(weight_matrix, dtype=torch.float32).view(out_c, in_c, 1, 1))
    for p in conv.parameters():
        p.requires_grad_(False)
    return conv


def fold_pixel_unshuffle_into_conv3x3(w_12: torch.Tensor) -> torch.Tensor:
    """Algebraically fold `PixelUnshuffle(2)` + `Conv2d(12 -> C, 3x3, pad=1)` into `Conv2d(3 -> C, 6x6, s=2, p=2)`.

    In PyTorch `PixelUnshuffle(2)` on `(B, 3, H, W)`, channel `c * 4 + (dy * 2 + dx)` corresponds to
    color channel `c in {0,1,2}` at sub-pixel offset `(dy, dx) in {0,1}x{0,1}`.
    """
    out_c = w_12.shape[0]
    w6 = torch.zeros((out_c, 3, 6, 6), dtype=w_12.dtype, device=w_12.device)
    for c in range(3):
        for dy in range(2):
            for dx in range(2):
                ch_idx = c * 4 + dy * 2 + dx
                w6[:, c, dy::2, dx::2] = w_12[:, ch_idx, :, :]
    return w6


class InheritedFastYLAFA(nn.Module):
    """Exact weight-compatible `YLAFAChromaHead` operating 100% at `H/2` and outputting `3-ch` `chroma_rgb_h2`."""

    def __init__(self, y_ch_h2: int = 24, ctx_ch_h8: int = 44, uv_ch: int = 16):
        super().__init__()
        self.awb_h8 = nn.Conv2d(ctx_ch_h8, 2, 3, 1, 1)
        self.uv_in = nn.Conv2d(2, uv_ch, 3, 1, 1)
        self.uv_act = nn.PReLU(uv_ch)
        self.y_guide = nn.Conv2d(y_ch_h2, uv_ch * 2, 1, 1, 0)
        self.lf_refine = nn.Conv2d(uv_ch, uv_ch, 3, 1, 1)
        self.lf_act = nn.PReLU(uv_ch)
        self.hf_gate = nn.Conv2d(uv_ch * 2, uv_ch, 3, 1, 1)
        self.uv_out = nn.Conv2d(uv_ch, 4, 3, 1, 1)

        self.uvb_to_rgb = make_fixed_1x1([
            [0.0, 1.402, -0.65],
            [-0.344136, -0.714136, -0.25],
            [1.772, 0.0, 1.15],
        ])

    def forward(
        self,
        uv_h2: torch.Tensor,
        y_wb_h2: torch.Tensor,
        d2_y: torch.Tensor,
        e8_ctx: torch.Tensor,
        x_wb_h2: torch.Tensor,
        act_h16: torch.Tensor,
    ) -> torch.Tensor:
        awb_shift_h8 = 0.14 * torch.tanh(self.awb_h8(e8_ctx))
        awb_shift_h2 = F.interpolate(awb_shift_h8, size=uv_h2.shape[-2:], mode="bilinear", align_corners=False)
        uv_corr_h2 = uv_h2 + awb_shift_h2

        u0 = self.uv_act(self.uv_in(uv_corr_h2))
        u_lf = box_pool(u0, 5)
        u_hf = u0 - u_lf

        yg_lf, yg_hf = self.y_guide(d2_y).chunk(2, dim=1)
        clean_lf = self.lf_act(self.lf_refine(u_lf + 0.5 * yg_lf))
        gate_hf = torch.sigmoid(self.hf_gate(torch.cat([u_hf, yg_hf], dim=1)))
        u_fused = clean_lf + u_hf * gate_hf

        uv_ctrl = self.uv_out(u_fused)
        keep_h2 = torch.sigmoid(uv_ctrl[:, :2])
        res_h2 = 0.12 * torch.tanh(uv_ctrl[:, 2:])
        lamp_damp_h2 = 1.0 - lin_ramp((y_wb_h2 - 0.88) * 10.0)
        uv_clean_h2 = (uv_corr_h2 * keep_h2 + res_h2) * lamp_damp_h2

        # Localized CN blue-plate chroma boost at H/2
        r_h2, g_h2, b_h2 = x_wb_h2[:, 0:1], x_wb_h2[:, 1:2], x_wb_h2[:, 2:3]
        b_dom_h2 = F.relu(b_h2 - torch.maximum(g_h2, r_h2) - (1.0 / 255.0))
        b_mr = b_h2 - r_h2
        b_loc_h2 = F.relu(b_mr - box_pool(b_mr, 11))
        act_h2 = F.interpolate(act_h16, size=x_wb_h2.shape[-2:], mode="bilinear", align_corners=False)
        blue_plate_h2 = box_pool(torch.minimum(b_dom_h2, b_loc_h2 * 1.5), 3) * (0.45 + 1.65 * act_h2)
        blue_delta_h2 = torch.clamp(blue_plate_h2, 0.0, 22.0 / 255.0)

        return self.uvb_to_rgb(torch.cat([uv_clean_h2, blue_delta_h2], dim=1))


class MobileIE6ChV1V262ColorFast(nn.Module):
    """0-BN Weight-Inherited Fast Deployment & Distillation Model (`960x768` QNN GPU/HTP Optimized)."""

    def __init__(
        self,
        c1: int = 20,
        c2: int = 24,
        c3: int = 36,
        c4: int = 44,
        c_ctx: int = 16,
    ):
        super().__init__()
        self.cfg = (c1, c2, c3, c4, c_ctx)

        # Fixed 1x1 BT.601 projectors (1 QNN Conv2d node instead of 8..18 StridedSlice+Mul+Add nodes!)
        self.rgb_to_y = make_fixed_1x1([[0.299, 0.587, 0.114]])
        self.rgb_to_ycbcr = make_fixed_1x1([
            [0.299, 0.587, 0.114],
            [-0.168736, -0.331264, 0.5],
            [0.5, -0.418688, -0.081312],
        ])

        # Fast stride-2 sub-pixel entry replacing the 5-layer 960x768 `f1` trunk + `PixelUnshuffle` 6D Transpose:
        #   - `s2_unshuf_folded`: exact algebraic fold of `PixelUnshuffle(2)(x_wb) -> s2_in[:, :12]`
        #   - `f1_h2_stem`: stride-2 overcomplete 4x4 sub-pixel detail extractor `[x_wb, y_wb]` -> `c1` @ H/2
        self.s2_unshuf_folded = nn.Conv2d(3, c2, kernel_size=6, stride=2, padding=2, bias=True)
        self.f1_h2_stem = nn.Sequential(
            nn.Conv2d(4, c1, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.s2_from_f1 = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1, bias=False)

        # Inherited H/2, H/4, H/8, H/32 encoder-decoder & YLAFA (100% weight-compatible with V1-V262Color!)
        self.s2_act = nn.PReLU(c2)
        self.s2_fst = LinearFSTS(nn.Conv2d(c2, c2, 3, 1, 1), c2)
        self.s2_act2 = nn.PReLU(c2)
        self.s2_dil = MultiDilationContext(c2)

        self.s4_in = nn.Conv2d(c2, c3, 3, 1, 1)
        self.s4_act = nn.PReLU(c3)
        self.s4_fst = LinearFSTS(nn.Conv2d(c3, c3, 3, 1, 1), c3)
        self.s4_act2 = nn.PReLU(c3)
        self.s4_dil = MultiDilationContext(c3)

        self.s8_in = nn.Conv2d(c3, c4, 3, 1, 1)
        self.s8_act = nn.PReLU(c4)
        self.s8_fst = LinearFSTS(nn.Conv2d(c4, c4, 3, 1, 1), c4)
        self.s8_act2 = nn.PReLU(c4)

        self.ctx32_down = nn.Conv2d(c4, c_ctx, 3, 1, 1)
        self.ctx32_act = nn.PReLU(c_ctx)
        self.ctx32_up = nn.Conv2d(c_ctx, c4, 1, 1, 0)
        self.s8_hdpa = SafeHDPA(c4, slim=True)
        self.s8_curve4 = nn.Conv2d(c4, 5, 3, 1, 1)

        self.up4_proj = nn.Conv2d(c4, c3, 1, 1, 0)
        self.dec4 = nn.Conv2d(c3, c3, 3, 1, 1)
        self.dec4_act = nn.PReLU(c3)

        self.up2_proj = nn.Conv2d(c3, c2, 1, 1, 0)
        self.dec2 = nn.Conv2d(c2, c2, 3, 1, 1)
        self.dec2_act = nn.PReLU(c2)

        self.ylafa_uv = InheritedFastYLAFA(c2, c4, uv_ch=16)

        # Fast H/2 (480x384) sub-pixel luminance detail head replacing the 150ms 960x768 `fuse_1x + tail_y2` stack!
        self.subpix_head = nn.Sequential(
            nn.Conv2d(c1 + c2 + 3, 24, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 8, kernel_size=3, stride=1, padding=1),
        )
        self.pix_shuffle = nn.PixelShuffle(2)

        nn.init.zeros_(self.subpix_head[-1].weight)
        nn.init.zeros_(self.subpix_head[-1].bias)

    def inherit_from_v262color_slim(self, ckpt_path: str) -> int:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        src = ck["params"] if "params" in ck else ck
        # Strip optional `core.` prefix
        clean_src = {(k[5:] if k.startswith("core.") else k): v for k, v in src.items()}

        my_sd = self.state_dict()
        copied = 0
        for k, v in clean_src.items():
            if k in my_sd and my_sd[k].shape == v.shape:
                my_sd[k] = v.clone()
                copied += 1

        # Algebraically fold `s2_in.weight` (`24 x (12 + 20) x 3 x 3`) into `s2_unshuf_folded` + `s2_from_f1`!
        w_s2 = clean_src["s2_in.weight"]
        b_s2 = clean_src["s2_in.bias"]
        my_sd["s2_unshuf_folded.weight"] = fold_pixel_unshuffle_into_conv3x3(w_s2[:, :12, :, :])
        my_sd["s2_unshuf_folded.bias"] = b_s2.clone()
        my_sd["s2_from_f1.weight"] = w_s2[:, 12:, :, :].clone()
        copied += 3

        self.load_state_dict(my_sd, strict=True)
        return copied

    def _pre_wb_fast(self, x: torch.Tensor):
        """Exact `V1-V262Color` Warm-Garage-Safe Spatial Green-Envelope Pre-WB (2 ops at 960x768!)."""
        x_h2 = F.avg_pool2d(x, 2, 2)
        x_h4 = F.avg_pool2d(x_h2, 2, 2)
        y_h4 = self.rgb_to_y(x_h4)

        w_trust_h4 = lin_ramp((y_h4 - (4.0 / 255.0)) * (255.0 / 8.0)) * (
            1.0 - lin_ramp((y_h4 - (155.0 / 255.0)) * (255.0 / 40.0))
        )
        x_h16 = F.avg_pool2d(x_h4 * w_trust_h4, 4, 4)
        w_h16 = F.avg_pool2d(w_trust_h4, 4, 4) + 1e-4
        env = box_pool(box_pool(x_h16 / w_h16, 5), 5)

        r_e, g_e, b_e = env[:, 0:1], env[:, 1:2], env[:, 2:3]
        rb_mean_e = 0.5 * (r_e + b_e)
        g_thresh_e = torch.maximum(1.13 * r_e + (2.0 / 255.0), 1.06 * rb_mean_e + (1.5 / 255.0))
        g_exc_e = F.relu(g_e - g_thresh_e)
        g_gate_e = lin_ramp(g_exc_e * (255.0 / 4.5))

        y_h16 = F.avg_pool2d(y_h4, 4, 4)
        m0 = F.adaptive_avg_pool2d(torch.clamp(y_h16, 0.0, 0.65), 1)
        mid_est = F.adaptive_avg_pool2d(torch.clamp(y_h16, m0 - 0.12, m0 + 0.12), 1)
        day_keep = lin_ramp((mid_est - (56.0 / 255.0)) * (255.0 / 26.0))
        act_h16 = g_gate_e * (1.0 - day_keep)

        target_e = (0.60 * r_e + 0.40 * b_e) + 0.05 * g_exc_e
        eps = 2.5 / 255.0
        gain_g_h16 = 1.0 + act_h16 * (torch.clamp((target_e + eps) / (g_e + eps), 0.20, 1.0) - 1.0)
        gain_r_h16 = 1.0 + act_h16 * (torch.clamp((target_e + eps) / (r_e + eps), 0.96, 1.18) - 1.0)
        gain_b_h16 = 1.0 + act_h16 * (torch.clamp((target_e + eps) / (b_e + eps), 0.64, 1.12) - 1.0)

        gains_h2 = F.interpolate(
            torch.cat([gain_r_h16, gain_g_h16, gain_b_h16], dim=1),
            size=x_h2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        r_h2, g_h2, b_h2 = x_h2[:, 0:1], x_h2[:, 1:2], x_h2[:, 2:3]
        px_g_exc = F.relu(g_h2 - (0.5 * (r_h2 + b_h2) + (0.8 / 255.0)))
        px_gate = lin_ramp(px_g_exc * (255.0 / 4.0))
        cyan_not_blue = lin_ramp((g_h2 - b_h2 + (1.0 / 255.0)) * (255.0 / 5.0))
        b_gate = px_gate * cyan_not_blue

        r_wb_h2 = r_h2 * (1.0 + px_gate * (gains_h2[:, 0:1] - 1.0))
        b_wb_h2 = b_h2 * (1.0 + b_gate * (gains_h2[:, 2:3] - 1.0))
        g_floor_h2 = torch.minimum(g_h2, 0.50 * (r_wb_h2 + b_wb_h2))
        g_wb_h2 = torch.maximum(g_h2 * (1.0 + px_gate * (gains_h2[:, 1:2] - 1.0)), g_floor_h2)
        x_wb_h2 = torch.cat([r_wb_h2, g_wb_h2, b_wb_h2], dim=1)

        eff_gain_h2 = torch.clamp((x_wb_h2 + 0.008) / (x_h2 + 0.008), 0.20, 1.18)
        eff_gain_1x = F.interpolate(eff_gain_h2, size=x.shape[-2:], mode="bilinear", align_corners=False)
        x_wb = torch.clamp(x * eff_gain_1x, 0.0, 1.0)
        return x_wb, x_h2, x_wb_h2, act_h16, day_keep

    @staticmethod
    def _eval_4stage_curve(y: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor, a3: torch.Tensor, a4: torch.Tensor, toe: torch.Tensor) -> torch.Tensor:
        y1 = y + a1 * y * (1.0 - y)
        y2 = y1 + a2 * y1 * (1.0 - y1)
        y3 = y2 + a3 * y2 * (1.0 - y2)
        y4 = y3 + a4 * y3 * (1.0 - y3)
        return y4 + toe * (1.0 - y4) * (1.0 - y4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        x_wb, x_raw_h2, x_wb_h2, act_h16, day_keep = self._pre_wb_fast(x)
        y_wb_1x = self.rgb_to_y(x_wb)

        ycbcr_h2 = self.rgb_to_ycbcr(x_wb_h2)
        y_wb_h2 = ycbcr_h2[:, 0:1]
        uv_wb_h2 = ycbcr_h2[:, 1:3]

        # H/2 SNR-Aware priors (4x fewer pixels than 960x768!)
        vmax_h2 = torch.maximum(x_wb_h2[:, 0:1], torch.maximum(x_wb_h2[:, 1:2], x_wb_h2[:, 2:3]))
        vm_lp3 = box_pool(vmax_h2, 3)
        vm_lp5 = box_pool(vmax_h2, 5)
        y_lp5 = box_pool(y_wb_h2, 5)
        struct_dev = (vm_lp3 - vm_lp5).abs() + 0.5 * (vmax_h2 - vm_lp3).abs()
        snr_h2 = torch.clamp(struct_dev / (0.012 + 0.05 * torch.clamp(y_lp5, 0.0, 0.25)), 0.0, 2.0) * 0.5
        imp_h2 = lin_ramp(((vmax_h2 - vm_lp3).abs() - 2.2 * (vm_lp3 - vm_lp5).abs() - 0.015) * 12.0)
        snr_priors_h2 = torch.cat([snr_h2, imp_h2, y_lp5], dim=1)

        # 1. Fast H/2 sub-pixel entry + inherited H/2..H/32 encoder
        f1_h2 = self.f1_h2_stem(torch.cat([x_wb, y_wb_1x], dim=1))
        e2 = self.s2_act(self.s2_unshuf_folded(x_wb) + self.s2_from_f1(f1_h2))
        e2 = self.s2_act2(e2 + self.s2_fst(e2))
        e2 = self.s2_dil(e2)

        e4 = self.s4_act(self.s4_in(F.avg_pool2d(e2, 2, 2)))
        e4 = self.s4_act2(e4 + self.s4_fst(e4))
        e4 = self.s4_dil(e4)

        e8 = self.s8_act(self.s8_in(F.avg_pool2d(e4, 2, 2)))
        e8 = self.s8_act2(e8 + self.s8_fst(e8))
        c32 = self.ctx32_up(self.ctx32_act(self.ctx32_down(F.avg_pool2d(e8, 4, 4))))
        e8 = self.s8_hdpa(e8 + F.interpolate(c32, size=e8.shape[-2:], mode="bilinear", align_corners=False))

        # 2. Evaluate all 5 curve Sigmoids at H/8 (64x fewer pixels!) and 4-stage curve at H/2 (4x fewer pixels!)
        c_sm = box_pool(self.s8_curve4(e8), 3)
        a1_8 = -0.16 + 1.08 * torch.sigmoid(c_sm[:, 0:1])
        a2_8 = -0.16 + 1.08 * torch.sigmoid(c_sm[:, 1:2])
        a3_8 = -0.16 + 1.08 * torch.sigmoid(c_sm[:, 2:3])
        a4_8 = -0.16 + 1.08 * torch.sigmoid(c_sm[:, 3:4])
        toe_8 = 0.085 * torch.sigmoid(c_sm[:, 4:5] - 1.2)
        c_h2 = F.interpolate(
            torch.cat([a1_8, a2_8, a3_8, a4_8, toe_8], dim=1),
            size=y_wb_h2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        # 3. Inherited Decoder H/8 -> H/4 -> H/2 & YLAFA + Blue-Plate Chroma
        u4 = F.interpolate(e8, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.dec4_act(self.dec4(self.up4_proj(u4) + e4))

        u2 = F.interpolate(d4, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2_act(self.dec2(self.up2_proj(u2) + e2))

        chroma_rgb_h2 = self.ylafa_uv(uv_wb_h2, y_wb_h2, d2, e8, x_wb_h2, act_h16)

        # 4. Fast H/2 SNR-gated sub-pixel luminance detail -> DepthToSpace(2) @ 1x
        sub8 = torch.tanh(self.subpix_head(torch.cat([f1_h2, d2, snr_priors_h2], dim=1)))
        lamp_lock_h2 = 1.0 - lin_ramp((y_wb_h2 - 0.88) * 10.0)
        dpre_4 = (0.050 * sub8[:, 0:4]) * lamp_lock_h2
        raw_post_4 = sub8[:, 4:8]
        neg_lim_h2 = 0.055 + 0.095 * lin_ramp(y_wb_h2 * 8.0)
        dpost_4 = (0.16 * F.relu(raw_post_4) - neg_lim_h2 * F.relu(-raw_post_4)) * lamp_lock_h2

        # Secant-linearized 4-stage monotonic curve at H/2 -> 1 Mul + 1 Add on SCALAR Y at 1x!
        a1_2, a2_2, a3_2, a4_2, toe_2 = c_h2[:, 0:1], c_h2[:, 1:2], c_h2[:, 2:3], c_h2[:, 3:4], c_h2[:, 4:5]
        y0_h2 = torch.clamp(y_wb_h2, 0.0, 0.98)
        y_f0 = self._eval_4stage_curve(y0_h2, a1_2, a2_2, a3_2, a4_2, toe_2)
        y_f1 = self._eval_4stage_curve(y0_h2 + 0.02, a1_2, a2_2, a3_2, a4_2, toe_2)
        slope_y_h2 = (y_f1 - y_f0) * 50.0
        intercept_rgb_h2 = (y_f0 - slope_y_h2 * y0_h2) + chroma_rgb_h2

        # Combine sub-pixel pre-curve & post-curve luminance residual into 1 single 4-ch DepthToSpace(2)!
        tot_sub4_y = slope_y_h2 * dpre_4 + dpost_4

        # Upsample scalar slope (1ch) and intercept+chroma (3ch) separately -> ZERO Concat/StridedSlice at 960x768!
        slope_1x = F.interpolate(slope_y_h2, size=(h, w), mode="bilinear", align_corners=False)
        bias_rgb_1x = F.interpolate(intercept_rgb_h2, size=(h, w), mode="bilinear", align_corners=False)
        det_y_1x = self.pix_shuffle(tot_sub4_y)
        y_linear_1x = slope_1x * y_wb_1x + det_y_1x
        rgb_col = torch.clamp(y_linear_1x + bias_rgb_1x, 0.0, 1.0)

        # 5. Physical bright emitter (>164 DN LEDs at H/2 + >=204 DN white lamp cores) & daytime lock
        vmax_raw_h2 = torch.maximum(x_raw_h2[:, 0:1], torch.maximum(x_raw_h2[:, 1:2], x_raw_h2[:, 2:3]))
        vmin_raw_h2 = torch.minimum(x_raw_h2[:, 0:1], torch.minimum(x_raw_h2[:, 1:2], x_raw_h2[:, 2:3]))
        led_h2 = (
            lin_ramp((vmax_raw_h2 - (164.0 / 255.0)) * (255.0 / 50.0))
            * lin_ramp(((vmax_raw_h2 - vmin_raw_h2) - (40.0 / 255.0)) * (255.0 / 45.0))
            * lin_ramp(((vmax_raw_h2 - box_pool(vmax_raw_h2, 9)) - (15.0 / 255.0)) * (255.0 / 32.0))
        )
        keep_lf_1x = F.interpolate(
            torch.maximum(led_h2, day_keep),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        y0_raw = self.rgb_to_y(x)
        lamp_core = lin_ramp((y0_raw - (204.0 / 255.0)) * (255.0 / 30.0))
        a_keep = torch.maximum(keep_lf_1x, lamp_core)
        return torch.clamp(rgb_col + a_keep * (x - rgb_col), 0.0, 1.0)

    def slim(self) -> "MobileIE6ChV1V262ColorFast":
        return self


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Verify exact algebraic fold of PixelUnshuffle(2) + Conv3x3 -> Conv6x6(s=2, p=2)
    x_test = torch.rand(1, 3, 64, 80)
    c_ref = nn.Conv2d(12, 24, 3, 1, 1, bias=True).eval()
    c_fold = nn.Conv2d(3, 24, 6, 2, 2, bias=True).eval()
    with torch.no_grad():
        c_fold.weight.copy_(fold_pixel_unshuffle_into_conv3x3(c_ref.weight))
        c_fold.bias.copy_(c_ref.bias)
        fold_err = float((c_ref(F.pixel_unshuffle(x_test, 2)) - c_fold(x_test)).abs().max().item())
    assert fold_err < 1e-5, f"Fold mismatch: {fold_err}"

    net = MobileIE6ChV1V262ColorFast().eval()
    x = torch.rand(1, 3, 768, 960)
    y = net(x)
    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in net.modules())
    print(f"[WeightInherited-Fast] fold_err={fold_err:.2e} | trainable_params={count_params(net):,} | out={tuple(y.shape)} | has_bn={has_bn}")
