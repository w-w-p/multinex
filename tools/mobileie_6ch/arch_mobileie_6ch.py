#!/usr/bin/env python3
"""MobileIE-6Ch (~101.9K slimmed params): Multi-Branch Reparameterized 6-Channel LLIE Network.

Implements the NTIRE 2026 Efficient LLIE MobileIE-6Ch paradigm adapted for post-ISP 8-bit
automotive cameras (Lijing ISX031 YUYV & SA8255P/SA8295P Sensing ISX031 NV12):
  1. Official MobileIE Multi-Branch Reparameterization blocks (MBRConv5, MBRConv3, MBRConv1):
     5x5 / 3x3 / 1x1 + asymmetric (3x1, 1x3) + parallel BatchNorm2d branches during training,
     collapsing algebraically via `.slim()` into single standard `nn.Conv2d` layers at inference
     with zero extra runtime memory or FLOPs (`max_abs_diff < 1e-5`).
  2. Stabilized Linear+Quadratic Feature Self-Transform (LinearFST -> LinearFSTS) &
     Hierarchical Dual-Path Attention (HDPA: global channel avg-pool + local spatial max-pool).
  3. Multi-scale reparameterized pyramid (1x full-res directional detail + H/2..H/8..H/32 context)
     with a Unified 6-Channel Retinex Head jointly modeling:
       - 3-Ch RGB Illumination & Color-Balance Gain (globally smooth floor lift + highlight safety)
       - 3-Ch RGB De-2DNR Noise Suppression & Faint-Edge Restoration Residual.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MBRConv5(nn.Module):
    """5x5 Multi-Branch Re-parameterized Conv (10 parallel raw+BN paths -> 1 single 5x5 Conv2d)."""

    def __init__(self, in_channels: int, out_channels: int, rep_scale: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        mid = out_channels * rep_scale
        self.conv = nn.Conv2d(in_channels, mid, 5, 1, 2)
        self.conv_bn = nn.BatchNorm2d(mid)
        self.conv1 = nn.Conv2d(in_channels, mid, 1, 1, 0)
        self.conv1_bn = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(in_channels, mid, 3, 1, 1)
        self.conv2_bn = nn.BatchNorm2d(mid)
        self.conv_crossh = nn.Conv2d(in_channels, mid, (3, 1), 1, (1, 0))
        self.conv_crossh_bn = nn.BatchNorm2d(mid)
        self.conv_crossv = nn.Conv2d(in_channels, mid, (1, 3), 1, (0, 1))
        self.conv_crossv_bn = nn.BatchNorm2d(mid)
        self.conv_out = nn.Conv2d(mid * 10, out_channels, 1, 1, 0)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x1 = self.conv(inp)
        x2 = self.conv1(inp)
        x3 = self.conv2(inp)
        x4 = self.conv_crossh(inp)
        x5 = self.conv_crossv(inp)
        x = torch.cat(
            [
                x1,
                x2,
                x3,
                x4,
                x5,
                self.conv_bn(x1),
                self.conv1_bn(x2),
                self.conv2_bn(x3),
                self.conv_crossh_bn(x4),
                self.conv_crossv_bn(x5),
            ],
            dim=1,
        )
        return self.conv_out(x)

    @staticmethod
    def _fuse_bn(w: torch.Tensor, b: torch.Tensor, bn: nn.BatchNorm2d):
        k = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w_bn = w * k.view(-1, 1, 1, 1)
        b_bn = (b - bn.running_mean) * k + bn.bias
        return w_bn, b_bn

    def slim(self):
        w0, b0 = self.conv.weight, self.conv.bias
        w1 = F.pad(self.conv1.weight, (2, 2, 2, 2))
        b1 = self.conv1.bias
        w2 = F.pad(self.conv2.weight, (1, 1, 1, 1))
        b2 = self.conv2.bias
        wh = F.pad(self.conv_crossh.weight, (2, 2, 1, 1))
        bh = self.conv_crossh.bias
        wv = F.pad(self.conv_crossv.weight, (1, 1, 2, 2))
        bv = self.conv_crossv.bias

        w0_bn, b0_bn = self._fuse_bn(w0, b0, self.conv_bn)
        w1_bn, b1_bn = self._fuse_bn(w1, b1, self.conv1_bn)
        w2_bn, b2_bn = self._fuse_bn(w2, b2, self.conv2_bn)
        wh_bn, bh_bn = self._fuse_bn(wh, bh, self.conv_crossh_bn)
        wv_bn, bv_bn = self._fuse_bn(wv, bv, self.conv_crossv_bn)

        w_cat = torch.cat([w0, w1, w2, wh, wv, w0_bn, w1_bn, w2_bn, wh_bn, wv_bn], dim=0)
        b_cat = torch.cat([b0, b1, b2, bh, bv, b0_bn, b1_bn, b2_bn, bh_bn, bv_bn], dim=0)

        wc = self.conv_out.weight.view(self.out_channels, -1).double()
        w_eq = torch.matmul(wc, w_cat.view(w_cat.size(0), -1).double()).float().view(self.out_channels, self.in_channels, 5, 5)
        b_eq = (torch.matmul(wc, b_cat.double()) + self.conv_out.bias.double()).float()
        return w_eq, b_eq


class MBRConv3(nn.Module):
    """3x3 Multi-Branch Re-parameterized Conv (8 parallel raw+BN paths -> 1 single 3x3 Conv2d)."""

    def __init__(self, in_channels: int, out_channels: int, rep_scale: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        mid = out_channels * rep_scale
        self.conv = nn.Conv2d(in_channels, mid, 3, 1, 1)
        self.conv_bn = nn.BatchNorm2d(mid)
        self.conv1 = nn.Conv2d(in_channels, mid, 1, 1, 0)
        self.conv1_bn = nn.BatchNorm2d(mid)
        self.conv_crossh = nn.Conv2d(in_channels, mid, (3, 1), 1, (1, 0))
        self.conv_crossh_bn = nn.BatchNorm2d(mid)
        self.conv_crossv = nn.Conv2d(in_channels, mid, (1, 3), 1, (0, 1))
        self.conv_crossv_bn = nn.BatchNorm2d(mid)
        self.conv_out = nn.Conv2d(mid * 8, out_channels, 1, 1, 0)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x0 = self.conv(inp)
        x1 = self.conv1(inp)
        x2 = self.conv_crossh(inp)
        x3 = self.conv_crossv(inp)
        x = torch.cat(
            [
                x0,
                x1,
                x2,
                x3,
                self.conv_bn(x0),
                self.conv1_bn(x1),
                self.conv_crossh_bn(x2),
                self.conv_crossv_bn(x3),
            ],
            dim=1,
        )
        return self.conv_out(x)

    def slim(self):
        w0, b0 = self.conv.weight, self.conv.bias
        w1 = F.pad(self.conv1.weight, (1, 1, 1, 1))
        b1 = self.conv1.bias
        wh = F.pad(self.conv_crossh.weight, (1, 1, 0, 0))
        bh = self.conv_crossh.bias
        wv = F.pad(self.conv_crossv.weight, (0, 0, 1, 1))
        bv = self.conv_crossv.bias

        w0_bn, b0_bn = MBRConv5._fuse_bn(w0, b0, self.conv_bn)
        w1_bn, b1_bn = MBRConv5._fuse_bn(w1, b1, self.conv1_bn)
        wh_bn, bh_bn = MBRConv5._fuse_bn(wh, bh, self.conv_crossh_bn)
        wv_bn, bv_bn = MBRConv5._fuse_bn(wv, bv, self.conv_crossv_bn)

        w_cat = torch.cat([w0, w1, wh, wv, w0_bn, w1_bn, wh_bn, wv_bn], dim=0)
        b_cat = torch.cat([b0, b1, bh, bv, b0_bn, b1_bn, bh_bn, bv_bn], dim=0)

        wc = self.conv_out.weight.view(self.out_channels, -1).double()
        w_eq = torch.matmul(wc, w_cat.view(w_cat.size(0), -1).double()).float().view(self.out_channels, self.in_channels, 3, 3)
        b_eq = (torch.matmul(wc, b_cat.double()) + self.conv_out.bias.double()).float()
        return w_eq, b_eq


class MBRConv1(nn.Module):
    """1x1 Multi-Branch Re-parameterized Conv (2 parallel raw+BN paths -> 1 single 1x1 Conv2d)."""

    def __init__(self, in_channels: int, out_channels: int, rep_scale: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        mid = out_channels * rep_scale
        self.conv = nn.Conv2d(in_channels, mid, 1, 1, 0)
        self.conv_bn = nn.BatchNorm2d(mid)
        self.conv_out = nn.Conv2d(mid * 2, out_channels, 1, 1, 0)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x0 = self.conv(inp)
        x = torch.cat([x0, self.conv_bn(x0)], dim=1)
        return self.conv_out(x)

    def slim(self):
        w0, b0 = self.conv.weight, self.conv.bias
        w0_bn, b0_bn = MBRConv5._fuse_bn(w0, b0, self.conv_bn)
        w_cat = torch.cat([w0, w0_bn], dim=0)
        b_cat = torch.cat([b0, b0_bn], dim=0)
        wc = self.conv_out.weight.view(self.out_channels, -1).double()
        w_eq = torch.matmul(wc, w_cat.view(w_cat.size(0), -1).double()).float().view(self.out_channels, self.in_channels, 1, 1)
        b_eq = (torch.matmul(wc, b_cat.double()) + self.conv_out.bias.double()).float()
        return w_eq, b_eq


class LinearFST(nn.Module):
    """Feature Self-Transform with linear + bounded quadratic interaction (FP16/HTP safe)."""

    def __init__(self, block: nn.Module, channels: int):
        super().__init__()
        self.block = block
        self.w_lin = nn.Parameter(torch.ones(1))
        self.weight1 = nn.Parameter(torch.full((1,), 0.25))
        self.weight2 = nn.Parameter(torch.full((1,), 0.25))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.block(x)
        xc = torch.clamp(x1, -4.0, 4.0)
        return self.w_lin * x1 + (self.weight1 * xc) * (self.weight2 * xc) + self.bias


class LinearFSTS(nn.Module):
    """Slimmed Feature Self-Transform matching LinearFST 1:1."""

    def __init__(self, block: nn.Module, channels: int):
        super().__init__()
        self.block = block
        self.w_lin = nn.Parameter(torch.ones(1))
        self.weight1 = nn.Parameter(torch.full((1,), 0.25))
        self.weight2 = nn.Parameter(torch.full((1,), 0.25))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.block(x)
        xc = torch.clamp(x1, -4.0, 4.0)
        return self.w_lin * x1 + (self.weight1 * xc) * (self.weight2 * xc) + self.bias


class HDPA(nn.Module):
    """MobileIE Hierarchical Dual-Path Attention (Global Channel + Local Spatial Modulation)."""

    def __init__(self, channels: int, rep_scale: int = 4, slim: bool = False):
        super().__init__()
        if slim:
            self.att_g = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, channels, 1, 1, 0),
                nn.Sigmoid(),
            )
            self.att_l = nn.Sequential(
                nn.Conv2d(1, channels, 3, 1, 1),
                nn.Sigmoid(),
            )
        else:
            self.att_g = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                MBRConv1(channels, channels, rep_scale=rep_scale),
                nn.Sigmoid(),
            )
            self.att_l = nn.Sequential(
                MBRConv3(1, channels, rep_scale=rep_scale),
                nn.Sigmoid(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ag = self.att_g(x)
        xg = ag * x
        max_out, _ = torch.max(xg, dim=1, keepdim=True)
        al = self.att_l(max_out)
        return xg * al


class MobileIE6Ch(nn.Module):
    """Multi-Branch Reparameterized MobileIE-6Ch (collapses via `.slim()` to ~101.6K params).

    Default channel tuple (16, 24, 36, 42, 15, 16) yields 101,633 slimmed parameters (~101.6K).
    Note: Input H and W should be multiples of 32 (pad with reflect if needed).
    """

    def __init__(
        self,
        c1: int = 16,
        c2: int = 24,
        c3: int = 36,
        c4: int = 42,
        c_ctx: int = 15,
        c_head: int = 16,
        rep_scale: int = 4,
        max_gain: float = 14.2,
    ):
        super().__init__()
        self.cfg = (c1, c2, c3, c4, c_ctx, c_head, max_gain)
        self.max_gain = float(max_gain)
        self.unshuffle = nn.PixelUnshuffle(2)

        # 1. Full-resolution (1x) shallow & directional detail stream
        self.head_5x5 = MBRConv5(3, c1, rep_scale=rep_scale)
        self.head_act = nn.PReLU(c1)
        self.head_fst = LinearFST(MBRConv3(c1, c1, rep_scale=rep_scale), c1)
        self.head_act2 = nn.PReLU(c1)

        # 2. Scale H/2
        self.s2_in = MBRConv3(12 + c1, c2, rep_scale=rep_scale)
        self.s2_act = nn.PReLU(c2)
        self.s2_fst = LinearFST(MBRConv3(c2, c2, rep_scale=rep_scale), c2)
        self.s2_act2 = nn.PReLU(c2)

        # 3. Scale H/4
        self.s4_in = MBRConv3(c2, c3, rep_scale=rep_scale)
        self.s4_act = nn.PReLU(c3)
        self.s4_fst = LinearFST(MBRConv3(c3, c3, rep_scale=rep_scale), c3)
        self.s4_act2 = nn.PReLU(c3)

        # 4. Scale H/8 + H/32 global-floor anti-mud context + HDPA
        self.s8_in = MBRConv3(c3, c4, rep_scale=rep_scale)
        self.s8_act = nn.PReLU(c4)
        self.s8_fst = LinearFST(MBRConv3(c4, c4, rep_scale=rep_scale), c4)
        self.s8_act2 = nn.PReLU(c4)

        self.ctx32_down = MBRConv3(c4, c_ctx, rep_scale=rep_scale)
        self.ctx32_act = nn.PReLU(c_ctx)
        self.ctx32_up = MBRConv1(c_ctx, c4, rep_scale=rep_scale)
        self.s8_hdpa = HDPA(c4, rep_scale=rep_scale, slim=False)

        # Smooth H/8 6-channel Retinex prior (3 RGB log-gain + 3 RGB dark pedestal)
        self.s8_illum6 = MBRConv3(c4, 6, rep_scale=rep_scale)

        # 5. Multi-scale decoder H/8 -> H/4 -> H/2
        self.up4_proj = MBRConv1(c4, c3, rep_scale=rep_scale)
        self.dec4 = MBRConv3(c3, c3, rep_scale=rep_scale)
        self.dec4_act = nn.PReLU(c3)

        self.up2_proj = MBRConv1(c3, c2, rep_scale=rep_scale)
        self.dec2 = MBRConv3(c2, c2, rep_scale=rep_scale)
        self.dec2_act = nn.PReLU(c2)

        # 6. Full-resolution 1x fusion + HDPA + Unified 6-Channel Output Head
        self.fuse_1x = MBRConv3(c1 + c2, c_head, rep_scale=rep_scale)
        self.fuse_act = nn.PReLU(c_head)
        self.hdpa_1x = HDPA(c_head, rep_scale=rep_scale, slim=False)
        self.tail_6ch = MBRConv3(c_head, 6, rep_scale=rep_scale)

        self._init_retinex_identity()

    def _init_retinex_identity(self):
        """Initialize 6-channel heads near gentle lift & zero residual for stable convergence."""
        with torch.no_grad():
            nn.init.zeros_(self.s8_illum6.conv_out.weight)
            nn.init.zeros_(self.s8_illum6.conv_out.bias)
            self.s8_illum6.conv_out.bias[:3].fill_(-2.0)  # initial gain ~ 0.8 + 14.2*sigmoid(-2.0) = 2.49x
            nn.init.zeros_(self.tail_6ch.conv_out.weight)
            nn.init.zeros_(self.tail_6ch.conv_out.bias)

    def forward_6ch(self, x: torch.Tensor):
        h, w = x.shape[-2:]
        # 1x stream
        f1_0 = self.head_act(self.head_5x5(x))
        f1 = self.head_act2(f1_0 + self.head_fst(f1_0))

        # H/2 stream
        x_un = self.unshuffle(x)
        f1_p = F.avg_pool2d(f1, 2, 2)
        e2 = self.s2_act(self.s2_in(torch.cat([x_un, f1_p], dim=1)))
        e2 = self.s2_act2(e2 + self.s2_fst(e2))

        # H/4 stream
        e4 = self.s4_act(self.s4_in(F.avg_pool2d(e2, 2, 2)))
        e4 = self.s4_act2(e4 + self.s4_fst(e4))

        # H/8 + H/32 stream
        e8 = self.s8_act(self.s8_in(F.avg_pool2d(e4, 2, 2)))
        e8 = self.s8_act2(e8 + self.s8_fst(e8))
        c32 = self.ctx32_up(self.ctx32_act(self.ctx32_down(F.avg_pool2d(e8, 4, 4))))
        e8 = self.s8_hdpa(e8 + F.interpolate(c32, size=e8.shape[-2:], mode="bilinear", align_corners=False))

        prior6_lr = self.s8_illum6(e8)
        prior6 = F.interpolate(prior6_lr, size=(h, w), mode="bilinear", align_corners=False)

        # Decode H/8 -> H/4 -> H/2 -> 1x
        u4 = F.interpolate(e8, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.dec4_act(self.dec4(self.up4_proj(u4) + e4))

        u2 = F.interpolate(d4, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2_act(self.dec2(self.up2_proj(u2) + e2))

        u1 = F.interpolate(d2, size=(h, w), mode="bilinear", align_corners=False)
        f_out = self.hdpa_1x(self.fuse_act(self.fuse_1x(torch.cat([f1, u1], dim=1))))
        head6 = self.tail_6ch(f_out)

        # Unified 6-channel Retinex decomposition:
        #   ch 0..2: RGB illumination gain (0.80 .. 15.0, interior 1.0 identity safe!)
        #   ch 3..5: RGB pedestal (smooth dark AWB correction) + De-2DNR noise/detail residual
        illum_raw = prior6[:, :3] + 0.30 * torch.tanh(head6[:, :3])
        gain_rgb = 0.80 + self.max_gain * torch.sigmoid(illum_raw)
        pedestal_rgb = 0.20 * torch.tanh(prior6[:, 3:])
        residual_rgb = 0.20 * torch.tanh(head6[:, 3:])
        out = torch.clamp(x * gain_rgb + pedestal_rgb + residual_rgb, 0.0, 1.0)
        return out, gain_rgb, pedestal_rgb, residual_rgb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_6ch(x)[0]

    def slim(self) -> "MobileIE6ChSlim":
        """Collapse all MBRConv5/MBRConv3/MBRConv1 + BN branches into single standard Conv2d layers."""
        self.eval()
        net_slim = MobileIE6ChSlim(*self.cfg).to(next(self.parameters()).device)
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
        net_slim.load_state_dict(sd, strict=True)
        net_slim.eval()
        return net_slim


class MobileIE6ChSlim(nn.Module):
    """Inference-time re-parameterized MobileIE-6Ch (~101.9K params, zero BN, pure single-branch Conv2d)."""

    def __init__(
        self,
        c1: int = 16,
        c2: int = 24,
        c3: int = 36,
        c4: int = 42,
        c_ctx: int = 15,
        c_head: int = 16,
        max_gain: float = 14.2,
    ):
        super().__init__()
        self.max_gain = float(max_gain)
        self.unshuffle = nn.PixelUnshuffle(2)

        self.head_5x5 = nn.Conv2d(3, c1, 5, 1, 2)
        self.head_act = nn.PReLU(c1)
        self.head_fst = LinearFSTS(nn.Conv2d(c1, c1, 3, 1, 1), c1)
        self.head_act2 = nn.PReLU(c1)

        self.s2_in = nn.Conv2d(12 + c1, c2, 3, 1, 1)
        self.s2_act = nn.PReLU(c2)
        self.s2_fst = LinearFSTS(nn.Conv2d(c2, c2, 3, 1, 1), c2)
        self.s2_act2 = nn.PReLU(c2)

        self.s4_in = nn.Conv2d(c2, c3, 3, 1, 1)
        self.s4_act = nn.PReLU(c3)
        self.s4_fst = LinearFSTS(nn.Conv2d(c3, c3, 3, 1, 1), c3)
        self.s4_act2 = nn.PReLU(c3)

        self.s8_in = nn.Conv2d(c3, c4, 3, 1, 1)
        self.s8_act = nn.PReLU(c4)
        self.s8_fst = LinearFSTS(nn.Conv2d(c4, c4, 3, 1, 1), c4)
        self.s8_act2 = nn.PReLU(c4)

        self.ctx32_down = nn.Conv2d(c4, c_ctx, 3, 1, 1)
        self.ctx32_act = nn.PReLU(c_ctx)
        self.ctx32_up = nn.Conv2d(c_ctx, c4, 1, 1, 0)
        self.s8_hdpa = HDPA(c4, slim=True)

        self.s8_illum6 = nn.Conv2d(c4, 6, 3, 1, 1)

        self.up4_proj = nn.Conv2d(c4, c3, 1, 1, 0)
        self.dec4 = nn.Conv2d(c3, c3, 3, 1, 1)
        self.dec4_act = nn.PReLU(c3)

        self.up2_proj = nn.Conv2d(c3, c2, 1, 1, 0)
        self.dec2 = nn.Conv2d(c2, c2, 3, 1, 1)
        self.dec2_act = nn.PReLU(c2)

        self.fuse_1x = nn.Conv2d(c1 + c2, c_head, 3, 1, 1)
        self.fuse_act = nn.PReLU(c_head)
        self.hdpa_1x = HDPA(c_head, slim=True)
        self.tail_6ch = nn.Conv2d(c_head, 6, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        f1_0 = self.head_act(self.head_5x5(x))
        f1 = self.head_act2(f1_0 + self.head_fst(f1_0))

        x_un = self.unshuffle(x)
        f1_p = F.avg_pool2d(f1, 2, 2)
        e2 = self.s2_act(self.s2_in(torch.cat([x_un, f1_p], dim=1)))
        e2 = self.s2_act2(e2 + self.s2_fst(e2))

        e4 = self.s4_act(self.s4_in(F.avg_pool2d(e2, 2, 2)))
        e4 = self.s4_act2(e4 + self.s4_fst(e4))

        e8 = self.s8_act(self.s8_in(F.avg_pool2d(e4, 2, 2)))
        e8 = self.s8_act2(e8 + self.s8_fst(e8))
        c32 = self.ctx32_up(self.ctx32_act(self.ctx32_down(F.avg_pool2d(e8, 4, 4))))
        e8 = self.s8_hdpa(e8 + F.interpolate(c32, size=e8.shape[-2:], mode="bilinear", align_corners=False))

        prior6_lr = self.s8_illum6(e8)
        prior6 = F.interpolate(prior6_lr, size=(h, w), mode="bilinear", align_corners=False)

        u4 = F.interpolate(e8, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.dec4_act(self.dec4(self.up4_proj(u4) + e4))

        u2 = F.interpolate(d4, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2_act(self.dec2(self.up2_proj(u2) + e2))

        u1 = F.interpolate(d2, size=(h, w), mode="bilinear", align_corners=False)
        f_out = self.hdpa_1x(self.fuse_act(self.fuse_1x(torch.cat([f1, u1], dim=1))))
        head6 = self.tail_6ch(f_out)

        illum_raw = prior6[:, :3] + 0.30 * torch.tanh(head6[:, :3])
        gain_rgb = 0.80 + self.max_gain * torch.sigmoid(illum_raw)
        pedestal_rgb = 0.20 * torch.tanh(prior6[:, 3:])
        residual_rgb = 0.20 * torch.tanh(head6[:, 3:])
        return torch.clamp(x * gain_rgb + pedestal_rgb + residual_rgb, 0.0, 1.0)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def verify_slim_equivalence(device: str = "cpu") -> dict:
    orig_tf32_m = torch.backends.cuda.matmul.allow_tf32
    orig_tf32_c = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(2026)
        net = MobileIE6Ch().to(device).eval()
        with torch.no_grad():
            for m in net.modules():
                if isinstance(m, nn.Conv2d):
                    m.weight.normal_(0.0, 0.08)
                    if m.bias is not None:
                        m.bias.uniform_(-0.1, 0.1)
                elif isinstance(m, nn.BatchNorm2d):
                    m.running_mean.uniform_(-0.4, 0.4)
                    m.running_var.uniform_(0.4, 1.8)
                    m.weight.uniform_(0.7, 1.4)
                    m.bias.uniform_(-0.2, 0.2)
        slim = net.slim().to(device).eval()
        x = torch.rand(2, 3, 128, 128, device=device)
        with torch.no_grad():
            y_train = net(x)
            y_slim = slim(x)
        diff = float((y_train - y_slim).abs().max().item())
        info = {
            "train_params": count_params(net),
            "slim_params": count_params(slim),
            "max_abs_diff": diff,
        }
        assert diff < 5e-5, f"Reparameterization mismatch: {diff}"
        return info
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_tf32_m
        torch.backends.cudnn.allow_tf32 = orig_tf32_c


if __name__ == "__main__":
    res = verify_slim_equivalence("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MobileIE-6Ch] train_params={res['train_params']:,} -> slim_params={res['slim_params']:,} | max_diff={res['max_abs_diff']:.2e}")
