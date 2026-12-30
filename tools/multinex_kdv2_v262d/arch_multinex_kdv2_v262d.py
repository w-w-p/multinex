#!/usr/bin/env python3
"""SA8295P Car-Deployable Single-Frame Multinex Architecture: `Multinex-KDv2-V262D` (v2 Sharp-Contrast).

Evolved directly from `ET / KD_v2 C16` (`MultinexV2`: `PixelUnshuffle(2)` -> BN-folded Conv+ReLU
pyramid -> `PixelShuffle(2)`) by absorbing the two core strengths of `Multinex V26.2 D`:
  1. In-Graph `V26.2 D` Ambient Green-Floodlight Suppression & Strictly Zero-Luma UV Chroma Head:
     - `H/16` (`60x48`) wide-field ambient normalized chromaticity bottleneck + `LightSE` global gate.
     - Strictly zero-luma `(dCb, dCr) -> RGB` projection (`0.299*dR + 0.587*dG + 0.114*dB == 0`), making it
       mathematically IMPOSSIBLE for the additive color head to steal luminance and blur `1x` edges!
     - Localized `B > max(R, G)` royal-blue CN license-plate hue recovery + `V26.2 D` `finish()` bright-emitter
       (`>178 DN` emerald green LEDs / `>=235 DN` white headlights) & daytime identity lock.
  2. `V26.2 D` Coherence-Gated `1x` Native Multiplicative Texture & Haze-Free Contrast:
     - Keeps `MultinexV2`'s lossless `PixelUnshuffle(2)` (`SpaceToDepth(2)`) entry + `V26.2 D`'s exposure-
       normalized relative high-pass `hp_h2 = (y_h2 - low5) / (low5 + 0.014)`.
     - Multiplicative `1x` Retinex equation (`g_1x >= 1.0`, tightly capped dark toe `<= 10.5 DN` for zero
       milky fog) acting on coherence-gated native `960x768` pixels:
         `y_enh = g_1x * (y_smooth_1x + w_struct_1x * (y_1x - y_smooth_1x)) + ped_1x + shuffle(sub4_h2)`
       where `w_struct_1x in [0.28, 1.45]` boosts `1x` coherent ceiling pipes, arch seams, car grilles, and
       wheel spokes while damping uncorrelated `1`-pixel shot noise on flat concrete floors!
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

from arch_mobileie_6ch import MBRConv3, MBRConv1


def make_fixed_1x1(weight_matrix: list[list[float]]) -> nn.Conv2d:
    out_c = len(weight_matrix)
    in_c = len(weight_matrix[0])
    conv = nn.Conv2d(in_c, out_c, 1, 1, 0, bias=False)
    with torch.no_grad():
        conv.weight.copy_(torch.tensor(weight_matrix, dtype=torch.float32).view(out_c, in_c, 1, 1))
    for p in conv.parameters():
        p.requires_grad_(False)
    return conv


class MultinexKDv2V262D(nn.Module):
    """Upgraded `ET / KD_v2 C16` (`MultinexV2`) with `V26.2 D` Color Constancy & Zero-Loss 1x Texture Gate."""

    def __init__(
        self,
        c1: int = 24,
        c2: int = 36,
        c3: int = 48,
        c4: int = 64,
        rep_scale: int = 4,
        slim: bool = False,
        ev_plate_guard: bool = False,
    ):
        super().__init__()
        self.cfg = (c1, c2, c3, c4)
        self.slim_mode = slim
        self.ev_plate_guard = ev_plate_guard

        Conv3 = (
            (lambda ic, oc: nn.Conv2d(ic, oc, 3, 1, 1))
            if slim
            else (lambda ic, oc: MBRConv3(ic, oc, rep_scale=rep_scale))
        )
        Conv1 = (
            (lambda ic, oc: nn.Conv2d(ic, oc, 1, 1, 0))
            if slim
            else (lambda ic, oc: MBRConv1(ic, oc, rep_scale=rep_scale))
        )

        # Fixed 1x1 projections (0 StridedSlice ops in QNN; exact zero-luma UV->RGB!)
        self.rgb_to_y = make_fixed_1x1([[0.299, 0.587, 0.114]])
        self.pick_r = make_fixed_1x1([[1.0, 0.0, 0.0]])
        self.pick_g = make_fixed_1x1([[0.0, 1.0, 0.0]])
        self.pick_b = make_fixed_1x1([[0.0, 0.0, 1.0]])
        # Exact BT.601 zero-luma UV->RGB: 0.299*dR + 0.587*dG + 0.114*dB == 0 identically!
        self.uv_to_rgb = make_fixed_1x1(
            [
                [0.0, 1.402],
                [-0.344136, -0.714136],
                [1.772, 0.0],
            ]
        )
        self.blue_proj = make_fixed_1x1([[-0.65], [-0.20], [1.28]])
        if ev_plate_guard:
            # Exact BT.601 zero-luma mint-green projection: 0.299*(-1.0) + 0.587*(0.72) + 0.114*(-1.084561) == 0
            self.green_proj = make_fixed_1x1([[-1.00], [0.72], [-1.084561]])

        self.unshuffle = nn.PixelUnshuffle(2)
        self.shuffle = nn.PixelShuffle(2)

        # Level 1 (H/2 = 480x384): [x_un(12), chrom_h2(3), hp_h2(1), y_h2(1)] = 17 channels
        self.enc1_in = Conv3(17, c1)
        self.enc1_b1 = Conv3(c1, c1)
        self.enc1_b2 = Conv3(c1, c1)

        # Level 2 (H/4 = 240x192)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc2_b1 = Conv3(c2, c2)
        self.enc2_b2 = Conv3(c2, c2)

        # Level 3 (H/8 = 120x96)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.enc3_b1 = Conv3(c3, c3)

        # Level 4 (H/16 = 60x48): V26.2 D ambient illuminant bottleneck + MultinexV2 LightSE
        self.down3 = nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1)
        self.bot_illum = Conv1(c4 + 4, c4)
        self.bot_b1 = Conv3(c4, c4)
        self.bot_b2 = Conv3(c4, c4)
        self.bot_se1 = nn.Conv2d(c4, c4 // 4, kernel_size=1, bias=True)
        self.bot_se2 = nn.Conv2d(c4 // 4, c4, kernel_size=1, bias=True)

        # Symmetric MultinexV2 Decoder (H/16 -> H/8 -> H/4 -> H/2)
        self.up3_proj = Conv1(c4, c3)
        self.dec3 = Conv3(c3, c3)

        self.up2_proj = Conv1(c3, c2)
        self.dec2 = Conv3(c2, c2)

        self.up1_proj = Conv1(c2, c1)
        self.dec1_a = Conv3(c1, c1)
        self.dec1_b = Conv3(c1, c1)

        # Strictly Decoupled Multiplicative Luma + Native 1x Structure Gate + Zero-Luma UV Chroma Heads
        self.head_gain = Conv3(c1, 1)     # Multiplicative gain g in [1.0, 14.5] (cannot collapse to 0!)
        self.head_ped = Conv3(c1, 1)      # Capped dark toe in [0.0, 0.042] (<= 10.7 DN, zero milky fog!)
        self.head_wstruct = Conv3(c1, 1)  # Native 1x pixel detail gate in [0.28, 1.45]
        self.head_uv = Conv3(c1, 2)       # Pure zero-luma (dCb, dCr) green-suppression & object chroma
        self.head_detail4 = Conv3(c1, 4)  # 2x2 sub-pixel edge refinement -> DepthToSpace(2)

        if not slim:
            with torch.no_grad():
                nn.init.zeros_(self.head_gain.conv_out.weight)
                self.head_gain.conv_out.bias.fill_(-0.5)
                nn.init.zeros_(self.head_ped.conv_out.weight)
                self.head_ped.conv_out.bias.fill_(-1.2)
                nn.init.zeros_(self.head_wstruct.conv_out.weight)
                self.head_wstruct.conv_out.bias.fill_(0.5)
                nn.init.zeros_(self.head_uv.conv_out.weight)
                nn.init.zeros_(self.head_uv.conv_out.bias)
                nn.init.zeros_(self.head_detail4.conv_out.weight)
                nn.init.zeros_(self.head_detail4.conv_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        y_1x = self.rgb_to_y(x)

        # 1. MultinexV2 lossless SpaceToDepth(2) + V26.2 D normalized high-pass & chromaticity cues
        x_un = self.unshuffle(x)
        x_h2 = F.avg_pool2d(x, 2, 2)
        y_h2 = self.rgb_to_y(x_h2)
        chrom_h2 = x_h2 / (y_h2 + 0.020)

        low_h2 = F.avg_pool2d(y_h2, 5, 1, 2, count_include_pad=False)
        hp_h2 = torch.clamp((y_h2 - low_h2) / (low_h2 + 0.014), -4.5, 4.5)

        x_h16 = F.avg_pool2d(x_h2, 8, 8)
        y_h16 = self.rgb_to_y(x_h16)
        chrom_h16 = x_h16 / (y_h16 + 0.025)
        scene_y = F.adaptive_avg_pool2d(F.avg_pool2d(torch.clamp(y_h16, 0.0, 0.65), 4, 4), 1)
        day_keep = torch.clamp((scene_y - (64.0 / 255.0)) * (255.0 / 24.0), 0.0, 1.0)

        # 2. Encoder H/2 -> H/4 -> H/8 -> H/16
        e1_0 = F.relu(self.enc1_in(torch.cat([x_un, chrom_h2, hp_h2, y_h2], dim=1)))
        e1 = F.relu(self.enc1_b2(F.relu(self.enc1_b1(e1_0))) + e1_0)

        e2_0 = F.relu(self.down1(e1))
        e2 = F.relu(self.enc2_b2(F.relu(self.enc2_b1(e2_0))) + e2_0)

        e3_0 = F.relu(self.down2(e2))
        e3 = F.relu(self.enc3_b1(e3_0) + e3_0)

        e4_0 = F.relu(self.down3(e3))
        e4_i = F.relu(self.bot_illum(torch.cat([e4_0, chrom_h16, y_h16], dim=1)))
        e4_1 = F.relu(self.bot_b1(e4_i) + e4_0)
        e4_2 = F.relu(self.bot_b2(e4_1) + e4_1)
        se = torch.sigmoid(self.bot_se2(F.relu(self.bot_se1(F.adaptive_avg_pool2d(F.avg_pool2d(e4_2, 4, 4), 1)))))
        b = e4_2 * se

        # 3. Decoder H/16 -> H/8 -> H/4 -> H/2
        u3 = F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = F.relu(self.dec3(self.up3_proj(u3) + e3))

        u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = F.relu(self.dec2(self.up2_proj(u2) + e2))

        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1_0 = F.relu(self.dec1_a(self.up1_proj(u1) + e1))
        d1 = F.relu(self.dec1_b(d1_0) + d1_0)

        # 4. Localized royal-blue CN license-plate hue guard (B > max(R, G))
        r_h2 = self.pick_r(x_h2)
        g_h2_c = self.pick_g(x_h2)
        b_h2 = self.pick_b(x_h2)
        b_dom = F.relu(b_h2 - torch.maximum(r_h2, g_h2_c) - (0.8 / 255.0))
        b_mr = b_h2 - r_h2
        b_loc = F.relu(b_mr - F.avg_pool2d(b_mr, 11, 1, 5, count_include_pad=False))
        blue_delta = torch.clamp(
            F.avg_pool2d(torch.minimum(b_dom, b_loc * 1.6), 3, 1, 1, count_include_pad=False) * 2.1,
            0.0,
            25.0 / 255.0,
        )

        # 5. Strictly Multiplicative Coherence-Gated 1x Native Texture + Zero-Luma UV Chroma
        g_h2 = 1.0 + 13.5 * torch.sigmoid(self.head_gain(d1))
        ped_h2 = 0.042 * torch.sigmoid(self.head_ped(d1))
        wst_h2 = 0.28 + 1.17 * torch.sigmoid(self.head_wstruct(d1))
        uv_h2 = 0.35 * torch.tanh(self.head_uv(d1))
        chroma_h2 = self.uv_to_rgb(uv_h2) + self.blue_proj(blue_delta)
        if self.ev_plate_guard:
            r_glob = F.adaptive_avg_pool2d(F.avg_pool2d(self.pick_r(x_h16), 4, 4), 1)
            g_glob = F.adaptive_avg_pool2d(F.avg_pool2d(self.pick_g(x_h16), 4, 4), 1)
            b_glob = F.adaptive_avg_pool2d(F.avg_pool2d(self.pick_b(x_h16), 4, 4), 1)
            not_green_flood = 1.0 - torch.clamp((g_glob - 1.32 * r_glob - (2.5 / 255.0)) * (255.0 / 5.5), 0.0, 1.0)
            g_exc_glob = F.relu(g_glob - 0.5 * (r_glob + b_glob))
            g_dom = F.relu(g_h2_c - torch.maximum(r_h2, b_h2) - (4.0 / 255.0))
            g_above_env = F.relu((g_h2_c - 0.5 * (r_h2 + b_h2)) - g_exc_glob - (3.5 / 255.0))
            mint_hue = torch.clamp((r_h2 - b_h2 + (3.0 / 255.0)) * (255.0 / 4.5), 0.0, 1.0)
            y_ok = torch.clamp((y_h2 - (12.0 / 255.0)) * (255.0 / 8.0), 0.0, 1.0)
            ev_raw = torch.minimum(g_dom, g_above_env * 1.4) * mint_hue * y_ok * not_green_flood
            ev_green_delta = torch.clamp(
                F.avg_pool2d(ev_raw, 3, 1, 1, count_include_pad=False) * 1.15,
                0.0,
                22.0 / 255.0,
            )
            chroma_h2 = chroma_h2 + self.green_proj(ev_green_delta)
        sub4_h2 = 0.16 * torch.tanh(self.head_detail4(d1))

        g_1x = F.interpolate(g_h2, size=(h, w), mode="bilinear", align_corners=False)
        ped_1x = F.interpolate(ped_h2, size=(h, w), mode="bilinear", align_corners=False)
        wst_1x = F.interpolate(wst_h2, size=(h, w), mode="bilinear", align_corners=False)
        y_smooth_1x = F.interpolate(y_h2, size=(h, w), mode="bilinear", align_corners=False)
        chroma_1x = F.interpolate(chroma_h2, size=(h, w), mode="bilinear", align_corners=False)
        det_y_1x = self.shuffle(sub4_h2)

        y_struct_1x = y_smooth_1x + wst_1x * (y_1x - y_smooth_1x)
        y_enh = g_1x * y_struct_1x + ped_1x + det_y_1x
        rgb_enh = torch.clamp(y_enh + chroma_1x, 0.0, 1.0)

        # 6. V26.2 D finish() Bright Emitter (>178 DN colored LEDs / >=235 DN lamps) & Daytime Lock
        emit_keep = torch.clamp((x - 0.70) * 3.5, 0.0, 1.0)
        a_keep = torch.maximum(emit_keep, day_keep)
        return torch.clamp(rgb_enh + a_keep * (x - rgb_enh), 0.0, 1.0)

    def slim(self) -> "MultinexKDv2V262D":
        self.eval()
        net_slim = MultinexKDv2V262D(*self.cfg, slim=True, ev_plate_guard=self.ev_plate_guard).to(next(self.parameters()).device)
        sd = net_slim.state_dict()
        for name, mod in self.named_modules():
            if isinstance(mod, (MBRConv3, MBRConv1)):
                w_key, b_key = f"{name}.weight", f"{name}.bias"
                if w_key in sd:
                    w, b = mod.slim()
                    sd[w_key], sd[b_key] = w, b
            elif isinstance(mod, nn.Conv2d):
                w_key, b_key = f"{name}.weight", f"{name}.bias"
                if w_key in sd:
                    sd[w_key] = mod.weight.detach().clone()
                    if mod.bias is not None and b_key in sd:
                        sd[b_key] = mod.bias.detach().clone()
        net_slim.load_state_dict(sd, strict=True)
        net_slim.eval()
        return net_slim


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
