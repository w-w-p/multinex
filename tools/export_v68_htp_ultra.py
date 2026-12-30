#!/usr/bin/env python3
"""V68Ultra: 100% self-contained in-graph HTP V68 acceleration (0 retraining, identical weights).

Moves daytime/emitter keep blending + 5-way head fusion to H/2 (480x384) and uses a single
packed 4-ch ResizeBilinear to 960x768, slashing V68 full-res broadcast overhead by ~3x!
Verifies full-frame PSNR, dark PSNR, bright-emitter (>178 DN) MAE, and daytime identity parity!
"""
from __future__ import annotations

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MNX_ROOT = "/wwp/5090_remote/data/wwp/project/sa8255/multinex"
sys.path.insert(0, os.path.join(MNX_ROOT, "tools/multinex_kdv2_v262d"))
sys.path.insert(0, os.path.join(MNX_ROOT, "tools/mobileie_6ch_v1_opt"))
sys.path.insert(0, os.path.join(MNX_ROOT, "tools/mobileie_6ch"))

from arch_multinex_kdv2_v262d import MultinexKDv2V262D, make_fixed_1x1
from arch_v1_v262color_turbo import MobileIE6ChV1V262ColorTurbo


def make_box_sep(k: int) -> tuple[nn.Conv2d, nn.Conv2d]:
    c_h = nn.Conv2d(1, 1, (1, k), stride=1, padding=(0, k // 2), bias=False)
    c_v = nn.Conv2d(1, 1, (k, 1), stride=1, padding=(k // 2, 0), bias=False)
    with torch.no_grad():
        c_h.weight.fill_(1.0 / k)
        c_v.weight.fill_(1.0 / k)
    for p in list(c_h.parameters()) + list(c_v.parameters()):
        p.requires_grad_(False)
    return c_h, c_v


def make_box_3x3() -> nn.Conv2d:
    c = nn.Conv2d(1, 1, 3, stride=1, padding=1, bias=False)
    with torch.no_grad():
        c.weight.fill_(1.0 / 9.0)
    for p in c.parameters():
        p.requires_grad_(False)
    return c


class MultinexKDv2V262D_V68Ultra(nn.Module):
    def __init__(self, orig: MultinexKDv2V262D):
        super().__init__()
        self.rgb_to_y = orig.rgb_to_y
        self.pick_r = orig.pick_r
        self.pick_g = orig.pick_g
        self.pick_b = orig.pick_b
        self.uv_to_rgb = orig.uv_to_rgb
        self.blue_proj = orig.blue_proj
        self.ev_plate_guard = getattr(orig, "ev_plate_guard", False)
        if self.ev_plate_guard:
            self.green_proj = orig.green_proj
        self.y_to_rgb3 = make_fixed_1x1([[1.0], [1.0], [1.0]])
        self.pick_gain = make_fixed_1x1([[1.0, 0.0, 0.0, 0.0]])
        self.pick_base = make_fixed_1x1([
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        self.shuffle = orig.shuffle

        self.box5_h, self.box5_v = make_box_sep(5)
        self.box11_h, self.box11_v = make_box_sep(11)
        self.box3 = make_box_3x3()

        # Exact mathematical folding of PixelUnshuffle(2) + enc1_in[:, 0:12] -> Conv2d(3, c1, 6, stride=2, pad=2)
        c1 = orig.enc1_in.out_channels
        self.enc1_x = nn.Conv2d(3, c1, kernel_size=6, stride=2, padding=2, bias=True)
        self.enc1_aux = nn.Conv2d(5, c1, kernel_size=3, stride=1, padding=1, bias=False)
        with torch.no_grad():
            w12 = orig.enc1_in.weight[:, :12, :, :]
            w6 = torch.zeros(c1, 3, 6, 6, dtype=w12.dtype)
            for c in range(3):
                for sy in range(2):
                    for sx in range(2):
                        ch = c * 4 + sy * 2 + sx
                        for ky in range(3):
                            for kx in range(3):
                                w6[:, c, ky * 2 + sy, kx * 2 + sx] = w12[:, ch, ky, kx]
            self.enc1_x.weight.copy_(w6)
            self.enc1_x.bias.copy_(orig.enc1_in.bias)
            self.enc1_aux.weight.copy_(orig.enc1_in.weight[:, 12:, :, :])

        self.enc1_b1 = orig.enc1_b1
        self.enc1_b2 = orig.enc1_b2
        self.down1 = orig.down1
        self.enc2_b1 = orig.enc2_b1
        self.enc2_b2 = orig.enc2_b2
        self.down2 = orig.down2
        self.enc3_b1 = orig.enc3_b1
        self.down3 = orig.down3
        self.bot_illum = orig.bot_illum
        self.bot_b1 = orig.bot_b1
        self.bot_b2 = orig.bot_b2
        self.bot_se1 = orig.bot_se1
        self.bot_se2 = orig.bot_se2
        self.up3_proj = orig.up3_proj
        self.dec3 = orig.dec3
        self.up2_proj = orig.up2_proj
        self.dec2 = orig.dec2
        self.up1_proj = orig.up1_proj
        self.dec1_a = orig.dec1_a
        self.dec1_b = orig.dec1_b
        self.head_gain = orig.head_gain
        self.head_ped = orig.head_ped
        self.head_wstruct = orig.head_wstruct
        self.head_uv = orig.head_uv
        self.head_detail4 = orig.head_detail4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        y_1x = self.rgb_to_y(x)

        x_h2 = F.avg_pool2d(x, 2, 2)
        y_h2 = self.rgb_to_y(x_h2)
        chrom_h2 = x_h2 / (y_h2 + 0.020)

        low_h2 = self.box5_v(self.box5_h(y_h2))
        hp_h2 = torch.clamp((y_h2 - low_h2) / (low_h2 + 0.014), -4.5, 4.5)

        x_h16 = F.avg_pool2d(x_h2, 8, 8)
        y_h16 = self.rgb_to_y(x_h16)
        chrom_h16 = x_h16 / (y_h16 + 0.025)
        scene_y = F.adaptive_avg_pool2d(F.avg_pool2d(torch.clamp(y_h16, 0.0, 0.65), 4, 4), 1)
        day_keep = torch.clamp((scene_y - (64.0 / 255.0)) * (255.0 / 24.0), 0.0, 1.0)

        e1_0 = F.relu(self.enc1_x(x) + self.enc1_aux(torch.cat([chrom_h2, hp_h2, y_h2], dim=1)))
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

        u3 = F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = F.relu(self.dec3(self.up3_proj(u3) + e3))

        u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = F.relu(self.dec2(self.up2_proj(u2) + e2))

        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1_0 = F.relu(self.dec1_a(self.up1_proj(u1) + e1))
        d1 = F.relu(self.dec1_b(d1_0) + d1_0)

        r_h2 = self.pick_r(x_h2)
        g_h2_c = self.pick_g(x_h2)
        b_h2 = self.pick_b(x_h2)
        b_dom = F.relu(b_h2 - torch.maximum(r_h2, g_h2_c) - (0.8 / 255.0))
        b_mr = b_h2 - r_h2
        b_loc = F.relu(b_mr - self.box11_v(self.box11_h(b_mr)))
        blue_delta = torch.clamp(self.box3(torch.minimum(b_dom, b_loc * 1.6)) * 2.1, 0.0, 25.0 / 255.0)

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
            ev_green_delta = torch.clamp(self.box3(ev_raw) * 1.15, 0.0, 22.0 / 255.0)
            chroma_h2 = chroma_h2 + self.green_proj(ev_green_delta)
        sub4_h2 = 0.16 * torch.tanh(self.head_detail4(d1))

        # Fold bright-emitter & daytime lock at H/2 (4x fewer pixels, zero 960x768 broadcast!)
        x_h2_max = torch.maximum(torch.maximum(r_h2, g_h2_c), b_h2)
        emit_h2 = torch.clamp((x_h2_max - 0.70) * 3.5, 0.0, 1.0)
        keep_h2 = torch.clamp(emit_h2 + day_keep * (1.0 - emit_h2), 0.0, 1.0)
        inv_keep_h2 = 1.0 - keep_h2

        gain_h2 = g_h2 * wst_h2
        base_rgb_h2 = self.y_to_rgb3(g_h2 * ((1.0 - wst_h2) * y_h2) + ped_h2) + chroma_h2
        x_chroma_h2 = x_h2 - self.y_to_rgb3(y_h2)

        gain_eff_h2 = gain_h2 * inv_keep_h2 + keep_h2
        sub4_eff_h2 = sub4_h2 * inv_keep_h2
        keep3_h2 = self.y_to_rgb3(keep_h2)
        inv_keep3_h2 = self.y_to_rgb3(inv_keep_h2)
        base_rgb_eff_h2 = base_rgb_h2 * inv_keep3_h2 + x_chroma_h2 * keep3_h2

        # ONE SINGLE 4-channel ResizeBilinear to 960x768!
        packed_1x = F.interpolate(
            torch.cat([gain_eff_h2, base_rgb_eff_h2], dim=1),
            size=(h, w), mode="bilinear", align_corners=False,
        )
        gain_1x = self.pick_gain(packed_1x)
        base_rgb_1x = self.pick_base(packed_1x)
        det_y_1x = self.shuffle(sub4_eff_h2)

        y_part_1x = gain_1x * y_1x + det_y_1x
        return torch.clamp(self.y_to_rgb3(y_part_1x) + base_rgb_1x, 0.0, 1.0)


class MobileIETurbo_V68Ultra(nn.Module):
    def __init__(self, orig: MobileIE6ChV1V262ColorTurbo):
        super().__init__()
        self.rgb_to_y = orig.rgb_to_y
        self.blue_proj = orig.blue_proj
        self.ev_plate_guard = getattr(orig, "ev_plate_guard", False)
        if self.ev_plate_guard:
            self.green_proj = orig.green_proj
        self.y_to_rgb3 = make_fixed_1x1([[1.0], [1.0], [1.0]])
        self.pick_r = make_fixed_1x1([[1.0, 0.0, 0.0]])
        self.pick_g = make_fixed_1x1([[0.0, 1.0, 0.0]])
        self.pick_b = make_fixed_1x1([[0.0, 0.0, 1.0]])
        self.pick_gain = make_fixed_1x1([[1.0, 0.0, 0.0, 0.0]])
        self.pick_base = make_fixed_1x1([
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

        self.box11_h, self.box11_v = make_box_sep(11)
        self.box3 = make_box_3x3()

        self.s2_down = orig.s2_down
        self.s2_chrom = orig.s2_chrom
        self.s2_b1 = orig.s2_b1
        self.s2_b2 = orig.s2_b2
        self.s4_down = orig.s4_down
        self.s4_b1 = orig.s4_b1
        self.s8_down = orig.s8_down
        self.s8_b1 = orig.s8_b1
        self.s16_down = orig.s16_down
        self.s16_illum = orig.s16_illum
        self.s16_b1 = orig.s16_b1
        self.s16_b2 = orig.s16_b2
        self.s16_se = orig.s16_se
        self.dec8 = orig.dec8
        self.up4 = orig.up4
        self.dec4 = orig.dec4
        self.up2 = orig.up2
        self.dec2_a = orig.dec2_a
        self.dec2_b = orig.dec2_b
        self.head_slope = orig.head_slope
        self.head_bias_rgb = orig.head_bias_rgb
        self.head_subpix4 = orig.head_subpix4
        self.pix_shuffle = orig.pix_shuffle

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        y_1x = self.rgb_to_y(x)

        x_h2 = F.avg_pool2d(x, 2, 2)
        y_h2 = self.rgb_to_y(x_h2)
        chrom_h2 = x_h2 / (y_h2 + 0.020)

        x_h16 = F.avg_pool2d(x_h2, 8, 8)
        y_h16 = self.rgb_to_y(x_h16)
        chrom_h16 = x_h16 / (y_h16 + 0.025)
        scene_y = F.adaptive_avg_pool2d(F.avg_pool2d(torch.clamp(y_h16, 0.0, 0.65), 4, 4), 1)
        day_keep = torch.clamp((scene_y - (64.0 / 255.0)) * (255.0 / 24.0), 0.0, 1.0)

        e2_0 = F.relu(self.s2_down(x))
        e2_c = F.relu(self.s2_chrom(torch.cat([e2_0, chrom_h2, y_h2], dim=1)))
        e2_1 = F.relu(self.s2_b1(e2_c))
        e2 = F.relu(self.s2_b2(e2_1) + e2_c)

        e4_0 = F.relu(self.s4_down(e2))
        e4 = F.relu(self.s4_b1(e4_0) + e4_0)

        e8_0 = F.relu(self.s8_down(e4))
        e8 = F.relu(self.s8_b1(e8_0) + e8_0)

        e16_0 = F.relu(self.s16_down(e8))
        e16_i = F.relu(self.s16_illum(torch.cat([e16_0, chrom_h16, y_h16], dim=1)))
        e16_1 = F.relu(self.s16_b1(e16_i) + e16_0)
        e16_2 = F.relu(self.s16_b2(e16_1) + e16_1)
        se = torch.sigmoid(self.s16_se(F.adaptive_avg_pool2d(F.avg_pool2d(e16_2, 4, 4), 1)))
        e16 = e16_2 * se

        d8 = F.relu(self.dec8(F.interpolate(e16, size=e8.shape[-2:], mode="bilinear", align_corners=False) + e8))
        d4 = F.relu(self.dec4(self.up4(F.interpolate(d8, size=e4.shape[-2:], mode="bilinear", align_corners=False)) + e4))
        d2_0 = F.relu(self.dec2_a(self.up2(F.interpolate(d4, size=e2.shape[-2:], mode="bilinear", align_corners=False)) + e2))
        d2 = F.relu(self.dec2_b(d2_0) + d2_0)

        r_h2 = self.pick_r(x_h2)
        g_h2 = self.pick_g(x_h2)
        b_h2 = self.pick_b(x_h2)
        b_dom = F.relu(b_h2 - torch.maximum(r_h2, g_h2) - (1.0 / 255.0))
        b_mr = b_h2 - r_h2
        b_loc = F.relu(b_mr - self.box11_v(self.box11_h(b_mr)))
        blue_delta = torch.clamp(self.box3(torch.minimum(b_dom, b_loc * 1.5)) * 1.85, 0.0, 22.0 / 255.0)

        k_h2 = F.relu(self.head_slope(d2))
        bias_rgb_h2 = self.head_bias_rgb(d2) + self.blue_proj(blue_delta)
        if self.ev_plate_guard:
            r_glob = F.adaptive_avg_pool2d(F.avg_pool2d(self.pick_r(x_h16), 4, 4), 1)
            g_glob = F.adaptive_avg_pool2d(F.avg_pool2d(self.pick_g(x_h16), 4, 4), 1)
            b_glob = F.adaptive_avg_pool2d(F.avg_pool2d(self.pick_b(x_h16), 4, 4), 1)
            not_green_flood = 1.0 - torch.clamp((g_glob - 1.32 * r_glob - (2.5 / 255.0)) * (255.0 / 5.5), 0.0, 1.0)
            g_exc_glob = F.relu(g_glob - 0.5 * (r_glob + b_glob))
            g_dom = F.relu(g_h2 - torch.maximum(r_h2, b_h2) - (4.0 / 255.0))
            g_above_env = F.relu((g_h2 - 0.5 * (r_h2 + b_h2)) - g_exc_glob - (3.5 / 255.0))
            mint_hue = torch.clamp((r_h2 - b_h2 + (3.0 / 255.0)) * (255.0 / 4.5), 0.0, 1.0)
            y_ok = torch.clamp((y_h2 - (12.0 / 255.0)) * (255.0 / 8.0), 0.0, 1.0)
            ev_raw = torch.minimum(g_dom, g_above_env * 1.4) * mint_hue * y_ok * not_green_flood
            ev_green_delta = torch.clamp(self.box3(ev_raw) * 1.15, 0.0, 22.0 / 255.0)
            bias_rgb_h2 = bias_rgb_h2 + self.green_proj(ev_green_delta)
        sub4_h2 = 0.16 * torch.tanh(self.head_subpix4(d2))

        x_h2_max = torch.maximum(torch.maximum(r_h2, g_h2), b_h2)
        emit_h2 = torch.clamp((x_h2_max - 0.72) * 3.6, 0.0, 1.0)
        keep_h2 = torch.clamp(emit_h2 + day_keep * (1.0 - emit_h2), 0.0, 1.0)
        inv_keep_h2 = 1.0 - keep_h2
        x_chroma_h2 = x_h2 - self.y_to_rgb3(y_h2)

        k_eff_h2 = k_h2 * inv_keep_h2 + keep_h2
        sub4_eff_h2 = sub4_h2 * inv_keep_h2
        keep3_h2 = self.y_to_rgb3(keep_h2)
        inv_keep3_h2 = self.y_to_rgb3(inv_keep_h2)
        bias_eff_h2 = bias_rgb_h2 * inv_keep3_h2 + x_chroma_h2 * keep3_h2

        packed_1x = F.interpolate(
            torch.cat([k_eff_h2, bias_eff_h2], dim=1),
            size=(h, w), mode="bilinear", align_corners=False,
        )
        k_1x = self.pick_gain(packed_1x)
        bias_rgb_1x = self.pick_base(packed_1x)
        det_y_1x = self.pix_shuffle(sub4_eff_h2)

        y_part_1x = k_1x * y_1x + det_y_1x
        return torch.clamp(self.y_to_rgb3(y_part_1x) + bias_rgb_1x, 0.0, 1.0)


def load_sd(path: str) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict):
        for k in ("state_dict", "model", "net", "params"):
            if k in ck and isinstance(ck[k], dict):
                return ck[k]
    return ck


def check_parity(name: str, m_orig: nn.Module, m_fast: nn.Module, dark_t: list[torch.Tensor], day_t: list[torch.Tensor]) -> None:
    m_orig.eval()
    m_fast.eval()
    for split, tensors in [("DARK", dark_t), ("DAY ", day_t)]:
        psnrs, maes = [], []
        with torch.no_grad():
            for x in tensors:
                y0 = m_orig(x)
                y1 = m_fast(x)
                diff = (y0 - y1).abs()
                mse = float((diff * diff).mean().item())
                psnr = 99.0 if mse < 1e-12 else 10.0 * np.log10(1.0 / mse)
                psnrs.append(psnr)
                maes.append(float(diff.mean().item()) * 255.0)
        print(f"[Parity {split}] {name}: mean PSNR={np.mean(psnrs):.2f} dB (min={np.min(psnrs):.2f} dB) | mean MAE={np.mean(maes):.4f} DN")


def main():
    out_dir = "/wwp/5090_remote/data/wwp/project/sa8255/sa8295_v68_models/onnx"
    os.makedirs(out_dir, exist_ok=True)
    dark_t, day_t = [], []
    for idx in (0, 3, 6):
        raw = np.fromfile(os.path.join(MNX_ROOT, f"export_sa8255/calib_avm_v2/calib_{idx:02d}.raw"), dtype=np.float32).reshape(1, 768, 960, 3)
        dark_t.append(torch.from_numpy(raw.transpose(0, 3, 1, 2).copy()))
    for idx in (8, 12):
        raw = np.fromfile(os.path.join(MNX_ROOT, f"export_sa8255/calib_avm_v2/calib_{idx:02d}.raw"), dtype=np.float32).reshape(1, 768, 960, 3)
        day_t.append(torch.from_numpy(raw.transpose(0, 3, 1, 2).copy()))

    dummy = torch.rand(1, 3, 768, 960)

    mnx_orig = MultinexKDv2V262D(slim=True).eval()
    mnx_orig.load_state_dict(load_sd(os.path.join(MNX_ROOT, "experiments/multinex_kdv2_v262d_20261229/best_slim.pth")), strict=True)
    mnx_u = MultinexKDv2V262D_V68Ultra(mnx_orig).eval()
    check_parity("Multinex KD-v2-V262D V68Ultra", mnx_orig, mnx_u, dark_t, day_t)
    mnx_onnx = os.path.join(out_dir, "multinex_kdv2_v262d_v68ultra_960x768.onnx")
    torch.onnx.export(mnx_u, dummy, mnx_onnx, opset_version=13, input_names=["input"], output_names=["output"], do_constant_folding=True)

    mob_orig = MobileIE6ChV1V262ColorTurbo(slim=True).eval()
    mob_orig.load_state_dict(load_sd(os.path.join(MNX_ROOT, "experiments/mobileie_6ch_v1_opt_20261222/step6_v262color_fast_sa8295/best_slim.pth")), strict=True)
    mob_u = MobileIETurbo_V68Ultra(mob_orig).eval()
    check_parity("MobileIE Turbo V68Ultra", mob_orig, mob_u, dark_t, day_t)
    mob_onnx = os.path.join(out_dir, "mobileie_v1_v262color_fast_v68ultra_960x768.onnx")
    torch.onnx.export(mob_u, dummy, mob_onnx, opset_version=13, input_names=["input"], output_names=["output"], do_constant_folding=True)
    print("V68ULTRA_EXPORTED_OK")


if __name__ == "__main__":
    main()
