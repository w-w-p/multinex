#!/usr/bin/env python3
"""Train, Reparameterize (`.slim()`), Blind-Verify, and Export Static Opset-13 ONNX for `Multinex-KDv2-V262D` (v2 Sharp).

Pixel-phase-aligned Dual-Teacher Distillation on `RTX 5090`:
  - Teacher 1: `MobileIE V1-V262Color (HQ)` (`960x768` full-resolution `3x3` trunk: crisp real-ISP fine texture
    `y_hf = 3.74 DN`, low pinhole noise `0.68%`, green spill `+1.08 DN`, royal-blue CN plate `B - R = +26 DN`).
  - Teacher 2: `Orin / V26.2 D` (`3.25M` + GPU `photometry.gain_rgb` & `photometry.finish` evaluated on the
    EXACT same pixel-phase-aligned input `lq_in`, providing deep haze-free dark contrast `P10` & extra multi-scale
    structural edge punch on coherent ceiling pipes, arch beams, car grilles, and wheel spokes!).
  - Strict zero-luma UV chroma head in `MultinexKDv2V262D` guarantees luminance MUST flow through `1x` native
    multiplicative gain `g_1x * (y_smooth_1x + wst_1x * (y_1x - y_smooth_1x))` + `PixelShuffle(2)` sub-pixel detail,
    eliminating additive `H/2` smearing!
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MNX_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
DATA_ROOT = os.environ.get("MULTINEX_DATA_ROOT", "/data/wwp/data")

for p in (
    THIS_DIR,
    os.path.join(MNX_ROOT, "tools/mobileie_6ch"),
    os.path.join(MNX_ROOT, "tools/mobileie_6ch_v1_opt"),
    os.path.join(MNX_ROOT, "tools/v262_lijing"),
    os.path.join(MNX_ROOT, "tools/v262"),
    os.path.join(MNX_ROOT, "tools/v261"),
    os.path.join(MNX_ROOT, "tools/v26"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_multinex_kdv2_v262d import MultinexKDv2V262D, count_params
from arch_v1_v262color import MobileIE6ChV1V262ColorSlim
from lab_model import Lab
from stage4_isp_2dnr_degrade import nv12_quantize
from train_v1_opt import _ycbcr, export_static_onnx, synthesize_post_isp_extreme_stage4
from verify_v1_v262color import aggregate_et_metrics, infer_1to1, load_rgb, measure_et_exact


def _make_gauss_kernel_2d(ksize: int, sigma: float, channels: int = 1) -> torch.Tensor:
    coords = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) * 0.5
    g1 = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g1 = g1 / g1.sum()
    g2 = torch.outer(g1, g1).view(1, 1, ksize, ksize)
    return g2.repeat(channels, 1, 1, 1)


class OrinV262DTeacherGPU(nn.Module):
    """Exact GPU batched execution of `Orin / V26.2 D` (`Single frame x 5` + `photometry.gain_rgb` & `finish`)."""

    def __init__(self, ckpt_path: str):
        super().__init__()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.lab = Lab(ck["calibration"], ck["compact"])
        self.lab.load_state_dict(ck["state"], strict=True)
        self.lab.eval()
        for p in self.lab.parameters():
            p.requires_grad_(False)

        self.register_buffer("g5_1", _make_gauss_kernel_2d(5, 0.85, 1))
        self.register_buffer("g9_1", _make_gauss_kernel_2d(9, 1.45, 1))
        self.register_buffer("g13_1", _make_gauss_kernel_2d(13, 2.0, 1))
        self.register_buffer("g11_3", _make_gauss_kernel_2d(11, 2.0, 3))

    def _blur_gauss(self, x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        pad = k.shape[-1] // 2
        return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), k, groups=x.shape[1])

    def _blur_box(self, x: torch.Tensor, ksize: int) -> torch.Tensor:
        pad = ksize // 2
        return F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), ksize, stride=1)

    @staticmethod
    def _ramp(x: torch.Tensor) -> torch.Tensor:
        v = torch.clamp(x, 0.0, 1.0)
        return v * v * (3.0 - 2.0 * v)

    @torch.no_grad()
    def forward(self, lq_01: torch.Tensor) -> torch.Tensor:
        b, _, h, w = lq_01.shape
        one = lq_01 * 255.0
        mid_rgb = torch.clamp(one[:, :, ::8, ::8], max=86.0).mean(dim=(2, 3), keepdim=True)
        gain = torch.clamp(22.0 / torch.clamp(mid_rgb, min=1.0), 0.48, 1.65)

        scaled = torch.clamp((one * gain) / 255.0, 0.0, 1.0)
        x_15 = scaled.repeat(1, 5, 1, 1)
        pred_t, merged_t, _ = self.lab(x_15)
        p = pred_t.float().clamp(0.0, 1.0) * 255.0
        source = torch.clamp(merged_t.float().clamp(0.0, 1.0) * 255.0 / gain, 0.0, 255.0)

        y0 = 0.299 * one[:, 0:1] + 0.587 * one[:, 1:2] + 0.114 * one[:, 2:3]
        y_src = 0.299 * source[:, 0:1] + 0.587 * source[:, 1:2] + 0.114 * source[:, 2:3]
        mid_y = y0[:, :, ::8, ::8].flatten(2).median(dim=-1).values.view(b, 1, 1, 1)
        day = self._ramp((mid_y - 57.0) / 25.0)
        bright = self._ramp((mid_y - 25.0) / 17.0)

        local_y = 0.55 * self._blur_gauss(y_src, self.g5_1) + 0.45 * y_src
        mapped = local_y + 0.52 * local_y * (255.0 - local_y) / (local_y + 42.0)
        c = self._blur_gauss(source - y_src, self.g11_3)
        c_mean = torch.clamp(c[:, :, ::8, ::8].mean(dim=(2, 3), keepdim=True), -6.0, 6.0)
        c = c - 0.65 * c_mean
        measured = mapped + c * (1.0 + 45.0 / (local_y + 35.0))
        a_b = 0.7 * bright
        p = p * (1.0 - a_b) + measured * a_b

        py = 0.299 * p[:, 0:1] + 0.587 * p[:, 1:2] + 0.114 * p[:, 2:3]
        core = self._blur_gauss(py, self.g9_1)
        coarse = self._blur_box(core, 17)
        d = core - coarse
        evidence = self._blur_box(y_src, 3) - self._blur_box(y_src, 17)
        accept = self._ramp((self._blur_box(d * evidence, 7) - 0.7) / 9.0)
        inc = accept * torch.clamp(0.53 * (py - core) + 0.43 * d, -8.0, 8.0)
        p = p + inc

        light = torch.maximum(self._blur_gauss(y0, self.g13_1), y0 * 0.86)
        a_hi = torch.maximum(self._ramp((light - 106.0) / 96.0), day)
        return torch.clamp(p * (1.0 - a_hi) + one * a_hi, 0.0, 255.0) / 255.0


class SharpFisheyeDistillDataset(Dataset):
    """High-resolution 1:1 native 960x768 crops (62%) + full-aspect 480x384 fisheye (38%).
    Strictly 0% overlap with `session_20261222_174412` and `pos05`.
    """

    def __init__(self, max_syn_gt: int = 1200, seed: int = 2026, ev_plate_guard: bool = False):
        self.seed = seed
        self.epoch = 0
        self.ev_plate_guard = ev_plate_guard
        rng = np.random.default_rng(seed)

        gt_paths = []
        for side in ("front", "back", "left", "right"):
            d = os.path.join(DATA_ROOT, f"captured_avm_data_v1_261130/{side}")
            if os.path.isdir(d):
                gt_paths.extend(sorted(glob.glob(os.path.join(d, "*.png"))) + sorted(glob.glob(os.path.join(d, "*.jpg"))))
        if len(gt_paths) > max_syn_gt:
            idx = rng.choice(len(gt_paths), size=max_syn_gt, replace=False)
            gt_paths = [gt_paths[i] for i in sorted(idx)]

        self.syn_gts_480 = []
        self.syn_gts_960_sub = []
        for i, p in enumerate(gt_paths):
            im960 = np.asarray(Image.open(p).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
            self.syn_gts_480.append(cv2.resize(im960, (480, 384), interpolation=cv2.INTER_AREA))
            if i % 2 == 0:
                self.syn_gts_960_sub.append(im960)

        self.real_dark_960 = []
        avm_dir = os.path.join(MNX_ROOT, "datasets/avm_real_nv12_paired_20261203/paired_png/low")
        for pos in ("pos01", "pos02", "pos03", "pos04"):
            for cam in range(4):
                lp = os.path.join(avm_dir, f"{pos}_cam{cam}.png")
                if os.path.isfile(lp):
                    self.real_dark_960.append(
                        np.asarray(Image.open(lp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
                    )

        for sess_name in ("session_20261209_153049", "session_20261209_175808"):
            uyvy_files = sorted(glob.glob(os.path.join(DATA_ROOT, f"et_avm_uyvy_capture/{sess_name}/*/*.uyvy")))
            for up in uyvy_files:
                raw = np.fromfile(up, dtype=np.uint8)
                if raw.size == 1920 * 1536 * 2:
                    arr = raw.reshape(1536, 960, 4)
                    y = arr[:, :, [1, 3]].reshape(1536, 1920).astype(np.float32)
                    u = np.repeat(arr[:, :, 0:1].astype(np.float32) - 128.0, 2, axis=1).reshape(1536, 1920)
                    v = np.repeat(arr[:, :, 2:3].astype(np.float32) - 128.0, 2, axis=1).reshape(1536, 1920)
                    rgb = np.clip(
                        np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], axis=-1) + 0.5,
                        0,
                        255,
                    ).astype(np.uint8)
                    self.real_dark_960.append(cv2.resize(rgb, (960, 768), interpolation=cv2.INTER_AREA))

        yy, xx = np.ogrid[-1.0:1.0:384j, -1.0:1.0:480j]
        rad = np.sqrt((xx * 1.04) ** 2 + (yy * 0.98) ** 2)
        self.fisheye_corner_mask = np.clip((1.18 - rad) / 0.10, 0.0, 1.0).astype(np.float32)[:, :, None]
        print(
            f"[SharpDistillData] {len(self.syn_gts_480)} syn_480 + {len(self.syn_gts_960_sub)} syn_960 + "
            f"{len(self.real_dark_960)} real_960 (20261222 & pos05 untouched)",
            flush=True,
        )

    def __len__(self) -> int:
        return max(len(self.syn_gts_480), 1200)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed * 999983 + self.epoch * 10037 + idx)
        u = rng.random()
        if self.real_dark_960 and u < 0.42:
            im960 = self.real_dark_960[int(rng.integers(0, len(self.real_dark_960)))]
            if rng.random() < 0.65:
                # 1:1 native 960x768 pixel pitch crop!
                top = int(rng.integers(0, 768 - 384 + 1))
                left = int(rng.integers(0, 960 - 480 + 1))
                lq = im960[top : top + 384, left : left + 480].copy()
            else:
                lq = cv2.resize(im960, (480, 384), interpolation=cv2.INTER_AREA)
        elif u < 0.50:
            gt = self.syn_gts_480[idx % len(self.syn_gts_480)].copy()
            lq = nv12_quantize(gt.astype(np.float32) * float(rng.uniform(0.58, 1.0)))
        else:
            if self.syn_gts_960_sub and rng.random() < 0.60:
                im960 = self.syn_gts_960_sub[int(rng.integers(0, len(self.syn_gts_960_sub)))]
                top = int(rng.integers(0, 768 - 384 + 1))
                left = int(rng.integers(0, 960 - 480 + 1))
                gt = im960[top : top + 384, left : left + 480].copy()
                lq = synthesize_post_isp_extreme_stage4(gt, rng, domain="avm_sa8255")
            else:
                gt = self.syn_gts_480[idx % len(self.syn_gts_480)].copy()
                lq = synthesize_post_isp_extreme_stage4(gt, rng, domain="avm_sa8255")
                if rng.random() < 0.65:
                    lq = np.clip(lq.astype(np.float32) * self.fisheye_corner_mask + 0.5, 0, 255).astype(np.uint8)

        if rng.random() < 0.5:
            lq = np.ascontiguousarray(lq[:, ::-1, :])

        # Inject small dark royal-blue CN license plate patch (12x28..20x46 px) on 30% of dark frames
        if rng.random() < 0.30 and lq.mean() < 55.0:
            ph = int(rng.integers(10, 22))
            pw = int(rng.integers(24, 48))
            py = int(rng.integers(90, 384 - ph - 60))
            px = int(rng.integers(80, 480 - pw - 80))
            base_b = float(rng.uniform(13.0, 38.0))
            base_g = base_b * float(rng.uniform(0.68, 0.88))
            base_r = base_b * float(rng.uniform(0.32, 0.54))
            plate = np.empty((ph, pw, 3), dtype=np.float32)
            plate[..., 0], plate[..., 1], plate[..., 2] = base_r, base_g, base_b
            for c_idx in range(4):
                cx0 = 3 + (c_idx * (pw - 6)) // 4
                plate[3 : ph - 3, cx0 : cx0 + 2, :] = base_b * float(rng.uniform(1.18, 1.60))
            lq_f = lq.astype(np.float32)
            lq_f[py : py + ph, px : px + pw] = plate
            lq = nv12_quantize(lq_f)

        # Inject realistic Chinese NEV green license plate (white-to-mint-green gradient + black characters)
        # on 28% of dark frames (14% distant/mid anywhere + 14% close-up bottom-band own-car plate!)
        if self.ev_plate_guard and rng.random() < 0.28 and lq.mean() < 60.0:
            lq_f = lq.astype(np.float32)
            if rng.random() < 0.50:
                ph = int(rng.integers(12, 26))
                pw = int(rng.integers(28, 60))
                py = int(rng.integers(80, 384 - ph - 50))
                px = int(rng.integers(60, 480 - pw - 60))
                n_chars = 6
            else:
                ph = int(rng.integers(40, 74))
                pw = int(rng.integers(180, 360))
                py = int(rng.integers(384 - ph - 8, 384 - ph + 1))
                px = int(rng.integers(max(20, (480 - pw) // 2 - 40), min(460 - pw, (480 - pw) // 2 + 40) + 1))
                n_chars = 7
            base_g = float(rng.uniform(26.0, 56.0))
            base_r = base_g * float(rng.uniform(0.62, 0.74))
            base_b = base_r * float(rng.uniform(0.86, 1.00))
            gy = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
            w_green = np.clip((gy - 0.15) / 0.55, 0.0, 1.0)
            top_v = base_g * float(rng.uniform(0.72, 0.88))
            plate = np.empty((ph, pw, 3), dtype=np.float32)
            plate[..., 0] = top_v * (1.0 - w_green) + base_r * w_green
            plate[..., 1] = top_v * (1.0 - w_green) + base_g * w_green
            plate[..., 2] = top_v * (1.0 - w_green) + base_b * w_green
            char_scale = float(rng.uniform(0.32, 0.52))
            cw = max(2, pw // (n_chars * 2 + 1))
            y0c, y1c = max(2, ph // 5), max(ph - 2, ph * 4 // 5)
            for ci in range(n_chars):
                cx0 = 3 + (ci * (pw - 6)) // n_chars
                plate[y0c:y1c, cx0 : min(pw - 2, cx0 + cw), :] *= char_scale
            lq_f[py : py + ph, px : px + pw] = plate
            lq = nv12_quantize(lq_f)

        return torch.from_numpy(lq.transpose(2, 0, 1).astype(np.float32) / 255.0)


@torch.no_grad()
def apply_green_charger_aug(lq: torch.Tensor, ev_plate_guard: bool = False) -> torch.Tensor:
    b, _, h, w = lq.shape
    device = lq.device
    do_aug = (torch.rand(b, 1, 1, 1, device=device) < 0.44).float()
    if do_aug.sum() == 0:
        return lq
    yy = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, w)
    cx = torch.empty(b, 1, 1, 1, device=device).uniform_(-0.8, 0.8)
    cy = torch.empty(b, 1, 1, 1, device=device).uniform_(-0.7, 0.7)
    if ev_plate_guard:
        sx = torch.empty(b, 1, 1, 1, device=device).uniform_(0.65, 1.45)
        sy = torch.empty(b, 1, 1, 1, device=device).uniform_(0.65, 1.45)
        spot = torch.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        g_boost = torch.empty(b, 1, 1, 1, device=device).uniform_(0.45, 1.35) * spot
        b_boost = g_boost * torch.empty(b, 1, 1, 1, device=device).uniform_(0.22, 0.45)
        add_g = torch.empty(b, 1, 1, 1, device=device).uniform_(0.018, 0.062) * spot
        add_b = 0.35 * add_g
    else:
        sx = torch.empty(b, 1, 1, 1, device=device).uniform_(0.40, 1.15)
        sy = torch.empty(b, 1, 1, 1, device=device).uniform_(0.40, 1.15)
        spot = torch.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        g_boost = torch.empty(b, 1, 1, 1, device=device).uniform_(0.28, 1.18) * spot
        b_boost = g_boost * torch.empty(b, 1, 1, 1, device=device).uniform_(0.06, 0.25)
        add_g = torch.empty(b, 1, 1, 1, device=device).uniform_(0.010, 0.056) * spot
        add_b = 0.22 * add_g

    y0 = 0.299 * lq[:, 0:1] + 0.587 * lq[:, 1:2] + 0.114 * lq[:, 2:3]
    valid_fov = torch.clamp((y0 - (1.0 / 255.0)) * 120.0, 0.0, 1.0)
    dark_w = torch.clamp(1.0 - (y0 - 0.35) * 2.5, 0.0, 1.0) * valid_fov

    r_a = lq[:, 0:1]
    g_a = torch.clamp(lq[:, 1:2] * (1.0 + g_boost * dark_w) + add_g * dark_w, 0.0, 1.0)
    b_a = torch.clamp(lq[:, 2:3] * (1.0 + b_boost * dark_w) + add_b * dark_w, 0.0, 1.0)
    return lq * (1.0 - do_aug) + torch.cat([r_a, g_a, b_a], dim=1) * do_aug


@torch.no_grad()
def build_sharp_v262d_target(
    lq_in: torch.Tensor,
    teach_v262d: OrinV262DTeacherGPU,
    teach_hq: nn.Module,
    ev_plate_guard: bool = False,
) -> torch.Tensor:
    """100% Pixel-Phase-Aligned Sharp Target:
      - Base full-res denoised texture from `V1-V262Color (HQ)` (`y_hf = 3.74 DN`, sharp ceiling/grilles, clean floor);
      - `Orin / V26.2 D` haze-free shadow contrast (`38%` `y_lf(V26.2 D)` + `62%` `y_lf(HQ)` -> deep black car contrast, 0 white fog!);
      - `Orin / V26.2 D` extra coherent structural micro-contrast (`+42%` on multi-scale coherent edges `m_struct`
        like ceiling pipes, arch ribs, car grilles, and wheel spokes, `0%` on uncorrelated single-pixel floor noise!).
    """
    t_hq = teach_hq(lq_in)
    t_d = teach_v262d(lq_in)

    yh, cbh, crh = _ycbcr(t_hq)
    yd, cbd, crd = _ycbcr(t_d)

    def box(z: torch.Tensor, k: int) -> torch.Tensor:
        p = k // 2
        return F.avg_pool2d(F.pad(z, (p, p, p, p), mode="reflect"), k, stride=1)

    # 1. Haze-free rich tone curve (deeper black car/arch contrast than HQ, brighter/safer floor than raw V26.2 D)
    yh_lf = box(yh, 9)
    yd_lf = box(yd, 9)
    y_lf = 0.62 * yh_lf + 0.38 * yd_lf

    # 2. Full-res crisp texture: keep 108% of HQ's clean 960x768 full-res detail EVERYWHERE (never dulls!),
    #    PLUS inject V26.2 D's coherent edge punch on multi-scale structural lines (ceiling ribs, arches, grilles)!
    yh_hp = yh - yh_lf
    yd_band = box(yd, 3) - box(yd, 13)
    yh_band = box(yh, 3) - box(yh, 13)
    # Multi-scale coherence: only positive where HQ and V26.2 D AGREE on structural edge sign!
    coherence = F.relu(yd_band * yh_band)
    m_struct = torch.clamp(box(coherence, 5) * 450.0, 0.0, 1.0)

    y_detail = 1.12 * yh_hp + m_struct * 0.45 * (yd_band - yh_band)
    y_tgt = torch.clamp(y_lf + y_detail, 0.0, 1.0)

    # 3. Clean green-free chrominance + vivid royal-blue & NEV green CN license-plate & warm yellow wall fidelity
    if ev_plate_guard:
        # Preserve 100% of upgraded HQ teacher chroma on saturated true-color objects (NEV green / blue plates / warm walls)
        hq_span = t_hq.max(dim=1, keepdim=True)[0] - t_hq.min(dim=1, keepdim=True)[0]
        w_hq_uv = 0.85 + 0.15 * torch.clamp((hq_span - 0.04) * 12.0, 0.0, 1.0)
        cb_tgt = w_hq_uv * cbh + (1.0 - w_hq_uv) * box(cbd, 5)
        cr_tgt = w_hq_uv * crh + (1.0 - w_hq_uv) * box(crd, 5)
    else:
        cb_tgt = 0.85 * cbh + 0.15 * box(cbd, 5)
        cr_tgt = 0.85 * crh + 0.15 * box(crd, 5)

    r = y_tgt + 1.402 * cr_tgt
    g = y_tgt - 0.344136 * cb_tgt - 0.714136 * cr_tgt
    b = y_tgt + 1.772 * cb_tgt
    rgb_tgt = torch.clamp(torch.cat([r, g, b], dim=1), 0.0, 1.0)

    y_in = 0.299 * lq_in[:, 0:1] + 0.587 * lq_in[:, 1:2] + 0.114 * lq_in[:, 2:3]
    scene_y = y_in.mean(dim=(2, 3), keepdim=True)
    day_k = torch.clamp((scene_y - (64.0 / 255.0)) * (255.0 / 24.0), 0.0, 1.0)
    emit_k = torch.clamp((lq_in - 0.70) * 3.5, 0.0, 1.0)
    keep = torch.maximum(emit_k, day_k)
    return torch.clamp(rgb_tgt + keep * (lq_in - rgb_tgt), 0.0, 1.0)


class SharpMultinexLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        lap = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        self.register_buffer("lap", lap)
        lh = torch.tensor([[0.5, 0.5], [-0.5, -0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        hl = torch.tensor([[0.5, -0.5], [0.5, -0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        self.register_buffer("haar_hf", torch.cat([lh, hl, hh], dim=0))

    def _grad(self, y: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(y, self.kx, padding=1)
        gy = F.conv2d(y, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, pred: torch.Tensor, teach: torch.Tensor):
        t_span = teach.max(dim=1, keepdim=True)[0] - teach.min(dim=1, keepdim=True)[0]
        w_col = 1.0 + 3.8 * torch.clamp((t_span - 0.05) * 6.0, 0.0, 1.0)

        l_charb = (torch.sqrt((pred - teach) ** 2 + 1e-8) * w_col).mean()
        py, pcb, pcr = _ycbcr(pred)
        ty, tcb, tcr = _ycbcr(teach)
        l_uv = ((pcb - tcb).abs() * w_col).mean() + ((pcr - tcr).abs() * w_col).mean()

        gp, gt = self._grad(py), self._grad(ty)
        # Signed anti-blur penalty: strongly penalizes under-sharpened edges (gt > gp)!
        l_edge = F.l1_loss(gp, gt) + 0.75 * F.relu(gt - gp).mean()
        l_lap = F.l1_loss(F.conv2d(py, self.lap, padding=1), F.conv2d(ty, self.lap, padding=1))
        l_haar = F.l1_loss(F.conv2d(py, self.haar_hf, stride=2), F.conv2d(ty, self.haar_hf, stride=2))

        total = 1.00 * l_charb + 0.75 * l_uv + 0.70 * l_edge + 0.65 * l_lap + 0.75 * l_haar
        return total, {
            "l1": round(float(l_charb.item()), 4),
            "uv": round(float(l_uv.item()), 4),
            "edge": round(float(l_edge.item()), 4),
            "lap": round(float(l_lap.item()), 4),
            "haar": round(float(l_haar.item()), 4),
        }


@torch.no_grad()
def calibrate_bn_full960_and_slim(
    model: MultinexKDv2V262D,
    ds: SharpFisheyeDistillDataset,
    device: torch.device,
) -> tuple[MultinexKDv2V262D, float]:
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None

    rng = np.random.default_rng(20261229)
    pool_960 = list(ds.real_dark_960[:80])
    for g480 in ds.syn_gts_480[:48]:
        deg = synthesize_post_isp_extreme_stage4(g480, rng, domain="avm_sa8255")
        deg = np.clip(deg.astype(np.float32) * ds.fisheye_corner_mask + 0.5, 0, 255).astype(np.uint8)
        pool_960.append(cv2.resize(deg, (960, 768), interpolation=cv2.INTER_LINEAR))

    rng.shuffle(pool_960)
    bs = 4
    n_use = min(len(pool_960), 96)
    for i in range(0, n_use - bs + 1, bs):
        arr = np.stack([pool_960[j].transpose(2, 0, 1) for j in range(i, i + bs)], axis=0).astype(np.float32) / 255.0
        tx = apply_green_charger_aug(torch.from_numpy(arr).to(device), ev_plate_guard=model.ev_plate_guard)
        _ = model(tx)

    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1
    model.eval()
    slim_net = model.slim().to(device).eval()

    orig_m, orig_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x_chk = torch.from_numpy(pool_960[0].transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(device)
    diff = float((model(x_chk) - slim_net(x_chk)).abs().max().item())
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = orig_m, orig_c
    assert diff < 1e-4, f"Slimming parity failed: {diff}"
    return slim_net, diff


@torch.no_grad()
def run_blind_verification(net: nn.Module, teach_hq: nn.Module, device: torch.device) -> dict:
    net.eval()
    et96_root = Path(DATA_ROOT) / "et_avm_uyvy_capture/session_20261222_174412_bt601_full_png"
    cams = ("front_video52", "right_video54", "left_video53", "rear_video51")

    rows = []
    hp_ncc_vs_hq = []
    per_cam_abs_green = {}
    blue_plate_info = {}
    ev_green_plate_info = {}

    if et96_root.is_dir():
        for cam in cams:
            cam_dir = et96_root / cam
            if not cam_dir.is_dir():
                continue
            cam_rows = []
            for p in sorted(cam_dir.glob("*.png")):
                inp_raw = load_rgb(p)
                inp = cv2.resize(inp_raw, (960, 768), interpolation=cv2.INTER_AREA) if inp_raw.shape[:2] != (768, 960) else inp_raw
                pr = infer_1to1(net, inp, device)
                hq = infer_1to1(teach_hq, inp, device)
                row = measure_et_exact(inp, pr)
                rows.append(row)
                cam_rows.append(row)

                py = cv2.cvtColor(pr, cv2.COLOR_RGB2GRAY).astype(np.float32)
                hy = cv2.cvtColor(hq, cv2.COLOR_RGB2GRAY).astype(np.float32)
                p_band = py - cv2.GaussianBlur(py, (9, 9), 2.0)
                h_band = hy - cv2.GaussianBlur(hy, (9, 9), 2.0)
                ncc = float(np.corrcoef(p_band[64:560, 140:820].reshape(-1), h_band[64:560, 140:820].reshape(-1))[0, 1])
                if np.isfinite(ncc):
                    hp_ncc_vs_hq.append(ncc)

                if cam == "left_video53" and "000004" in p.name:
                    hq_crop = hq[366:380, 411:443].astype(np.float32)
                    p_crop = pr[366:380, 411:443].astype(np.float32)
                    b_mask = (hq_crop[..., 2] - hq_crop[..., 0]) > 14.0
                    px = p_crop[b_mask] if b_mask.sum() >= 6 else p_crop.reshape(-1, 3)
                    rm, gm, bm = [float(v) for v in px.mean(axis=0)]
                    blue_plate_info = {
                        "R": round(rm, 2),
                        "G": round(gm, 2),
                        "B": round(bm, 2),
                        "B_minus_R": round(bm - rm, 2),
                        "B_minus_G": round(bm - gm, 2),
                    }

                if cam == "rear_video51" and "000021" in p.name:
                    in_roi = inp[640:760, 120:840].astype(np.float32)
                    g_mask = (in_roi[..., 1] - 0.5 * (in_roi[..., 0] + in_roi[..., 2]) > 8.0) & (
                        0.299 * in_roi[..., 0] + 0.587 * in_roi[..., 1] + 0.114 * in_roi[..., 2] > 25.0
                    )
                    px = pr[640:760, 120:840].astype(np.float32)[g_mask]
                    rd = pr[420:580, 280:680].astype(np.float32)
                    rm, gm, bm = [float(v) for v in px.mean(axis=0)]
                    ev_green_plate_info = {
                        "R": round(rm, 2),
                        "G": round(gm, 2),
                        "B": round(bm, 2),
                        "G_minus_RB": round(gm - 0.5 * (rm + bm), 2),
                        "road_G_minus_RB": round(float((rd[..., 1] - 0.5 * (rd[..., 0] + rd[..., 2])).mean()), 2),
                    }
            if cam_rows:
                per_cam_abs_green[cam] = round(float(np.mean([r["abs_green"] for r in cam_rows])), 3)

    et_agg = aggregate_et_metrics(rows) if rows else {}
    et_agg["num_verified_frames"] = len(rows)
    et_agg["per_cam_abs_green"] = per_cam_abs_green
    et_agg["hf_texture_ncc_vs_hq_96f"] = round(float(np.mean(hp_ncc_vs_hq)), 4) if hp_ncc_vs_hq else 0.0
    et_agg["blue_plate_left000004"] = blue_plate_info
    et_agg["ev_green_plate_rear000021"] = ev_green_plate_info

    pos05_dir = Path(MNX_ROOT) / "datasets/avm_real_nv12_paired_20261203/paired_png"
    pos05_psnrs = []
    if pos05_dir.is_dir():
        for c in range(4):
            lp = pos05_dir / f"low/pos05_cam{c}.png"
            gp = pos05_dir / f"gt/pos05_cam{c}.png"
            if lp.is_file() and gp.is_file():
                low = np.asarray(Image.open(lp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
                gt = np.asarray(Image.open(gp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
                pr = infer_1to1(net, low, device)
                mse = float(np.mean((pr.astype(np.float32) - gt.astype(np.float32)) ** 2))
                pos05_psnrs.append(10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8)))
    et_agg["pos05_4cam_psnr_db"] = round(float(np.mean(pos05_psnrs)), 2) if pos05_psnrs else 0.0
    return et_agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--v262d_ckpt",
        type=str,
        default=os.path.join(MNX_ROOT, "experiments/v262_lijing/D/best.pt"),
    )
    ap.add_argument(
        "--hq_ckpt",
        type=str,
        default=os.path.join(MNX_ROOT, "experiments/mobileie_6ch_v1_opt_20261222/step5_v262color_avm_sa8255/best_slim.pth"),
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join(MNX_ROOT, "experiments/multinex_kdv2_v262d_20261229"),
    )
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--ev_plate_guard", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.set_device(args.gpu)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f"cuda:{args.gpu}")
    os.makedirs(args.out_dir, exist_ok=True)

    teach_v262d = OrinV262DTeacherGPU(args.v262d_ckpt).to(device).eval()
    ck_hq = torch.load(args.hq_ckpt, map_location="cpu", weights_only=True)
    teach_hq = MobileIE6ChV1V262ColorSlim(
        *ck_hq["cfg"], ev_plate_guard=ck_hq.get("ev_plate_guard", args.ev_plate_guard)
    ).to(device).eval()
    teach_hq.load_state_dict(ck_hq["params"], strict=True)
    for p in teach_hq.parameters():
        p.requires_grad_(False)

    ds = SharpFisheyeDistillDataset(max_syn_gt=1200, seed=args.seed, ev_plate_guard=args.ev_plate_guard)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    model = MultinexKDv2V262D(ev_plate_guard=args.ev_plate_guard).to(device)
    criterion = SharpMultinexLoss().to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs * len(dl),
        eta_min=2e-5,
    )

    print(
        f"[Train MultinexKDv2_V262D v2-Sharp] train_params={count_params(model):,} | "
        f"epochs={args.epochs} | steps/ep={len(dl)}",
        flush=True,
    )

    t_all = time.time()
    history = []
    for ep in range(1, args.epochs + 1):
        ds.epoch = ep
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        last_parts = {}
        for lq_raw in dl:
            lq_raw = lq_raw.to(device, non_blocking=True)
            lq_in = apply_green_charger_aug(lq_raw, ev_plate_guard=args.ev_plate_guard)
            target = build_sharp_v262d_target(lq_in, teach_v262d, teach_hq, ev_plate_guard=args.ev_plate_guard)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(lq_in)
            loss, last_parts = criterion(pred.float(), target.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())

        avg_loss = round(loss_sum / len(dl), 5)
        dt = round(time.time() - t0, 2)
        rec = {"epoch": ep, "loss": avg_loss, **last_parts, "sec": dt}
        history.append(rec)
        print(
            f"  [Ep {ep:02d}/{args.epochs:02d}] loss={avg_loss:.5f} | "
            f"l1={last_parts['l1']} uv={last_parts['uv']} edge={last_parts['edge']} "
            f"lap={last_parts['lap']} haar={last_parts['haar']} ({dt}s)",
            flush=True,
        )

    print("[Calibrating BN at full 960x768 & folding multi-branch convs (.slim())]...", flush=True)
    slim_net, slim_diff = calibrate_bn_full960_and_slim(model, ds, device)
    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in slim_net.modules())
    assert not has_bn and slim_diff < 1e-4

    torch.save(
        {"params": model.state_dict(), "cfg": model.cfg, "ev_plate_guard": args.ev_plate_guard},
        os.path.join(args.out_dir, "best_multibranch.pth"),
    )
    torch.save(
        {"params": slim_net.state_dict(), "cfg": slim_net.cfg, "slim_diff": slim_diff, "ev_plate_guard": args.ev_plate_guard},
        os.path.join(args.out_dir, "best_slim.pth"),
    )

    onnx_path = os.path.join(args.out_dir, "multinex_kdv2_v262d_960x768.onnx")
    export_static_onnx(slim_net, onnx_path, 768, 960)
    slim_net = slim_net.to(device).eval()

    print("[Running Closed-Book 96-Frame ET 174412 + pos05 Blind Verification]...", flush=True)
    blind_stats = run_blind_verification(slim_net, teach_hq, device)

    summary = {
        "model": "MultinexKDv2_V262D",
        "cfg": list(slim_net.cfg),
        "train_params": count_params(model),
        "slim_params": count_params(slim_net),
        "has_bn_after_slim": has_bn,
        "slim_max_abs_diff": slim_diff,
        "total_train_sec": round(time.time() - t_all, 1),
        "onnx_path": onnx_path,
        "onnx_size_kb": round(os.path.getsize(onnx_path) / 1024.0, 1),
        "blind_96f_and_pos05": blind_stats,
        "history": history,
    }
    with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=== [COMPLETED MultinexKDv2_V262D v2-Sharp] ===", flush=True)
    print(json.dumps(summary["blind_96f_and_pos05"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
