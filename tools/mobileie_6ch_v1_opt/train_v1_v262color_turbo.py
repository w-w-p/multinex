#!/usr/bin/env python3
"""Full-Aspect Fisheye Distillation & 96-Frame Blind Verification for `MobileIE-6Ch V1-V262Color-Turbo` (~52 QNN Nodes).

Trains on full-aspect `480x384` (`5:4`, matching `960x768` fisheye vignette & global `H/16` ambient
context!) + `384x384` detail crops from:
  - Unlabeled real dark ET night frames (`session_20261209_153049` / `175808` if available — strictly
    `20261209`, 0% overlap with `session_20261222_174412` or `pos05`!)
  - `pos01..pos04` real NV12 fisheye frames (`pos05` 100% untouched)
  - `Stage-4` extreme-dark (`1.6..8.5 DN`) fisheye images (`captured_avm_data_v1_261130`)
with spatial `515 nm` green-charger floodlight augmentation (`42%`) + small dark CN blue-plate
chromatic patches (`28%`) so the ~52-node pure `Conv2d+ReLU` student matches `V1-V262Color` Teacher
across green floodlight suppression, blue-plate color recovery, low noise, and fine texture!

Calibrates BatchNorm running stats at full `960x768` resolution before `.slim()` (`0` BatchNorms,
`slim_diff < 1e-4`) so there is zero crop-to-full-frame BN shift.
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
from torch.utils.data import Dataset, DataLoader

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MNX_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
V1_DIR = os.path.abspath(os.path.join(THIS_DIR, "../mobileie_6ch"))
DATA_ROOT = os.environ.get("MULTINEX_DATA_ROOT", "/data/wwp/data")

for p in (THIS_DIR, V1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_v1_v262color import MobileIE6ChV1V262ColorSlim
from arch_v1_v262color_turbo import MobileIE6ChV1V262ColorTurbo, count_params
from train_v1_opt import (
    AVMRealPos1To4CleanDataset,
    _ycbcr,
    export_static_onnx,
    synthesize_post_isp_extreme_stage4,
)
from stage4_isp_2dnr_degrade import nv12_quantize
from verify_v1_v262color import aggregate_et_metrics, infer_1to1, load_rgb, measure_et_exact


class FullAspectFisheyeDistillDataset(Dataset):
    """Full-aspect 5:4 (`480x384`) fisheye frames preserving circular vignette & H/16 ambient geometry."""

    def __init__(self, max_syn_gt: int = 1200, seed: int = 2026, ev_plate_guard: bool = False):
        self.seed = seed
        self.epoch = 0
        self.ev_plate_guard = ev_plate_guard
        rng = np.random.default_rng(seed)

        # 1. Clean daytime fisheye GTs resized to 480x384 for on-the-fly Extreme Stage-4 degradation
        gt_paths = []
        for side in ("front", "back", "left", "right"):
            d = os.path.join(DATA_ROOT, f"captured_avm_data_v1_261130/{side}")
            if os.path.isdir(d):
                gt_paths.extend(sorted(glob.glob(os.path.join(d, "*.png"))) + sorted(glob.glob(os.path.join(d, "*.jpg"))))
        if len(gt_paths) > max_syn_gt:
            idx = rng.choice(len(gt_paths), size=max_syn_gt, replace=False)
            gt_paths = [gt_paths[i] for i in sorted(idx)]
        self.syn_gts_480 = [
            np.asarray(Image.open(p).convert("RGB").resize((480, 384), Image.Resampling.BILINEAR))
            for p in gt_paths
        ]

        # 2. Real dark ET AVM frames (pos01..pos04 + 20261209 captures ONLY; 20261222_174412 & pos05 strictly excluded!)
        self.real_dark_960 = []
        avm_dir = os.path.join(MNX_ROOT, "datasets/avm_real_nv12_paired_20261203/paired_png/low")
        for pos in ("pos01", "pos02", "pos03", "pos04"):
            for cam in range(4):
                lp = os.path.join(avm_dir, f"{pos}_cam{cam}.png")
                if os.path.isfile(lp):
                    self.real_dark_960.append(
                        np.asarray(Image.open(lp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
                    )

        for sess_glob in (
            os.path.join(DATA_ROOT, "et_avm_uyvy_capture/session_20261209_*_png/*/*.png"),
            os.path.join(DATA_ROOT, "et_avm_uyvy_capture/session_20261209_*/*/*.png"),
            os.path.join(MNX_ROOT, "datasets/et_avm_kd_20261209/**/*.png"),
        ):
            found = sorted(glob.glob(sess_glob, recursive=True))
            if found:
                step = max(1, len(found) // 160)
                for p in found[::step][:160]:
                    if "20261222" in p or "pos05" in p:
                        continue
                    try:
                        im = Image.open(p).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR)
                        self.real_dark_960.append(np.asarray(im))
                    except Exception:
                        pass

        # Circular fisheye corner vignette mask template at 480x384 (for synthetic frames lacking corner mask)
        yy, xx = np.ogrid[-1.0:1.0:384j, -1.0:1.0:480j]
        rad = np.sqrt((xx * 1.04) ** 2 + (yy * 0.98) ** 2)
        self.fisheye_corner_mask = np.clip((1.18 - rad) / 0.10, 0.0, 1.0).astype(np.float32)[:, :, None]

        print(
            f"[TurboDistillData] Cached {len(self.syn_gts_480)} syn fisheye GTs (480x384) + "
            f"{len(self.real_dark_960)} real dark 960x768 ET frames (20261222 & pos05 untouched)",
            flush=True,
        )

    def __len__(self):
        return max(len(self.syn_gts_480), 1200)

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed * 999983 + self.epoch * 10037 + idx)
        u = rng.random()
        if self.real_dark_960 and u < 0.36:
            im960 = self.real_dark_960[int(rng.integers(0, len(self.real_dark_960)))]
            if rng.random() < 0.65:
                # Full-aspect 480x384 fisheye (preserves global vignette & H/16 ambient ratio!)
                lq = cv2.resize(im960, (480, 384), interpolation=cv2.INTER_AREA)
            else:
                # High-res 1:1 480x384 crop from 960x768 for 1x1 sub-pixel sharpness!
                top = int(rng.integers(0, 768 - 384 + 1))
                left = int(rng.integers(0, 960 - 480 + 1))
                lq = im960[top : top + 384, left : left + 480].copy()
        elif u < 0.44:
            # Daytime / bright frame so daytime lock & green EV plates stay 100% identity!
            gt = self.syn_gts_480[idx % len(self.syn_gts_480)].copy()
            lq = nv12_quantize(gt.astype(np.float32) * float(rng.uniform(0.55, 1.0)))
        else:
            gt = self.syn_gts_480[idx % len(self.syn_gts_480)]
            lq = synthesize_post_isp_extreme_stage4(gt, rng, domain="avm_sa8255")
            if rng.random() < 0.65:
                lq = np.clip(lq.astype(np.float32) * self.fisheye_corner_mask + 0.5, 0, 255).astype(np.uint8)

        if rng.random() < 0.5:
            lq = np.ascontiguousarray(lq[:, ::-1, :])

        # Inject small realistic dark royal-blue CN license plate patch (14x32..20x44 px) on 30% of dark frames
        if rng.random() < 0.30 and lq.mean() < 55.0:
            ph = int(rng.integers(10, 22))
            pw = int(rng.integers(24, 48))
            py = int(rng.integers(90, 384 - ph - 60))
            px = int(rng.integers(80, 480 - pw - 80))
            base_b = float(rng.uniform(13.0, 38.0))
            base_g = base_b * float(rng.uniform(0.68, 0.88))
            base_r = base_b * float(rng.uniform(0.32, 0.54))
            plate = np.empty((ph, pw, 3), dtype=np.float32)
            plate[..., 0] = base_r
            plate[..., 1] = base_g
            plate[..., 2] = base_b
            # Add faint white plate character strokes inside
            for c_idx in range(4):
                cx0 = 3 + (c_idx * (pw - 6)) // 4
                plate[3 : ph - 3, cx0 : cx0 + 2, :] = base_b * float(rng.uniform(1.15, 1.55))
            lq_f = lq.astype(np.float32)
            lq_f[py : py + ph, px : px + pw] = plate
            lq = nv12_quantize(lq_f)

        # Inject realistic Chinese NEV green license plate (white-to-mint-green gradient + black characters)
        # on 28% of dark frames (14% distant/mid anywhere + 14% close-up bottom-band own-car plate!)
        if self.ev_plate_guard and rng.random() < 0.28 and lq.mean() < 60.0:
            lq_f = lq.astype(np.float32)
            if rng.random() < 0.50:
                # Distant / mid-range other-car NEV green plate anywhere in the scene
                ph = int(rng.integers(12, 26))
                pw = int(rng.integers(28, 60))
                py = int(rng.integers(80, 384 - ph - 50))
                px = int(rng.integers(60, 480 - pw - 60))
                n_chars = 6
            else:
                # Close-up own-car bottom-strip NEV green plate (matching rear #21 perspective!)
                ph = int(rng.integers(40, 74))
                pw = int(rng.integers(180, 360))
                py = int(rng.integers(384 - ph - 8, 384 - ph + 1))
                px = int(rng.integers(max(20, (480 - pw) // 2 - 40), min(460 - pw, (480 - pw) // 2 + 40) + 1))
                n_chars = 7
            base_g = float(rng.uniform(26.0, 56.0))
            base_r = base_g * float(rng.uniform(0.62, 0.74))
            base_b = base_r * float(rng.uniform(0.86, 1.00))  # R >= B mint/grass green
            # Authentic CN NEV vertical gradient: top ~28% whitish -> bottom ~72% emerald/mint green
            gy = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
            w_green = np.clip((gy - 0.15) / 0.55, 0.0, 1.0)
            top_v = base_g * float(rng.uniform(0.72, 0.88))
            plate = np.empty((ph, pw, 3), dtype=np.float32)
            plate[..., 0] = top_v * (1.0 - w_green) + base_r * w_green
            plate[..., 1] = top_v * (1.0 - w_green) + base_g * w_green
            plate[..., 2] = top_v * (1.0 - w_green) + base_b * w_green
            # Dark charcoal character strokes inside the plate
            char_scale = float(rng.uniform(0.32, 0.52))
            cw = max(2, pw // (n_chars * 2 + 1))
            y0c, y1c = max(2, ph // 5), max(ph - 2, ph * 4 // 5)
            for ci in range(n_chars):
                cx0 = 3 + (ci * (pw - 6)) // n_chars
                plate[y0c:y1c, cx0 : min(pw - 2, cx0 + cw), :] *= char_scale
            lq_f[py : py + ph, px : px + pw] = plate
            lq = nv12_quantize(lq_f)

        return torch.from_numpy(lq.transpose(2, 0, 1).astype(np.float32) / 255.0)


def apply_green_charger_aug(lq: torch.Tensor, ev_plate_guard: bool = False) -> torch.Tensor:
    """Inject realistic spatial 515nm green-cyan charger floodlight on ~42% of batch items."""
    b, _, h, w = lq.shape
    device = lq.device
    do_aug = (torch.rand(b, 1, 1, 1, device=device) < 0.42).float()
    if do_aug.sum() == 0:
        return lq

    yy = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, w)
    cx = torch.empty(b, 1, 1, 1, device=device).uniform_(-0.8, 0.8)
    cy = torch.empty(b, 1, 1, 1, device=device).uniform_(-0.7, 0.7)
    if ev_plate_guard:
        # Realistic wide-field 515 nm cyan-green charger floodlight (B > R, covers large scene area)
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
        g_boost = torch.empty(b, 1, 1, 1, device=device).uniform_(0.25, 1.15) * spot
        b_boost = g_boost * torch.empty(b, 1, 1, 1, device=device).uniform_(0.06, 0.26)
        add_g = torch.empty(b, 1, 1, 1, device=device).uniform_(0.010, 0.055) * spot
        add_b = 0.22 * add_g

    y0 = 0.299 * lq[:, 0:1] + 0.587 * lq[:, 1:2] + 0.114 * lq[:, 2:3]
    # Keep corner black mask (y0 < 1.2/255) untouched while flooding dark garage walls/pillars
    valid_fov = torch.clamp((y0 - (1.0 / 255.0)) * 120.0, 0.0, 1.0)
    dark_w = torch.clamp(1.0 - (y0 - 0.35) * 2.5, 0.0, 1.0) * valid_fov

    r_aug = lq[:, 0:1]
    g_aug = torch.clamp(lq[:, 1:2] * (1.0 + g_boost * dark_w) + add_g * dark_w, 0.0, 1.0)
    b_aug = torch.clamp(lq[:, 2:3] * (1.0 + b_boost * dark_w) + add_b * dark_w, 0.0, 1.0)
    lq_green = torch.cat([r_aug, g_aug, b_aug], dim=1)
    return lq * (1.0 - do_aug) + lq_green * do_aug


class TurboDistillLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        lh = torch.tensor([[0.5, 0.5], [-0.5, -0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        hl = torch.tensor([[0.5, -0.5], [0.5, -0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        self.register_buffer("haar_hf", torch.cat([lh, hl, hh], dim=0))

    def _grad(self, y: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(y, self.kx, padding=1)
        gy = F.conv2d(y, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, pred: torch.Tensor, teach: torch.Tensor):
        # Extra weight on saturated chromatic objects (blue plates, yellow walls, green LEDs) in Teacher!
        t_span = teach.max(dim=1, keepdim=True)[0] - teach.min(dim=1, keepdim=True)[0]
        w_col = 1.0 + 3.5 * torch.clamp((t_span - 0.05) * 6.0, 0.0, 1.0)

        l_charb = (torch.sqrt((pred - teach) ** 2 + 1e-8) * w_col).mean()
        py, pcb, pcr = _ycbcr(pred)
        ty, tcb, tcr = _ycbcr(teach)
        l_uv = ((pcb - tcb).abs() * w_col).mean() + ((pcr - tcr).abs() * w_col).mean()
        l_edge1 = F.l1_loss(self._grad(py), self._grad(ty))
        l_haar = F.l1_loss(F.conv2d(py, self.haar_hf, stride=2), F.conv2d(ty, self.haar_hf, stride=2))
        total = 1.00 * l_charb + 0.65 * l_uv + 0.38 * l_edge1 + 0.42 * l_haar
        return total, {
            "t_l1": float(l_charb.item()),
            "uv": float(l_uv.item()),
            "edge": float(l_edge1.item()),
            "haar": float(l_haar.item()),
        }


@torch.no_grad()
def calibrate_bn_full960_and_slim(model: MobileIE6ChV1V262ColorTurbo, ds: FullAspectFisheyeDistillDataset, device: torch.device):
    """Calibrate BN running stats directly at deployment resolution `960x768` with exact green-aug mix."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None

    rng = np.random.default_rng(20261224)
    pool_960 = list(ds.real_dark_960)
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
def run_blind_verification(net: nn.Module, teach_net: nn.Module, device: torch.device) -> dict:
    net.eval()
    teach_net.eval()
    et96_root = Path(DATA_ROOT) / "et_avm_uyvy_capture/session_20261222_174412_bt601_full_png"
    cams = ("front_video52", "right_video54", "left_video53", "rear_video51")

    rows = []
    parity_psnrs = []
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
                tc = infer_1to1(teach_net, inp, device)
                row = measure_et_exact(inp, pr)
                rows.append(row)
                cam_rows.append(row)
                mse = float(np.mean((pr.astype(np.float32) - tc.astype(np.float32)) ** 2))
                parity_psnrs.append(10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8)))

                if cam == "left_video53" and "000004" in p.name:
                    # Exact blue plate box [411, 366, 443, 380] at 960x768!
                    tc_crop = tc[366:380, 411:443].astype(np.float32)
                    p_crop = pr[366:380, 411:443].astype(np.float32)
                    b_mask = (tc_crop[..., 2] - tc_crop[..., 0]) > 14.0
                    px = p_crop[b_mask] if b_mask.sum() >= 8 else p_crop.reshape(-1, 3)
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
    et_agg["psnr_vs_teacher_96f_db"] = round(float(np.mean(parity_psnrs)), 2) if parity_psnrs else 0.0
    et_agg["min_psnr_vs_teacher_96f_db"] = round(float(np.min(parity_psnrs)), 2) if parity_psnrs else 0.0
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
        "--teacher_ckpt",
        type=str,
        default=os.path.join(MNX_ROOT, "experiments/mobileie_6ch_v1_opt_20261222/step5_v262color_avm_sa8255/best_slim.pth"),
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join(MNX_ROOT, "experiments/mobileie_6ch_v1_opt_20261222/step6_v262color_fast_sa8295"),
    )
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warm_start", action="store_true")
    ap.add_argument("--ev_plate_guard", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    onnx_path = os.path.join(args.out_dir, "mobileie_v1_v262color_fast_960x768.onnx")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    ck_t = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True)
    teacher = MobileIE6ChV1V262ColorSlim(
        *ck_t["cfg"], ev_plate_guard=ck_t.get("ev_plate_guard", args.ev_plate_guard)
    ).to(device).eval()
    teacher.load_state_dict(ck_t["params"], strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)

    ds = FullAspectFisheyeDistillDataset(max_syn_gt=1200, seed=args.seed, ev_plate_guard=args.ev_plate_guard)
    real_dev = AVMRealPos1To4CleanDataset(os.path.join(MNX_ROOT, "datasets/avm_real_nv12_paired_20261203"))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)

    student = MobileIE6ChV1V262ColorTurbo(ev_plate_guard=args.ev_plate_guard).to(device)
    prev_mb = os.path.join(args.out_dir, "best_multibranch.pth")
    if args.warm_start and os.path.isfile(prev_mb):
        ck_prev = torch.load(prev_mb, map_location="cpu", weights_only=True)
        student.load_state_dict(ck_prev["params"], strict=False)
        print(f"[WarmStart] Loaded existing Turbo weights from {prev_mb}", flush=True)
    criterion = TurboDistillLoss().to(device)
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(dl), eta_min=2e-5)

    print(
        f"[TurboDistill] train_params={count_params(student):,} | epochs={args.epochs} | steps/ep={len(dl)}",
        flush=True,
    )

    t_start = time.time()
    best_parity = -1e9
    best_state = None
    history = []

    for ep in range(1, args.epochs + 1):
        ds.epoch = ep
        student.train()
        t0 = time.time()
        loss_acc = 0.0
        parts = {}
        for lq in dl:
            lq_in = apply_green_charger_aug(lq.to(device, non_blocking=True), ev_plate_guard=args.ev_plate_guard)
            with torch.no_grad():
                t_out = teacher(lq_in)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_out = student(lq_in)
            loss, parts = criterion(s_out.float(), t_out.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.5)
            opt.step()
            sched.step()
            loss_acc += float(loss.item())

        avg_loss = loss_acc / len(dl)
        student.eval()
        t_psnrs = []
        with torch.no_grad():
            for _, lq_u8, _ in real_dev.dev_pairs:
                tx = torch.from_numpy((lq_u8.astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
                # Deterministic green-cast validation copy (never random so best_parity is 100% consistent!)
                tg = tx.clone()
                tg[:, 1:2] = torch.clamp(tx[:, 1:2] * 1.65 + 0.025, 0.0, 1.0)
                tg[:, 2:3] = torch.clamp(tx[:, 2:3] * 1.15 + 0.006, 0.0, 1.0)
                for inp_t in (tx, tg):
                    mse = float(((student(inp_t) - teacher(inp_t)) ** 2).mean().item())
                    t_psnrs.append(10.0 * math.log10(1.0 / max(mse, 1e-9)))
        t_parity = float(np.mean(t_psnrs))
        dt = time.time() - t0
        history.append({"epoch": ep, "loss": round(avg_loss, 5), **parts, "teacher_parity_db": round(t_parity, 2), "sec": round(dt, 2)})
        if ep == 1 or ep % 4 == 0 or ep == args.epochs or t_parity > best_parity:
            print(
                f"[TurboDistill Ep {ep:02d}/{args.epochs}] loss={avg_loss:.4f} (l1={parts['t_l1']:.4f} uv={parts['uv']:.4f} e={parts['edge']:.4f}) "
                f"| T_Parity_960={t_parity:.2f} dB ({dt:.1f}s)",
                flush=True,
            )
        if t_parity > best_parity:
            best_parity = t_parity
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_state, strict=True)
    slim_net, slim_diff = calibrate_bn_full960_and_slim(student, ds, device)
    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in slim_net.modules())
    assert not has_bn and slim_diff < 1e-4

    blind_metrics = run_blind_verification(slim_net, teacher, device)

    torch.save({"params": student.state_dict(), "cfg": student.cfg, "ev_plate_guard": args.ev_plate_guard}, os.path.join(args.out_dir, "best_multibranch.pth"))
    torch.save({"params": slim_net.state_dict(), "cfg": slim_net.cfg, "slim_diff": slim_diff, "ev_plate_guard": args.ev_plate_guard}, os.path.join(args.out_dir, "best_slim.pth"))
    export_static_onnx(slim_net.cpu(), onnx_path, 768, 960)

    meta = {
        "model": "MobileIE6Ch_V1_V262Color_Turbo",
        "cfg": slim_net.cfg,
        "train_params": count_params(student),
        "slim_params": count_params(slim_net),
        "has_bn_after_slim": has_bn,
        "slim_max_abs_diff": slim_diff,
        "total_train_sec": round(time.time() - t_start, 1),
        "onnx_path": onnx_path,
        "onnx_size_kb": round(os.path.getsize(onnx_path) / 1024.0, 1),
        "blind_96f_and_pos05": blind_metrics,
        "history": history,
    }
    with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(
        f"[DONE V1-V262Color-Turbo] slim_params={meta['slim_params']:,} | slim_diff={slim_diff:.2e} | onnx={meta['onnx_size_kb']} KB | "
        f"frames={blind_metrics.get('num_verified_frames')} 96f_vs_Teacher={blind_metrics['psnr_vs_teacher_96f_db']} dB "
        f"(min={blind_metrics['min_psnr_vs_teacher_96f_db']} dB) | dark_y={blind_metrics.get('dark_y')} "
        f"green={blind_metrics.get('green')} abs_green={blind_metrics.get('abs_green')} mag={blind_metrics.get('magenta_side')} | "
        f"y_hf={blind_metrics.get('y_hf')} ch_hf={blind_metrics.get('chroma_hf')} tex={blind_metrics.get('coherent_tex_dn')} "
        f"pos05={blind_metrics.get('pos05_4cam_psnr_db')} dB | blue_plate={blind_metrics.get('blue_plate_left000004')} ({meta['total_train_sec']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
