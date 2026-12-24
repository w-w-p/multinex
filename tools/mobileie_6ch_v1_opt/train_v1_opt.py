#!/usr/bin/env python3
"""Train Progressive V1-Based MobileIE-6Ch Ablation Models (Steps 1 -> 2 -> 3 -> 4).

Zero-Leakage Discipline:
  - Never touches `pos05` (4 views), `lijing_0lc009b2_pairs_20261214/val` (12 views),
    `lijing_0lc009b2_validation_20261218 / 20261219`, `LOL-v2 Test`, or the 7 ET benchmark frames.
  - Performs stationary cumulative-moving-average BN calibration (`momentum=None`), collapses via `.slim()`
    into a 0-BN pure single-branch `Conv2d` model, verifies `max |mb(x) - slim(x)| < 1e-4`, and exports
    Opset-13 static ONNX (`dynamo=False`).
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as tvm

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MNX_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
V1_DIR = os.path.abspath(os.path.join(THIS_DIR, "../mobileie_6ch"))
DATA_ROOT = os.environ.get("MULTINEX_DATA_ROOT", "/data/wwp/data")
VGG19_WEIGHTS = "/data1/ld/software/vgg19-dcbb9e9d.pth"
LOLV2_TRAIN_DIR = "/data1/ld/data/low_high/LOL-v2/Real_captured/Train"

for p in (THIS_DIR, V1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_mobileie_6ch_v1_opt import MobileIE6ChV1Opt, count_params
from stage4_isp_2dnr_degrade import (
    _load_domain_cal,
    apply_onchip_2dnr_smear,
    linear_to_srgb,
    nv12_quantize,
    srgb_to_linear,
    synthesize_post_isp_lowlight,
    yuv422_quantize,
)


# ---------------------------------------------------------------------------
# 1. Clean Hot-Pixel-Free Lijing 64-Frame Dark-Consistent Target Builder
# ---------------------------------------------------------------------------
def build_lijing_dark_consistent_target(dark64_u8: np.ndarray, lit_gt_u8: np.ndarray) -> np.ndarray:
    """Construct noise-free, shadow-consistent Lijing dark-room target from 64f dark average + coarse lit AWB/tone."""
    # Remove isolated 1-pixel static sensor hot pixels in dark zones (< 48 DN) without touching >=2px wires/edges
    med3 = cv2.medianBlur(dark64_u8, 3)
    diff = np.abs(dark64_u8.astype(np.int16) - med3.astype(np.int16)).max(axis=-1)
    hot_mask = (diff > 6) & (med3.max(axis=-1) < 52)
    clean64 = dark64_u8.copy()
    clean64[hot_mask] = med3[hot_mask]

    d = clean64.astype(np.float32) / 255.0
    g = lit_gt_u8.astype(np.float32) / 255.0

    yd = 0.299 * d[..., 0] + 0.587 * d[..., 1] + 0.114 * d[..., 2]
    cbd = -0.168736 * d[..., 0] - 0.331264 * d[..., 1] + 0.5 * d[..., 2]
    crd = 0.5 * d[..., 0] - 0.418688 * d[..., 1] - 0.081312 * d[..., 2]

    yg = 0.299 * g[..., 0] + 0.587 * g[..., 1] + 0.114 * g[..., 2]
    cbg = -0.168736 * g[..., 0] - 0.331264 * g[..., 1] + 0.5 * g[..., 2]
    crg = 0.5 * g[..., 0] - 0.418688 * g[..., 1] - 0.081312 * g[..., 2]

    # Gentle edge-preserving floor cleanup on residual <5 DN quantization steps
    yd_dn = cv2.bilateralFilter(yd, d=5, sigmaColor=0.016, sigmaSpace=3.0)
    w_clean = np.clip(1.0 - yd / 0.055, 0.0, 1.0)
    yd_base = yd * (1.0 - 0.70 * w_clean) + yd_dn * (0.70 * w_clean)

    # Very coarse (sigma=48 px) regional envelope so NO sharp ceiling-light shadows leak from lit_gt!
    yd_env = cv2.GaussianBlur(yd_base, (0, 0), 48.0)
    yg_env = np.clip(cv2.GaussianBlur(yg, (0, 0), 48.0) * 1.24, 0.42, 0.84)

    gain_env = np.clip((yg_env - 0.09) / (yd_env + 0.020), 2.8, 19.5)
    y_lifted = (yd_base * gain_env) / (1.0 + 0.60 * np.maximum(yd_base * gain_env - 0.54, 0.0))
    toe = 0.095 * np.power(np.clip(1.0 - y_lifted * 1.8, 0.0, 1.0), 2.0)
    y_target = np.clip(y_lifted + toe, 0.0, 1.0)

    emissive_w = np.clip((yd - 0.10) / 0.18, 0.0, 1.0)
    cbg_smooth = cv2.GaussianBlur(cbg, (0, 0), 4.0) * 0.75
    crg_smooth = cv2.GaussianBlur(crg, (0, 0), 4.0) * 0.75
    cbd_smooth = cv2.GaussianBlur(cbd, (0, 0), 2.0)
    crd_smooth = cv2.GaussianBlur(crd, (0, 0), 2.0)

    cb_t = emissive_w * cbd_smooth + (1.0 - emissive_w) * cbg_smooth * np.clip(y_target * 2.2, 0.18, 1.0)
    cr_t = emissive_w * crd_smooth + (1.0 - emissive_w) * crg_smooth * np.clip(y_target * 2.2, 0.18, 1.0)

    r = y_target + 1.402 * cr_t
    g_out = y_target - 0.344136 * cb_t - 0.714136 * cr_t
    b = y_target + 1.772 * cb_t
    return np.clip(np.stack([r, g_out, b], axis=-1) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Extreme-Dark Extension of Stage-4 Post-ISP Degradation (Activated in Step 4)
# ---------------------------------------------------------------------------
def synthesize_post_isp_extreme_stage4(gt_u8: np.ndarray, rng: np.random.Generator, domain: str) -> np.ndarray:
    """Extends Stage-4 degradation down into Y = 1.6..8.5 DN extreme-dark quantization & hot-pixel regime."""
    if rng.random() > 0.34:
        return synthesize_post_isp_lowlight(gt_u8, rng, domain=domain, stage4_2dnr=True)

    # Dedicated Extreme-Dark Bin (Y = 1.6 .. 8.5 DN) matching ET extreme-dark garages & Lijing lights-off lab!
    h, w = gt_u8.shape[:2]
    cal = _load_domain_cal(domain)
    rgb = gt_u8.astype(np.float32) / 255.0
    lin = srgb_to_linear(rgb)

    yy, xx = np.ogrid[-1.0:1.0:complex(h), -1.0:1.0:complex(w)]
    r2 = np.clip(xx * xx + yy * yy, 0.0, 2.0).astype(np.float32)
    cx, cy = rng.uniform(-0.6, 0.6, size=2)
    sx, sy = rng.uniform(0.32, 0.75, size=2)
    floor = float(rng.uniform(0.22, 0.55))
    peak = float(rng.uniform(1.30, 2.40))
    vig = float(rng.uniform(0.12, 0.32)) if domain == "lijing" else float(rng.uniform(0.20, 0.52))
    spot = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)).astype(np.float32)
    illum_mask = np.maximum((floor + (peak - floor) * spot) * np.exp(-vig * r2), 0.25)

    y_target = float(rng.uniform(1.6, 8.5))
    base_lin = lin * illum_mask[:, :, None]
    base_y_lin = float((0.299 * base_lin[..., 0] + 0.587 * base_lin[..., 1] + 0.114 * base_lin[..., 2]).mean())
    target_y_lin = float(srgb_to_linear(np.array(y_target / 255.0, dtype=np.float32)))
    lin_gain = float(np.clip(target_y_lin / max(base_y_lin, 1e-5), 5e-5, 1.0))

    gt_y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    emissive = np.clip((gt_y - 0.87) / 0.12, 0.0, 1.0)[..., None] if rng.random() < 0.55 else 0.0
    signal = np.clip(base_lin * lin_gain * (1.0 - emissive) + lin * emissive * float(rng.uniform(0.75, 1.0)), 0.0, 1.0)
    srgb = linear_to_srgb(signal) * 255.0

    y_px = 0.299 * srgb[..., 0] + 0.587 * srgb[..., 1] + 0.114 * srgb[..., 2]
    rg_c = np.interp(y_px, cal["y_knots"], cal["awb_RG"]).astype(np.float32)
    bg_c = np.interp(y_px, cal["y_knots"], cal["awb_BG"]).astype(np.float32)
    if domain == "lijing":
        r_s = srgb[..., 0] * np.clip(rg_c, 0.90, 1.85)
        g_s = srgb[..., 1]
        b_s = srgb[..., 2] * np.clip(bg_c, 0.90, 1.90)
        y_after = 0.299 * r_s + 0.587 * g_s + 0.114 * b_s
        y_sc = np.clip(y_px / np.maximum(y_after, 1e-3), 0.65, 1.25)
        srgb = np.clip(np.stack([r_s * y_sc, g_s * y_sc, b_s * y_sc], axis=-1), 0.0, 255.0)
    else:
        srgb[..., 0] = np.clip(srgb[..., 0] * np.clip(rg_c, 0.35, 1.05), 0.0, 255.0)
        srgb[..., 2] = np.clip(srgb[..., 2] * np.clip(bg_c, 0.30, 1.05), 0.0, 255.0)

    y_clean = 0.299 * srgb[..., 0] + 0.587 * srgb[..., 1] + 0.114 * srgb[..., 2]
    sig_y = np.interp(y_clean, cal["y_knots"], cal["sig_Y"]).astype(np.float32)
    sig_cb = np.interp(y_clean, cal["y_knots"], cal["sig_Cb"]).astype(np.float32)
    sig_cr = np.interp(y_clean, cal["y_knots"], cal["sig_Cr"]).astype(np.float32)

    noisy_srgb = apply_onchip_2dnr_smear(srgb, sig_y, sig_cb, sig_cr, cal, y_target, rng, use_real_bank=True)

    # Inject realistic sparse static hot/dead pixels (like ET 000010 & Lijing extreme dark) so model learns to suppress them!
    if rng.random() < 0.55:
        p_hot = float(rng.uniform(0.0004, 0.0022))
        hot_m = rng.random((h, w)) < p_hot
        amp = rng.uniform(7.0, 24.0, size=(h, w)).astype(np.float32)
        noisy_srgb[hot_m] = np.clip(noisy_srgb[hot_m] + amp[hot_m, None], 0.0, 255.0)

    return yuv422_quantize(noisy_srgb) if domain == "lijing" else nv12_quantize(noisy_srgb)


# ---------------------------------------------------------------------------
# 3. Datasets (Zero Leakage)
# ---------------------------------------------------------------------------
class Stage4FisheyeDataset(Dataset):
    def __init__(self, img_dirs, crop_size=256, max_images=1600, seed=2026, domain="avm_sa8255", extreme_mode=False):
        from concurrent.futures import ThreadPoolExecutor

        files = []
        for d in img_dirs:
            files.extend(sorted(glob.glob(os.path.join(d, "*.jpg"))))
            files.extend(sorted(glob.glob(os.path.join(d, "*.png"))))
        if max_images > 0 and len(files) > max_images:
            rng = random.Random(seed)
            files = rng.sample(files, max_images)
        self.crop_size = crop_size
        self.seed = seed
        self.domain = domain
        self.extreme_mode = extreme_mode
        self.epoch = 0

        def _load_960(fp: str) -> np.ndarray:
            im = Image.open(fp).convert("RGB")
            w, h = im.size
            if w > 960 or h > 768:
                scale = max(1, int(round(min(w / 960.0, h / 768.0))))
                if scale > 1:
                    im = im.resize((w // scale, h // scale), Image.Resampling.BOX)
            return np.asarray(im, dtype=np.uint8)

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=16) as ex:
            self.imgs = list(ex.map(_load_960, files))
        print(
            f"[SynFisheye] Cached {len(self.imgs)} GTs in RAM ({time.time() - t0:.1f}s) | domain={domain} | extreme_mode={extreme_mode}",
            flush=True,
        )

    def __len__(self):
        return len(self.imgs)

    def sample_crop(self, idx: int, rng: np.random.Generator):
        gt_src = self.imgs[idx % len(self.imgs)]
        h, w = gt_src.shape[:2]
        cs = self.crop_size
        if h > cs and w > cs:
            top = int(rng.integers(0, h - cs + 1))
            left = int(rng.integers(0, w - cs + 1))
            gt = gt_src[top : top + cs, left : left + cs]
        else:
            gt = cv2.resize(gt_src, (cs, cs), interpolation=cv2.INTER_AREA)

        if rng.random() < 0.5:
            gt = np.ascontiguousarray(gt[:, ::-1, :])

        if self.extreme_mode:
            lq = synthesize_post_isp_extreme_stage4(gt, rng, domain=self.domain)
        else:
            lq = synthesize_post_isp_lowlight(gt, rng, domain=self.domain, stage4_2dnr=True)

        return (
            torch.from_numpy(lq.transpose(2, 0, 1).astype(np.float32) / 255.0),
            torch.from_numpy(gt.transpose(2, 0, 1).astype(np.float32) / 255.0),
            torch.ones((1, cs, cs), dtype=torch.float32),
        )


class LijingConsistent64fDataset(Dataset):
    """32 leak-free Lijing train views paired with precomputed 64f dark-consistent shadow-free clean targets."""

    def __init__(self, train_dir: str, crop_size: int = 256, mfnr_prob: float = 0.20):
        self.crop_size = crop_size
        self.mfnr_prob = mfnr_prob
        gt_paths = sorted(glob.glob(os.path.join(train_dir, "gt", "*.png")))
        self.entries = []
        self.dev_entries = []
        for gp in gt_paths:
            pid = os.path.splitext(os.path.basename(gp))[0]
            if pid.startswith("pos09_"):
                continue
            p64 = os.path.join(train_dir, "dark_mfnr", f"{pid}_64f.png")
            mp = os.path.join(train_dir, "mask", f"{pid}.png")
            f1s = sorted(glob.glob(os.path.join(train_dir, "dark_1f", f"{pid}_f*.png")))
            mfs = [
                p
                for p in (
                    os.path.join(train_dir, "dark_mfnr", f"{pid}_4f.png"),
                    os.path.join(train_dir, "dark_mfnr", f"{pid}_8f.png"),
                )
                if os.path.isfile(p)
            ]
            if not f1s or not os.path.isfile(p64):
                continue
            gt_u8 = np.asarray(Image.open(gp).convert("RGB"))
            d64_u8 = np.asarray(Image.open(p64).convert("RGB"))
            tgt64_u8 = build_lijing_dark_consistent_target(d64_u8, gt_u8)
            mask_f32 = (
                np.asarray(Image.open(mp).convert("L"), dtype=np.float32) / 255.0
                if os.path.isfile(mp)
                else np.ones(gt_u8.shape[:2], dtype=np.float32)
            )
            item = {
                "id": pid,
                "target64": tgt64_u8,
                "lit_gt": gt_u8,
                "mask": mask_f32,
                "dark_1f": f1s,
                "dark_mfnr": mfs,
            }
            if pid.startswith("pos08_"):
                self.dev_entries.append(item)
            else:
                self.entries.append(item)
        print(
            f"[Lijing64f] Precomputed {len(self.entries)} train + {len(self.dev_entries)} pos08 dev shadow-free 64f targets",
            flush=True,
        )

    def __len__(self):
        return len(self.entries)

    def sample_crop(self, idx: int, rng: np.random.Generator):
        e = self.entries[idx % len(self.entries)]
        tgt = e["target64"]
        mask = e["mask"]
        if e["dark_mfnr"] and rng.random() < self.mfnr_prob:
            lq_p = e["dark_mfnr"][int(rng.integers(0, len(e["dark_mfnr"])))]
        else:
            lq_p = e["dark_1f"][int(rng.integers(0, len(e["dark_1f"])))]
        lq = np.asarray(Image.open(lq_p).convert("RGB"))

        h, w = tgt.shape[:2]
        cs = min(self.crop_size, h, w)
        best_crop, best_sc = (0, 0), -1.0
        for _ in range(6):
            top = int(rng.integers(0, h - cs + 1))
            left = int(rng.integers(0, w - cs + 1))
            sc = float(mask[top : top + cs, left : left + cs].mean())
            if sc > best_sc:
                best_sc, best_crop = sc, (top, left)
            if sc > 0.85:
                break
        top, left = best_crop
        tgt_c = tgt[top : top + cs, left : left + cs]
        lq_c = lq[top : top + cs, left : left + cs]
        m_c = mask[top : top + cs, left : left + cs]
        if rng.random() < 0.5:
            tgt_c = np.ascontiguousarray(tgt_c[:, ::-1, :])
            lq_c = np.ascontiguousarray(lq_c[:, ::-1, :])
            m_c = np.ascontiguousarray(m_c[:, ::-1])
        return (
            torch.from_numpy(lq_c.transpose(2, 0, 1).astype(np.float32) / 255.0),
            torch.from_numpy(tgt_c.transpose(2, 0, 1).astype(np.float32) / 255.0),
            torch.from_numpy(m_c[None, :, :].astype(np.float32)),
        )


class AVMRealPos1To4CleanDataset(Dataset):
    """pos01..pos04 real NV12 pairs with shadow-mismatch pixel mask (pos05 100% untouched)."""

    def __init__(self, avm_dir: str, crop_size: int = 256):
        self.crop_size = crop_size
        self.pairs = []
        self.dev_pairs = []
        for pos in ("pos01", "pos02", "pos03", "pos04"):
            for cam in range(4):
                lp = os.path.join(avm_dir, "paired_png/low", f"{pos}_cam{cam}.png")
                gp = os.path.join(avm_dir, "paired_png/gt", f"{pos}_cam{cam}.png")
                if os.path.isfile(lp) and os.path.isfile(gp):
                    low = np.asarray(Image.open(lp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
                    gt = np.asarray(Image.open(gp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
                    # Downweight harsh artificial overhead-lamp cart shadows in GT where GT has sharp dark drop
                    yg = 0.299 * gt[..., 0] + 0.587 * gt[..., 1] + 0.114 * gt[..., 2]
                    yg_blur = cv2.GaussianBlur(yg.astype(np.float32), (0, 0), 25.0)
                    shadow_anomaly = (yg < 0.62 * yg_blur) & (yg_blur > 85.0)
                    m = np.where(shadow_anomaly, 0.25, 1.0).astype(np.float32)
                    if pos == "pos04" and cam in (2, 3):
                        self.dev_pairs.append((f"{pos}_cam{cam}", low, gt))
                    else:
                        self.pairs.append((f"{pos}_cam{cam}", low, gt, m))
        print(f"[AVMReal] Loaded {len(self.pairs)} train + {len(self.dev_pairs)} dev views (pos05 untouched)", flush=True)

    def __len__(self):
        return len(self.pairs)

    def sample_crop(self, idx: int, rng: np.random.Generator):
        _, lq, gt, m = self.pairs[idx % len(self.pairs)]
        h, w = gt.shape[:2]
        cs = self.crop_size
        top = int(rng.integers(0, h - cs + 1))
        left = int(rng.integers(0, w - cs + 1))
        lq_c = lq[top : top + cs, left : left + cs]
        gt_c = gt[top : top + cs, left : left + cs]
        m_c = m[top : top + cs, left : left + cs]
        if rng.random() < 0.5:
            lq_c = np.ascontiguousarray(lq_c[:, ::-1, :])
            gt_c = np.ascontiguousarray(gt_c[:, ::-1, :])
            m_c = np.ascontiguousarray(m_c[:, ::-1])
        return (
            torch.from_numpy(lq_c.transpose(2, 0, 1).astype(np.float32) / 255.0),
            torch.from_numpy(gt_c.transpose(2, 0, 1).astype(np.float32) / 255.0),
            torch.from_numpy(m_c[None, :, :]),
        )


class LOLv2RealTrainAnchorDataset(Dataset):
    """Strictly `LOL-v2/Real_captured/Train` ONLY (Test 100% untouched) as real low-light surface texture anchor."""

    def __init__(self, train_root: str, crop_size: int = 256, domain: str = "avm_sa8255"):
        self.crop_size = crop_size
        self.domain = domain
        lows = sorted(glob.glob(os.path.join(train_root, "Low/*.png"))) or sorted(
            glob.glob(os.path.join(train_root, "low/*.png"))
        )
        self.pairs = []
        for lp in lows:
            bn = os.path.basename(lp)
            hdir = os.path.join(os.path.dirname(os.path.dirname(lp)), "Normal" if os.path.isdir(os.path.join(os.path.dirname(os.path.dirname(lp)), "Normal")) else "high")
            hp = os.path.join(hdir, ("normal" + bn[3:]) if bn.startswith("low") else bn)
            if not os.path.isfile(hp):
                hp = os.path.join(hdir, bn)
            if os.path.isfile(hp):
                self.pairs.append((lp, hp))
        print(f"[LOLv2TrainAnchor] {len(self.pairs)} real textured pairs (Train split only)", flush=True)

    def __len__(self):
        return len(self.pairs)

    def sample_crop(self, idx: int, rng: np.random.Generator):
        lp, hp = self.pairs[idx % len(self.pairs)]
        lq = np.asarray(Image.open(lp).convert("RGB"))
        gt = np.asarray(Image.open(hp).convert("RGB"))
        h, w = gt.shape[:2]
        cs = self.crop_size
        top = int(rng.integers(0, h - cs + 1))
        left = int(rng.integers(0, w - cs + 1))
        lq_c = lq[top : top + cs, left : left + cs].astype(np.float32)
        gt_c = gt[top : top + cs, left : left + cs]
        if rng.random() < 0.5:
            lq_c = np.ascontiguousarray(lq_c[:, ::-1, :])
            gt_c = np.ascontiguousarray(gt_c[:, ::-1, :])
        # Apply exact domain YUV 4:2:0 / 4:2:2 chroma subsampling
        lq_u8 = yuv422_quantize(lq_c) if self.domain == "lijing" else nv12_quantize(lq_c)
        return (
            torch.from_numpy(lq_u8.transpose(2, 0, 1).astype(np.float32) / 255.0),
            torch.from_numpy(gt_c.transpose(2, 0, 1).astype(np.float32) / 255.0),
            torch.ones((1, cs, cs), dtype=torch.float32),
        )


class MultiSourceDataset(Dataset):
    def __init__(self, syn_ds, real_ds, lol_ds, real_prob: float, lol_prob: float, seed: int = 2026):
        self.syn_ds = syn_ds
        self.real_ds = real_ds
        self.lol_ds = lol_ds if (lol_ds is not None and len(lol_ds) > 0) else None
        self.real_prob = real_prob
        self.lol_prob = lol_prob if self.lol_ds is not None else 0.0
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.syn_ds)

    def __getitem__(self, idx):
        self.syn_ds.epoch = self.epoch
        rng = np.random.default_rng(self.seed * 999983 + self.epoch * 10037 + idx)
        u = rng.random()
        if u < self.real_prob:
            return self.real_ds.sample_crop(int(rng.integers(0, len(self.real_ds))), rng)
        if u < self.real_prob + self.lol_prob:
            return self.lol_ds.sample_crop(int(rng.integers(0, len(self.lol_ds))), rng)
        return self.syn_ds.sample_crop(idx, rng)


# ---------------------------------------------------------------------------
# 4. Loss Functions (Steps 1..3 Clean Anti-Shadow/Anti-Mud + Step 4 Frozen VGG19 Perceptual Texture)
# ---------------------------------------------------------------------------
def _ycbcr(x: torch.Tensor):
    y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    cb = -0.168736 * x[:, 0:1] - 0.331264 * x[:, 1:2] + 0.5 * x[:, 2:3]
    cr = 0.5 * x[:, 0:1] - 0.418688 * x[:, 1:2] - 0.081312 * x[:, 2:3]
    return y, cb, cr


class OfflineVGG19Perceptual(nn.Module):
    """Frozen VGG-19 feature extractor (`relu1_2, relu2_2, relu3_4`) loaded 100% offline."""

    def __init__(self, weight_path: str = VGG19_WEIGHTS):
        super().__init__()
        vgg = tvm.vgg19(weights=None)
        vgg.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
        feats = vgg.features
        self.s1 = nn.Sequential(*[feats[i] for i in range(0, 4)]).eval()   # relu1_2 (fine 1x surface grain)
        self.s2 = nn.Sequential(*[feats[i] for i in range(4, 9)]).eval()   # relu2_2 (local texture structure)
        self.s3 = nn.Sequential(*[feats[i] for i in range(9, 18)]).eval()  # relu3_4 (contextual object geometry)
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = (pred - self.mean) / self.std
        t = (target - self.mean) / self.std
        p1, t1 = self.s1(p), self.s1(t)
        p2, t2 = self.s2(p1), self.s2(t1)
        p3, t3 = self.s3(p2), self.s3(t2)
        return 0.45 * F.l1_loss(p1, t1) + 0.35 * F.l1_loss(p2, t2) + 0.20 * F.l1_loss(p3, t3)


class V1OptLoss(nn.Module):
    def __init__(self, step: int = 1):
        super().__init__()
        self.step = step
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        lh = torch.tensor([[0.5, 0.5], [-0.5, -0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        hl = torch.tensor([[0.5, -0.5], [0.5, -0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        self.register_buffer("haar_hf", torch.cat([lh, hl, hh], dim=0))
        self.vgg = OfflineVGG19Perceptual() if step == 4 else None

    def _grad_mag(self, y: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(y, self.kx, padding=1)
        gy = F.conv2d(y, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, out_dict: dict, target: torch.Tensor, lq: torch.Tensor, mask: torch.Tensor):
        pred = out_dict["rgb"]
        y_base = out_dict["y_base"]
        delta_pre = out_dict["delta_pre"]
        delta_post = out_dict["delta_post"]
        alpha_sum = out_dict["alpha_sum"]

        denom3 = (mask.sum() * 3.0).clamp(min=1.0)
        denom1 = mask.sum().clamp(min=1.0)

        # 1. Charbonnier fidelity + Cosine color angle
        charb = (torch.sqrt((pred - target) ** 2 + 1e-6) * mask).sum() / denom3
        cos_sim = F.cosine_similarity(pred.clamp(1e-4, 1.0), target.clamp(1e-4, 1.0), dim=1, eps=1e-6).unsqueeze(1)
        l_cos = ((1.0 - cos_sim) * mask).sum() / denom1

        pred_m = pred * mask + target * (1.0 - mask)
        py, pcb, pcr = _ycbcr(pred_m)
        ty, tcb, tcr = _ycbcr(target)
        ly, _, _ = _ycbcr(lq)

        # 2. YLAFA Chroma & Multi-Scale Low-Freq (16x, 32x) Chroma Anti-Mud Supervision
        l_chroma = F.l1_loss(pcb, tcb) + F.l1_loss(pcr, tcr)
        for s_lf in (16, 32):
            l_chroma = l_chroma + 0.45 * (
                F.l1_loss(F.avg_pool2d(pcb, s_lf, s_lf, ceil_mode=True), F.avg_pool2d(tcb, s_lf, s_lf, ceil_mode=True))
                + F.l1_loss(F.avg_pool2d(pcr, s_lf, s_lf, ceil_mode=True), F.avg_pool2d(tcr, s_lf, s_lf, ceil_mode=True))
            )
        l_base = F.l1_loss(
            F.avg_pool2d(y_base * mask + ty * (1.0 - mask), 8, 8, ceil_mode=True),
            F.avg_pool2d(ty, 8, 8, ceil_mode=True),
        )

        # 3. Multi-Scale Edge & Directional Haar Wavelet Loss
        l_edge = 0.0
        for s in (1, 2, 4):
            pys = F.avg_pool2d(py, s, s, ceil_mode=True) if s > 1 else py
            tys = F.avg_pool2d(ty, s, s, ceil_mode=True) if s > 1 else ty
            gp, gt = self._grad_mag(pys), self._grad_mag(tys)
            gm = gt.detach().mean() + 1e-6
            w_str = (torch.clamp(gt.detach() / gm, max=4.0) + 0.20) * (1.0 + torch.clamp(1.0 - tys.detach() * 3.0, 0.0, 1.0))
            l_edge = l_edge + ((gp - gt).abs() * w_str).mean() / gm
        l_edge = l_edge / 3.0

        wp_haar = F.conv2d(py, self.haar_hf, stride=2)
        wt_haar = F.conv2d(ty, self.haar_hf, stride=2)
        if self.step < 4:
            flat_gt_2x = (wt_haar.detach().abs().mean(dim=1, keepdim=True) < 0.006).float()
            l_haar = F.l1_loss(wp_haar, wt_haar) + 0.16 * (wp_haar.abs() * flat_gt_2x).mean()
        else:
            # Step 4 Anti-Smear: do NOT crush subtle surface grain on concrete; suppress ONLY isolated 1-px pinhole spikes!
            py_med_approx = F.avg_pool2d(F.pad(py, (1, 1, 1, 1), mode="reflect"), 3, 1)
            ty_med_approx = F.avg_pool2d(F.pad(ty, (1, 1, 1, 1), mode="reflect"), 3, 1)
            pinhole_excess = F.relu((py - py_med_approx).abs() - (ty - ty_med_approx).abs() - 0.014)
            l_haar = F.l1_loss(wp_haar, wt_haar) + 0.65 * pinhole_excess.mean()

        # 4. FFT Mid-High Texture Frequency Amplitude Matching (protects fine concrete & cabinet texture variance!)
        fp = torch.view_as_real(torch.fft.rfft2(py, norm="ortho"))
        ft = torch.view_as_real(torch.fft.rfft2(ty, norm="ortho"))
        ap = torch.sqrt(fp[..., 0] ** 2 + fp[..., 1] ** 2 + 1e-12)
        at = torch.sqrt(ft[..., 0] ** 2 + ft[..., 1] ** 2 + 1e-12)
        h, w = py.shape[-2:]
        fy = torch.fft.fftfreq(h, device=py.device).view(1, 1, -1, 1)
        fx = torch.fft.rfftfreq(w, device=py.device).view(1, 1, 1, -1)
        rad = torch.sqrt(fx * fx + fy * fy)
        band = ((rad >= 0.10) & (rad <= 0.45)).float()
        l_fft = ((ap - at).abs() * band).sum() / (band.sum() * py.shape[0] + 1e-6)

        # 5. Flat-Chroma Speckle Suppression + Dark Neutrality + Curve Smoothness
        gt_grad = self._grad_mag(ty).detach()
        flat_mask = (gt_grad < 0.022).float()
        pcb_hp = pcb - F.avg_pool2d(F.pad(pcb, (2, 2, 2, 2), mode="reflect"), 5, 1)
        pcr_hp = pcr - F.avg_pool2d(F.pad(pcr, (2, 2, 2, 2), mode="reflect"), 5, 1)
        l_flat_ch = ((pcb_hp.abs() + pcr_hp.abs()) * flat_mask).sum() / (flat_mask.sum() + 1e-6)

        dark_w = torch.clamp(1.0 - ly.detach() / (36.0 / 255.0), 0.0, 1.0)
        neut_m = ((tcb.detach().abs() + tcr.detach().abs()) < 0.055).float()
        wn = dark_w * neut_m * mask
        l_dark_neut = (((pcb - tcb).abs() + (pcr - tcr).abs()) * wn).sum() / (wn.sum() + 1e-6)

        tv_curve = (alpha_sum[:, :, :, 1:] - alpha_sum[:, :, :, :-1]).abs().mean() + (
            alpha_sum[:, :, 1:, :] - alpha_sum[:, :, :-1, :]
        ).abs().mean()
        reg_pre = (delta_pre.abs() * flat_mask).mean() + 0.02 * delta_post.mean().abs()

        if self.step == 4:
            l_vgg = self.vgg(pred_m, target)
            total = (
                0.72 * charb
                + 0.22 * l_vgg
                + 0.12 * l_cos
                + 0.36 * l_chroma
                + 0.35 * l_base
                + 0.32 * l_edge
                + 0.36 * l_haar
                + 0.20 * l_fft
                + 0.24 * l_flat_ch
                + 0.18 * l_dark_neut
                + 0.04 * tv_curve
                + 0.05 * reg_pre
            )
            vgg_val = float(l_vgg.item())
        else:
            total = (
                1.00 * charb
                + 0.12 * l_cos
                + 0.34 * l_chroma
                + 0.35 * l_base
                + 0.25 * l_edge
                + 0.30 * l_haar
                + 0.13 * l_fft
                + 0.22 * l_flat_ch
                + 0.16 * l_dark_neut
                + 0.04 * tv_curve
                + 0.06 * reg_pre
            )
            vgg_val = 0.0

        return total, {
            "charb": float(charb.item()),
            "vgg": vgg_val,
            "edge": float(l_edge.item()),
            "haar": float(l_haar.item()),
            "flat_ch": float(l_flat_ch.item()),
        }


# ---------------------------------------------------------------------------
# 5. Dev Selection, Stationary BN Calibration, Slimming & ONNX Export
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_dev_score(model: nn.Module, dev_items, domain: str, device: torch.device) -> dict:
    model.eval()
    psnrs, muds, nccs = [], [], []
    if domain == "lijing":
        for e in dev_items:
            gt = e["target64"].astype(np.float32)
            lq = np.asarray(Image.open(e["dark_1f"][0]).convert("RGB"), dtype=np.float32)
            mask = e["mask"]
            h, w = lq.shape[:2]
            ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
            pad = cv2.copyMakeBorder(lq, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else lq
            t = torch.from_numpy((pad / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
            pr = (model(t)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0)[:h, :w]
            vm = mask > 0.5
            mse = float(np.mean((pr[vm] - gt[vm]) ** 2))
            psnrs.append(10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8)))
            r, g, b = pr[..., 0], pr[..., 1], pr[..., 2]
            cb_lf = cv2.GaussianBlur(-0.168736 * r - 0.331264 * g + 0.5 * b, (21, 21), 5.0)
            cr_lf = cv2.GaussianBlur(0.5 * r - 0.418688 * g - 0.081312 * b, (21, 21), 5.0)
            yin = 0.299 * lq[..., 0] + 0.587 * lq[..., 1] + 0.114 * lq[..., 2]
            dm = vm & (yin < 25.0)
            if dm.sum() > 200:
                muds.append(float(0.5 * (cb_lf[dm].std() + cr_lf[dm].std())))
            ypr = 0.299 * r + 0.587 * g + 0.114 * b
            ygt = 0.299 * gt[..., 0] + 0.587 * gt[..., 1] + 0.114 * gt[..., 2]
            hp_p = (ypr - cv2.GaussianBlur(ypr, (5, 5), 1.2))[vm]
            hp_g = (ygt - cv2.GaussianBlur(ygt, (5, 5), 1.2))[vm]
            hp_p, hp_g = hp_p - hp_p.mean(), hp_g - hp_g.mean()
            nccs.append(float(np.dot(hp_p, hp_g) / (np.linalg.norm(hp_p) * np.linalg.norm(hp_g) + 1e-8)))
    else:
        for _, lq_u8, gt_u8 in dev_items:
            lq, gt = lq_u8.astype(np.float32), gt_u8.astype(np.float32)
            t = torch.from_numpy((lq / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
            pr = model(t)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0
            mse = float(np.mean((pr - gt) ** 2))
            psnrs.append(10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8)))
            r, g, b = pr[..., 0], pr[..., 1], pr[..., 2]
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b
            muds.append(float(0.5 * ((cb - cv2.GaussianBlur(cb, (5, 5), 1.2)).std() + (cr - cv2.GaussianBlur(cr, (5, 5), 1.2)).std())))
            ypr = 0.299 * r + 0.587 * g + 0.114 * b
            ygt = 0.299 * gt[..., 0] + 0.587 * gt[..., 1] + 0.114 * gt[..., 2]
            hp_p = (ypr - cv2.GaussianBlur(ypr, (5, 5), 1.2)).ravel()
            hp_g = (ygt - cv2.GaussianBlur(ygt, (5, 5), 1.2)).ravel()
            hp_p, hp_g = hp_p - hp_p.mean(), hp_g - hp_g.mean()
            nccs.append(float(np.dot(hp_p, hp_g) / (np.linalg.norm(hp_p) * np.linalg.norm(hp_g) + 1e-8)))

    psnr_m = float(np.mean(psnrs)) if psnrs else 0.0
    mud_m = float(np.mean(muds)) if muds else 0.0
    ncc_m = float(np.mean(nccs)) if nccs else 0.0
    score = psnr_m + 7.5 * ncc_m - 0.6 * mud_m
    return {"dev_psnr": psnr_m, "dev_mud": mud_m, "dev_ncc": ncc_m, "dev_score": score}


@torch.no_grad()
def calibrate_bn_and_slim(model: MobileIE6ChV1Opt, loader: DataLoader, device: torch.device, max_batches: int = 40):
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    for i, (lq, _, _) in enumerate(loader):
        if i >= max_batches:
            break
        _ = model(lq.to(device, non_blocking=True))
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1
    model.eval()
    slim_net = model.slim().to(device).eval()

    orig_m, orig_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x_chk = next(iter(loader))[0][:2].to(device)
    diff = float((model(x_chk) - slim_net(x_chk)).abs().max().item())
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = orig_m, orig_c
    assert diff < 1e-4, f"Slimming parity failed: {diff}"
    return slim_net, diff


def export_static_onnx(slim_net: nn.Module, out_onnx: str, h: int, w: int):
    slim_cpu = slim_net.cpu().eval()
    dummy = torch.rand(1, 3, h, w, dtype=torch.float32)
    os.makedirs(os.path.dirname(os.path.abspath(out_onnx)), exist_ok=True)
    torch.onnx.export(
        slim_cpu,
        dummy,
        out_onnx,
        opset_version=13,
        export_params=True,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, choices=[1, 2, 3, 4], required=True)
    ap.add_argument("--domain", choices=["lijing", "avm_sa8255"], required=True)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--crop_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--max_images", type=int, default=2000)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--init_ckpt", type=str, default="", help="Optional multi-branch checkpoint for Step 4 warm-start")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    gt_dirs = [
        os.path.join(DATA_ROOT, f"captured_avm_data_v1_261130/{side}")
        for side in ("front", "back", "left", "right")
    ]
    gt_dirs = [d for d in gt_dirs if os.path.isdir(d)]
    syn_ds = Stage4FisheyeDataset(
        gt_dirs,
        crop_size=args.crop_size,
        max_images=args.max_images,
        seed=args.seed,
        domain=args.domain,
        extreme_mode=(args.step == 4),
    )

    lol_ds = LOLv2RealTrainAnchorDataset(LOLV2_TRAIN_DIR, crop_size=args.crop_size, domain=args.domain)
    if args.domain == "lijing":
        real_ds = LijingConsistent64fDataset(
            os.path.join(MNX_ROOT, "datasets/lijing_0lc009b2_pairs_20261214/train"),
            crop_size=args.crop_size,
        )
        dev_items = real_ds.dev_entries
        real_prob, lol_prob = 0.42, 0.12
    else:
        real_ds = AVMRealPos1To4CleanDataset(
            os.path.join(MNX_ROOT, "datasets/avm_real_nv12_paired_20261203"),
            crop_size=args.crop_size,
        )
        dev_items = real_ds.dev_pairs
        # Cap glossy showroom epoxy pos01..04 to 0.18 so concrete/asphalt fisheye + LOLv2 textures dominate!
        real_prob, lol_prob = 0.18, 0.14

    ds = MultiSourceDataset(syn_ds, real_ds, lol_ds, real_prob=real_prob, lol_prob=lol_prob, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)

    model = MobileIE6ChV1Opt(step=args.step).to(device)
    if args.init_ckpt and os.path.isfile(args.init_ckpt):
        ck_init = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ck_init["params"], strict=True)
        print(f"[WarmStart] Loaded multi-branch weights from {args.init_ckpt}", flush=True)
    criterion = V1OptLoss(step=args.step).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(dl), eta_min=1e-5)

    print(
        f"[Start Step {args.step} | {args.domain}] train_params={count_params(model):,} | epochs={args.epochs} | steps/ep={len(dl)}",
        flush=True,
    )

    best_score = -1e9
    best_state = None
    history = []
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        ds.epoch = ep
        model.train()
        t0 = time.time()
        loss_acc = 0.0
        last_parts = {}
        for lq, gt, mask in dl:
            lq = lq.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_dict = model.forward_full(lq)
            out_fp32 = {k: v.float() for k, v in out_dict.items()}
            loss, last_parts = criterion(out_fp32, gt, lq, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            scheduler.step()
            loss_acc += float(loss.item())

        avg_loss = loss_acc / len(dl)
        dev = eval_dev_score(model, dev_items, args.domain, device)
        dt = time.time() - t0
        rec = {"epoch": ep, "loss": avg_loss, **last_parts, **dev, "sec": round(dt, 2)}
        history.append(rec)
        if ep == 1 or ep % 4 == 0 or ep == args.epochs or dev["dev_score"] > best_score:
            print(
                f"[Step{args.step} {args.domain}] Ep {ep:02d}/{args.epochs} loss={avg_loss:.4f} "
                f"(c={last_parts['charb']:.4f} vgg={last_parts['vgg']:.3f} e={last_parts['edge']:.3f} ch={last_parts['flat_ch']:.4f}) "
                f"| DEV psnr={dev['dev_psnr']:.2f} ncc={dev['dev_ncc']:.3f} mud={dev['dev_mud']:.2f} score={dev['dev_score']:.2f} ({dt:.1f}s)",
                flush=True,
            )
        if dev["dev_score"] > best_score:
            best_score = dev["dev_score"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state, strict=True)
    slim_net, slim_diff = calibrate_bn_and_slim(model, dl, device, max_batches=40)
    dev_final = eval_dev_score(slim_net, dev_items, args.domain, device)

    torch.save(
        {"params": model.state_dict(), "cfg": model.cfg, "step": args.step, "dev": dev_final},
        os.path.join(args.out_dir, "best_multibranch.pth"),
    )
    torch.save(
        {"params": slim_net.state_dict(), "cfg": slim_net.cfg, "step": args.step, "dev": dev_final, "slim_diff": slim_diff},
        os.path.join(args.out_dir, "best_slim.pth"),
    )

    onnx_h, onnx_w = (544, 960) if args.domain == "lijing" else (768, 960)
    onnx_path = os.path.join(args.out_dir, f"mobileie_v1opt_step{args.step}_{args.domain}_{onnx_w}x{onnx_h}.onnx")
    export_static_onnx(slim_net.cpu(), onnx_path, onnx_h, onnx_w)

    meta = {
        "step": args.step,
        "domain": args.domain,
        "cfg": slim_net.cfg,
        "train_params": count_params(model),
        "slim_params": count_params(slim_net),
        "slim_max_abs_diff": slim_diff,
        "total_train_sec": round(time.time() - t_start, 1),
        "final_slim_dev": dev_final,
        "onnx_path": onnx_path,
        "history": history,
    }
    with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(
        f"[DONE Step{args.step} {args.domain}] slim_params={meta['slim_params']:,} | slim_diff={slim_diff:.2e} | "
        f"DEV_PSNR={dev_final['dev_psnr']:.2f} DEV_NCC={dev_final['dev_ncc']:.3f} | sec={meta['total_train_sec']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
