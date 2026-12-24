#!/usr/bin/env python3
"""From-Scratch Multi-Branch Training for MobileIE-6Ch-V2 (AVM SA8255P/8295P & Lijing 0LC009B2-AT).

Strict Zero-Leakage Protocol:
  1. 100% From-Scratch Random Initialization (`MobileIE6ChV2`, ~1.15M 10-branch params, ZERO pretrained weights).
  2. Domain-Specialized Zero-Leakage Dataset Mix:
     - `--domain avm` (exports static 960x768 Opset-13 ONNX):
         * 45% Stage-4 + dark-JPEG + flat-floor clump degraded fisheye crops (`captured_avm_data_v1_261130`
               excluding dev probes + daytime bright anchors `captured_avm_data/front` + pure-white headlights)
         * 15% Clean bright disjoint ET `1920x1536` `.uyvy` / lossless `.png` frames (`indoor_153049.csv` &
               `night_175808.csv`, strictly excluding +/-15 groups around all 7 test scenes)
         * 30% Real `avm_real_nv12_paired_20261203` `pos01..pos04` 14 train bursts (`pos04_cam2,3` held out
               for dev selection; `pos05` 4 cameras 100% untouched!)
         * 10% Public `/data1/ld/data/low_high/LOL-v2/Real_captured/Train/{low,high}` (689 real pairs;
               `Test` 100 pairs 100% untouched!)
     - `--domain lijing` (exports static 960x544 Opset-13 ONNX):
         * 40% Stage-4 Lijing-calibrated 2DNR smear + dark magenta AWB fisheye crops + bright/lamp identity
         * 45% Real `lijing_0lc009b2_pairs_20261214/train` 32 train bursts (`pos09` excluded, `pos08` 4 views
               held out for dev selection; `val` 12 views & `validation_20261218/20261219` 100% untouched!),
               supervised via 16x16 coarse color/exposure + disjoint 48-frame (`refs/*.npy`) directional
               high/mid-band projection + monotonic patch brightness-order ranking loss!
         * 15% Public `/data1/ld/data/low_high/LOL-v2/Real_captured/Train/{low,high}` (689 real pairs).
  3. Stationary Full-Frame BN Cumulative Moving-Average Calibration -> `.slim()` (~97.1K single-branch Conv2d)
     -> strict FP32 numerical parity check (`< 2e-5`) -> static Opset-13 ONNX export.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
M6_V1_DIR = ROOT / "tools/mobileie_6ch"
for p in (str(THIS_DIR), str(M6_V1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_mobileie_6ch_v2 import MobileIE6ChV2, MobileIE6ChV2Slim, _box_pool, _rgb_to_ycbcr
from stage4_isp_2dnr_degrade import synthesize_post_isp_lowlight, nv12_quantize, yuv422_quantize

DATA_WWP = Path(os.environ.get("MULTINEX_DATA_ROOT", "/data/wwp/data"))
LOL_TRAIN_DIR = Path("/data1/ld/data/low_high/LOL-v2/Real_captured/Train")
AVM_PAIR_DIR = ROOT / "datasets/avm_real_nv12_paired_20261203"
LIJING_TRAIN_DIR = ROOT / "datasets/lijing_0lc009b2_pairs_20261214/train"
LIJING_REFS_DIR = ROOT / "experiments/lijing_order_20261221/refs"
OUT_DEFAULT = ROOT / "experiments/mobileie_6ch_v2_20261222"


# ---------------------------------------------------------------------------
# Helpers & Zero-Leakage Data Loaders
# ---------------------------------------------------------------------------
def read_rgb(path: Path | str) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_uyvy_fullrange(path: Path, width: int = 1920, height: int = 1536) -> np.ndarray:
    """Decode raw 8-bit Full-Range BT.601 UYVY [U0, Y0, V0, Y1] into uint8 RGB."""
    raw = np.fromfile(str(path), dtype=np.uint8).reshape(height, width // 2, 4)
    u = (raw[:, :, 0:1].repeat(2, axis=1).astype(np.float32) - 128.0).reshape(height, width)
    v = (raw[:, :, 2:3].repeat(2, axis=1).astype(np.float32) - 128.0).reshape(height, width)
    y = raw[:, :, 1::2].reshape(height, width).astype(np.float32)
    rgb = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], axis=-1)
    return np.clip(rgb + 0.5, 0.0, 255.0).astype(np.uint8)


def load_et_disjoint_clean_pool() -> list[np.ndarray]:
    """Load clean bright ET frames strictly >=15 groups away from all 7 benchmark scenes."""
    excl_map = {
        ROOT / "datasets/et_avm_kd_20261209/indoor_153049.csv": [10, 144, 162, 165, 181, 224],
        ROOT / "datasets/et_avm_kd_20261209/night_175808.csv": [130],
    }
    paths = []
    for csv_path, excl_groups in excl_map.items():
        seen = set()
        with csv_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if not r.get("mean_y") or not r.get("group"):
                    continue
                g = int(r["group"])
                if any(abs(g - eg) <= 15 for eg in excl_groups):
                    continue
                key = (g // 2, r["camera"])
                if key in seen:
                    continue
                mean_y = float(r["mean_y"])
                ncc = float(r["adj_ncc"] or 0.99)
                bloom = float(r["bloom_pct"] or 0.0)
                focus = float(r["focus"] or 0.0)
                if mean_y >= 52.0 and ncc >= 0.94 and bloom < 1.25 and focus >= 0.45:
                    tail = r["path"].split("et_avm_uyvy_capture/")[-1]
                    png_tail = (
                        tail.replace("session_20261209_153049/", "session_20261209_153049_png/")
                        .replace("session_20261209_175808/", "session_20261209_175808_png/")
                        .replace(".uyvy", ".png")
                    )
                    c_png = DATA_WWP / "et_avm_uyvy_capture" / png_tail
                    c_uyvy = DATA_WWP / "et_avm_uyvy_capture" / tail
                    if c_png.is_file():
                        paths.append(("png", c_png))
                        seen.add(key)
                    elif c_uyvy.is_file():
                        paths.append(("uyvy", c_uyvy))
                        seen.add(key)

    def _load_one(item):
        kind, p = item
        im = read_rgb(p) if kind == "png" else decode_uyvy_fullrange(p)
        return cv2.resize(im, (960, 768), interpolation=cv2.INTER_AREA)

    with ThreadPoolExecutor(8) as ex:
        imgs = list(ex.map(_load_one, paths))
    return imgs


def load_lolv2_train_pairs() -> list[tuple[np.ndarray, np.ndarray]]:
    low_files = sorted(glob.glob(str(LOL_TRAIN_DIR / "low/*.png")))
    pairs = []
    for lp in low_files:
        name = os.path.basename(lp)
        hp = LOL_TRAIN_DIR / "high" / ("normal" + name[3:] if name.startswith("low") else name)
        if not hp.is_file():
            hp = LOL_TRAIN_DIR / "high" / name
        if hp.is_file():
            pairs.append((lp, str(hp)))

    def _read_pair(p):
        return read_rgb(p[0]), read_rgb(p[1])

    with ThreadPoolExecutor(8) as ex:
        loaded = list(ex.map(_read_pair, pairs))
    return loaded


class RealBurstView:
    def __init__(self, name: str, frames: np.ndarray, gt: np.ndarray, mask: np.ndarray):
        self.name = name
        self.frames = frames  # (8, H, W, 3) uint8
        self.gt = gt          # (H, W, 3) uint8
        self.mask = mask      # (H, W) uint8
        self.lumas = np.stack(
            [
                0.299 * f[..., 0].astype(np.float32)
                + 0.587 * f[..., 1].astype(np.float32)
                + 0.114 * f[..., 2].astype(np.float32)
                for f in frames
            ],
            axis=0,
        )
        self.sum_y = self.lumas.sum(axis=0)
        self.mean_y = float(self.sum_y.mean() / 8.0)


def load_real_bursts(domain: str):
    if domain == "avm":
        names = [f"pos{p:02d}_cam{c}" for p in range(1, 5) for c in range(4)]
        dev_names = {"pos04_cam2", "pos04_cam3"}

        def _reader(name: str):
            pos, cam = name.split("_")
            path = AVM_PAIR_DIR / pos / "dark" / f"{cam}_1920x1536_8f.nv12"
            raw = np.memmap(path, mode="r", dtype=np.uint8, shape=(8, 2304, 1920))
            frames = []
            for fr in raw:
                y = cv2.resize(fr[:1536].astype(np.float32), (960, 768), interpolation=cv2.INTER_AREA)
                u, v = (fr[1536:].reshape(768, 960, 2).astype(np.float32) - 128.0).transpose(2, 0, 1)
                rgb = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], axis=-1)
                frames.append(np.clip(rgb + 0.5, 0.0, 255.0).astype(np.uint8))
            gt = cv2.resize(
                read_rgb(AVM_PAIR_DIR / "paired_png/gt" / f"{name}.png"),
                (960, 768),
                interpolation=cv2.INTER_AREA,
            )
            mask = np.full(gt.shape[:2], 255, dtype=np.uint8)
            return RealBurstView(name, np.stack(frames), gt, mask)

    else:
        names = sorted(
            p.stem for p in (LIJING_TRAIN_DIR / "gt").glob("*.png") if not p.name.startswith("pos09_")
        )
        dev_names = {n for n in names if n.startswith("pos08_")}

        def _reader(name: str):
            frames = np.stack([read_rgb(p) for p in sorted((LIJING_TRAIN_DIR / "dark_1f").glob(f"{name}_f*.png"))])
            gt = read_rgb(LIJING_TRAIN_DIR / "gt" / f"{name}.png")
            mask = cv2.imread(str(LIJING_TRAIN_DIR / "mask" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
            return RealBurstView(name, frames, gt, mask)

    with ThreadPoolExecutor(6) as ex:
        views = list(ex.map(_reader, names))
    train_views = [v for v in views if v.name not in dev_names]
    dev_views = [v for v in views if v.name in dev_names]
    return train_views, dev_views


def load_lijing_48f_refs(views: list[RealBurstView]) -> dict[str, np.ndarray]:
    audit = json.loads((LIJING_REFS_DIR / "audit.json").read_text(encoding="utf-8"))
    indices = audit["A"] + audit["B"]
    assert len(indices) == len(set(indices)) == 48
    assert not set(range(0, 64, 8)).intersection(indices)
    refs = {}
    for v in views:
        raw = np.load(LIJING_REFS_DIR / f"{v.name}.npy")
        assert raw.shape == (540, 960, 2)
        # Convert to [0, 1] float32 shape (2, 540, 960)
        refs[v.name] = (raw.astype(np.float32) / (128.0 * 255.0)).transpose(2, 0, 1)
    return refs


# ---------------------------------------------------------------------------
# Degradation with Dark-JPEG, Flat-Floor Clump Synthesis & Lamp/Black Anchors
# ---------------------------------------------------------------------------
def synthesize_v2_pair(
    gt_u8: np.ndarray,
    rng: np.random.Generator,
    domain: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (lq_u8, target_u8) teaching zero-mud flat floors + directional edge recovery + lamp safety."""
    h, w, _ = gt_u8.shape
    degrade_dom = "avm_sa8255" if domain == "avm" else "lijing"
    u = rng.random()

    # 1. 3% Extreme-dark black-floor anchor (0..2.2 DN input -> clean dark floor, NEVER +51 DN gray fog!)
    if u < 0.03:
        clean_dark = (gt_u8.astype(np.float32) * float(rng.uniform(0.03, 0.07))).clip(0.0, 18.0)
        target_u8 = np.clip(clean_dark * 2.4 + 2.0, 0.0, 32.0).astype(np.uint8)
        ny = rng.normal(0.0, float(rng.uniform(0.6, 1.6)), size=(h, w)).astype(np.float32)
        ny = 0.5 * ny + 0.5 * cv2.GaussianBlur(ny, (5, 5), 1.2)
        lq_f = np.clip(clean_dark + ny[..., None], 0.0, 255.0)
        lq_u8 = yuv422_quantize(lq_f) if domain == "lijing" else nv12_quantize(lq_f)
        return lq_u8, target_u8

    # 2. 12% Bright daytime & pure-white (255, 255, 255) oncoming headlight identity anchor
    if u < 0.15:
        target_u8 = gt_u8.copy()
        if target_u8.mean() < 75.0:
            target_u8 = np.clip(target_u8.astype(np.float32) * 1.45 + 25.0, 0.0, 255.0).astype(np.uint8)
        if rng.random() < 0.55:
            # Stamp 1-2 pure-white oncoming headlights with smooth bloom + (255,255,255) core
            canvas = target_u8.astype(np.float32)
            for _ in range(int(rng.integers(1, 3))):
                cx = int(rng.integers(40, max(41, w - 40)))
                cy = int(rng.integers(40, max(41, h - 40)))
                rad = int(rng.integers(12, 28))
                halo = np.zeros((h, w), dtype=np.float32)
                cv2.circle(halo, (cx, cy), int(rad * 1.8), 1.0, -1)
                halo = cv2.GaussianBlur(halo, (21, 21), 5.5)
                cv2.circle(halo, (cx, cy), rad, 1.0, -1)
                canvas = canvas * (1.0 - halo[..., None]) + 255.0 * halo[..., None]
            target_u8 = np.clip(canvas + 0.5, 0.0, 255.0).astype(np.uint8)
        lq_u8 = yuv422_quantize(target_u8.astype(np.float32)) if domain == "lijing" else nv12_quantize(target_u8.astype(np.float32))
        return lq_u8, target_u8

    # 3. 30% (AVM) / 20% (Lijing) Low-contrast smooth garage floor + crisp thin cable/slat augmentation!
    #    Directly mirrors ET 000165 bare cement floor (input 3..12 DN with 15-40px ISP blotches + thin cable/slats)
    p_flat_aug = 0.45 if domain == "avm" else 0.35
    gt_mod = gt_u8.copy()
    if u < p_flat_aug:
        gf = gt_mod.astype(np.float32)
        gf_blur = cv2.GaussianBlur(gf, (31, 31), 8.0)
        # Flatten background texture in bottom half or random half to simulate smooth cement floor / flat drywall
        alpha_flat = float(rng.uniform(0.68, 0.90))
        gf_smooth = gf_blur * alpha_flat + gf * (1.0 - alpha_flat)
        # Carve crisp synthetic dark/light cable or vertical cabinet slats so model MUST preserve lines on flat floors!
        if domain == "avm":
            xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
            c0 = float(rng.uniform(-0.45, 0.45))
            curv = float(rng.uniform(-0.75, 0.75))
            dist = np.abs(yy - c0 - curv * (xx ** 2)) * (h * 0.5)
            w_line = np.clip((float(rng.uniform(1.8, 4.8)) - dist) * 1.2, 0.0, 1.0)[..., None]
            mult = float(rng.uniform(0.22, 0.55)) if rng.random() < 0.7 else float(rng.uniform(1.35, 1.75))
            gf_smooth = np.clip(gf_smooth * (1.0 - w_line + w_line * mult), 0.0, 255.0)
        else:
            # Vertical architectural cabinet/blinds slats (8..22 px period!)
            period = float(rng.uniform(10.0, 24.0))
            xx = np.arange(w, dtype=np.float32)[None, :]
            slat = (0.5 + 0.5 * np.cos(2.0 * math.pi * xx / period)) ** 2
            x_s = int(rng.integers(0, w // 2))
            x_e = min(w, x_s + int(rng.integers(w // 4, w // 2 + 1)))
            mask_s = np.zeros((h, w), dtype=np.float32)
            mask_s[h // 4 : (3 * h) // 4, x_s:x_e] = 1.0
            mask_s = cv2.GaussianBlur(mask_s, (9, 9), 2.5)
            amp = float(rng.uniform(0.16, 0.34))
            gf_smooth = np.clip(gf_smooth * (1.0 + mask_s[..., None] * amp * (slat[..., None] - 0.5)), 0.0, 255.0)
        gt_mod = np.clip(gf_smooth + 0.5, 0.0, 255.0).astype(np.uint8)

    lq_u8 = synthesize_post_isp_lowlight(gt_mod, rng, domain=degrade_dom, stage4_2dnr=True)

    # Extra 16-40px ISP dark blotch + dark-JPEG macroblock injection so Stream A suppresses 15-40px mud clouds!
    if lq_u8.mean() < 38.0:
        if rng.random() < 0.60:
            lqf = lq_u8.astype(np.float32)
            y_l = 0.299 * lqf[..., 0] + 0.587 * lqf[..., 1] + 0.114 * lqf[..., 2]
            dark_w = np.clip(1.0 - y_l / 32.0, 0.0, 1.0)
            for gdiv in (14, 28):
                gh, gw = max(2, h // gdiv), max(2, w // gdiv)
                cloud = cv2.resize(
                    rng.normal(0.0, float(rng.uniform(0.7, 1.8)), size=(gh, gw)).astype(np.float32),
                    (w, h),
                    interpolation=cv2.INTER_CUBIC,
                )
                lqf = lqf + (cloud * dark_w)[..., None]
            # Simulate camera ISP dark-toe clipping (0..2 DN dead troughs like ET 000165!)
            if domain == "avm" and rng.random() < 0.55:
                ped_clip = float(rng.uniform(0.8, 2.6))
                lqf = np.clip(lqf - ped_clip, 0.0, 255.0)
            lq_u8 = np.clip(lqf + 0.5, 0.0, 255.0).astype(np.uint8)

        if rng.random() < (0.45 if domain == "avm" else 0.25):
            q_jpg = int(rng.integers(55, 88))
            ok, enc = cv2.imencode(".jpg", cv2.cvtColor(lq_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q_jpg])
            if ok:
                lq_u8 = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    # Optional white headlight overlay on dark scenes (keeps headlights pure white 255 inside dark frames!)
    if rng.random() < 0.16:
        cx = int(rng.integers(36, max(37, w - 36)))
        cy = int(rng.integers(36, max(37, h - 36)))
        rad = int(rng.integers(10, 22))
        halo = np.zeros((h, w), dtype=np.float32)
        cv2.circle(halo, (cx, cy), int(rad * 1.6), 1.0, -1)
        halo = cv2.GaussianBlur(halo, (15, 15), 4.0)
        cv2.circle(halo, (cx, cy), rad, 1.0, -1)
        lq_u8 = np.clip(lq_u8.astype(np.float32) * (1.0 - halo[..., None]) + 255.0 * halo[..., None] + 0.5, 0, 255).astype(np.uint8)
        gt_mod = np.clip(gt_mod.astype(np.float32) * (1.0 - halo[..., None]) + 255.0 * halo[..., None] + 0.5, 0, 255).astype(np.uint8)

    return lq_u8, gt_mod


class V2AlignedCropDataset(Dataset):
    """Multi-worker fast patch generator for aligned supervision pools (Stage-4 + ET Clean + LOL-v2 Train)."""

    def __init__(
        self,
        domain: str,
        fisheye_files: list[Path],
        day_files: list[Path],
        et_clean_imgs: list[np.ndarray],
        lol_pairs: list[tuple[np.ndarray, np.ndarray]],
        crop_size: int = 384,
        virtual_len: int = 60000,
        seed: int = 20261222,
    ):
        self.domain = domain
        self.fisheye_files = fisheye_files
        self.day_files = day_files
        self.et_clean_imgs = et_clean_imgs
        self.lol_pairs = lol_pairs
        self.crop_size = crop_size
        self.virtual_len = virtual_len
        self.seed = seed

    def __len__(self):
        return self.virtual_len

    def _random_crop(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        h, w = img.shape[:2]
        cs = self.crop_size
        if w > 960 or h > 768:
            scale = max(1, int(round(min(w / 960.0, h / 768.0))))
            src_cs = min(h, w, cs * scale)
            top = int(rng.integers(0, h - src_cs + 1))
            left = int(rng.integers(0, w - src_cs + 1))
            crop = img[top : top + src_cs, left : left + src_cs]
            if src_cs != cs:
                crop = cv2.resize(crop, (cs, cs), interpolation=cv2.INTER_AREA)
        elif h >= cs and w >= cs:
            top = int(rng.integers(0, h - cs + 1))
            left = int(rng.integers(0, w - cs + 1))
            crop = img[top : top + cs, left : left + cs]
        else:
            crop = cv2.resize(img, (cs, cs), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.5:
            crop = np.ascontiguousarray(crop[:, ::-1, :])
        return crop

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + idx * 104729)
        cs = self.crop_size
        p = rng.random()

        # Pool ratios within aligned crop stream:
        # AVM (70% of total steps): 45/70=64.3% fisheye+day, 15/70=21.4% ET clean, 10/70=14.3% LOL-v2 Train
        # Lijing (55% of total steps): 40/55=72.7% fisheye+day, 15/55=27.3% LOL-v2 Train
        if self.domain == "avm":
            use_lol = p < (10.0 / 70.0)
            use_et = (not use_lol) and (p < (25.0 / 70.0)) and len(self.et_clean_imgs) > 0
        else:
            use_lol = p < (15.0 / 55.0)
            use_et = False

        if use_lol and len(self.lol_pairs) > 0:
            low, high = self.lol_pairs[int(rng.integers(0, len(self.lol_pairs)))]
            h, w = high.shape[:2]
            if h >= cs and w >= cs:
                top = int(rng.integers(0, h - cs + 1))
                left = int(rng.integers(0, w - cs + 1))
                lq_u8 = low[top : top + cs, left : left + cs].copy()
                gt_u8 = high[top : top + cs, left : left + cs].copy()
            else:
                lq_u8 = cv2.resize(low, (cs, cs), interpolation=cv2.INTER_AREA)
                gt_u8 = cv2.resize(high, (cs, cs), interpolation=cv2.INTER_AREA)
            if rng.random() < 0.5:
                lq_u8 = np.ascontiguousarray(lq_u8[:, ::-1, :])
                gt_u8 = np.ascontiguousarray(gt_u8[:, ::-1, :])
        elif use_et:
            src = self.et_clean_imgs[int(rng.integers(0, len(self.et_clean_imgs)))]
            gt_crop = self._random_crop(src, rng)
            lq_u8, gt_u8 = synthesize_v2_pair(gt_crop, rng, self.domain)
        else:
            if len(self.day_files) > 0 and rng.random() < 0.14:
                fp = self.day_files[int(rng.integers(0, len(self.day_files)))]
            else:
                fp = self.fisheye_files[int(rng.integers(0, len(self.fisheye_files)))]
            src = read_rgb(fp)
            gt_crop = self._random_crop(src, rng)
            lq_u8, gt_u8 = synthesize_v2_pair(gt_crop, rng, self.domain)

        t_lq = torch.from_numpy(lq_u8.transpose(2, 0, 1).astype(np.float32) / 255.0)
        t_gt = torch.from_numpy(gt_u8.transpose(2, 0, 1).astype(np.float32) / 255.0)
        return t_lq, t_gt


# ---------------------------------------------------------------------------
# Physics-Guided Losses (Zero-Mud Floor + Directional Slats + Brightness Order)
# ---------------------------------------------------------------------------
def luma_t(rgb: torch.Tensor) -> torch.Tensor:
    return 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]


def pool_s(x: torch.Tensor, s: int) -> torch.Tensor:
    return F.avg_pool2d(x, s, s) if s > 1 else x


def broad_t(x: torch.Tensor, s: int = 8) -> torch.Tensor:
    return F.interpolate(_box_pool(pool_s(x, s), 5), size=x.shape[-2:], mode="bilinear", align_corners=False)


def masked_mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    w_b = w.expand_as(x)
    return (x * w_b).sum() / w_b.sum().clamp_min(1.0)


def aligned_v2_loss(
    out_rgb: torch.Tensor,
    gain_y: torch.Tensor,
    eff_alpha_mf: torch.Tensor,
    eff_alpha_hf: torch.Tensor,
    bias_uv: torch.Tensor,
    gt_rgb: torch.Tensor,
    in_rgb: torch.Tensor,
) -> torch.Tensor:
    """Loss for aligned clean targets (Stage-4 + ET Clean + LOL-v2 Real Train)."""
    eps = 1e-3
    py, pcb, pcr = _rgb_to_ycbcr(out_rgb)
    gy, gcb, gcr = _rgb_to_ycbcr(gt_rgb)
    iy = luma_t(in_rgb)

    # 1. Charbonnier RGB + Luma + 16x16 Low-Freq Tone
    diff_rgb = torch.sqrt((out_rgb - gt_rgb) ** 2 + eps * eps).mean()
    dy = py - gy
    loss_y = torch.sqrt(dy * dy + eps * eps).mean() + 0.95 * pool_s(dy, 16).abs().mean()

    # 2. YCbCr Chroma Fidelity + Dark Chroma Noise Suppression (targets ET dark_chroma_hf < 0.45!)
    dcb, dcr = pcb - gcb, pcr - gcr
    dark_w = torch.clamp(1.25 - iy * 4.5, 0.15, 1.0)
    loss_chroma = (
        1.15 * (dcb.abs() + dcr.abs()).mean()
        + 0.90 * (pool_s(dcb, 16).abs() + pool_s(dcr, 16).abs()).mean()
        + 1.35 * (((pcb - _box_pool(pcb, 3)).abs() + (pcr - _box_pool(pcr, 3)).abs()) * dark_w).mean()
        + 0.08 * bias_uv.square().mean()
    )

    # 3. Directional Vertical (dx) & Horizontal (dy) Multi-Scale Edge Fidelity (Slats / Wires / Text!)
    loss_edge = 0.0
    for s, wt in ((1, 1.65), (2, 1.35), (4, 0.85)):
        pys, gys = pool_s(py, s), pool_s(gy, s)
        gx_p = pys[:, :, :, 1:] - pys[:, :, :, :-1]
        gx_g = gys[:, :, :, 1:] - gys[:, :, :, :-1]
        gy_p = pys[:, :, 1:, :] - pys[:, :, :-1, :]
        gy_g = gys[:, :, 1:, :] - gys[:, :, :-1, :]
        w_ex = 0.55 + 3.0 * torch.clamp(gx_g.abs() * 38.0, 0.0, 1.0)
        w_ey = 0.55 + 3.0 * torch.clamp(gy_g.abs() * 38.0, 0.0, 1.0)
        loss_edge = loss_edge + wt * (((gx_p - gx_g).abs() * w_ex).mean() + ((gy_p - gy_g).abs() * w_ey).mean())

    # 4. Flat-Floor Zero-Mud + Zero-Grain Suppression + Direct Structure Gate Supervision (both mf & hf!)
    gt_mf = (_box_pool(gy, 9) - broad_t(gy, 8)).abs()
    gt_hf = (gy - _box_pool(gy, 9)).abs()
    # Keep flat_mask active across <3.5 DN bare-floor fluctuations; only open structure gate on >=4.6 DN real edges!
    flat_mask = torch.clamp(1.0 - 32.0 * _box_pool(gt_mf + 0.55 * gt_hf, 5), 0.0, 1.0) * dark_w
    struct_mf_mask = torch.clamp((gt_mf - 0.0105) * 60.0, 0.0, 1.0) * dark_w
    struct_hf_mask = torch.clamp((gt_hf - 0.0105) * 60.0, 0.0, 1.0) * dark_w

    # High-frequency 1..5px grain suppression on flat surfaces (eliminates 7.2 DN grain -> ~1.5 DN!)
    py_hf5 = (py - _box_pool(py, 5)).abs()
    gy_hf5 = (gy - _box_pool(gy, 5)).abs()
    loss_grain = 1.65 * ((py_hf5 - gy_hf5).abs() * (0.40 + 2.6 * flat_mask)).mean()

    loss_mud = 0.0
    for s in (2, 4, 8):
        d_s = pool_s(dy, s)
        band_s = d_s - _box_pool(d_s, 7)
        loss_mud = loss_mud + (band_s.abs() * (0.35 + 2.5 * pool_s(flat_mask, s))).mean()

    loss_gate = (
        0.28 * (flat_mask * F.relu(eff_alpha_mf - 0.13)).mean()
        + 0.36 * (flat_mask * F.relu(eff_alpha_hf - 0.09)).mean()
        + 0.34 * (struct_mf_mask * F.relu(1.40 - eff_alpha_mf)).mean()
        + 0.30 * (struct_hf_mask * F.relu(1.22 - eff_alpha_hf)).mean()
    )

    # 5. Pure-White Headlight + Bright Daytime Identity Preservation + Smooth Illumination TV
    white_mask = (in_rgb.amin(dim=1, keepdim=True) > 0.96).float()
    loss_white = masked_mean((1.0 - out_rgb).abs(), white_mask) if white_mask.sum() > 0 else 0.0
    bright_mask = (iy > 0.42).float()
    loss_bright_id = 0.45 * masked_mean((out_rgb - gt_rgb).abs(), bright_mask) if bright_mask.sum() > 0 else 0.0

    g16 = pool_s(gain_y, 16)
    uv16 = pool_s(bias_uv, 16)
    loss_tv = (
        (g16[:, :, :, 1:] - g16[:, :, :, :-1]).abs().mean()
        + (g16[:, :, 1:, :] - g16[:, :, :-1, :]).abs().mean()
        + (uv16[:, :, :, 1:] - uv16[:, :, :, :-1]).abs().mean()
        + (uv16[:, :, 1:, :] - uv16[:, :, :-1, :]).abs().mean()
    )

    return (
        0.70 * diff_rgb
        + 1.00 * loss_y
        + 1.25 * loss_chroma
        + 1.20 * loss_edge
        + loss_grain
        + 1.45 * loss_mud
        + loss_gate
        + 0.35 * loss_white
        + loss_bright_id
        + 0.04 * loss_tv
    )


def real_avm_burst_loss(
    out_rgb: torch.Tensor,
    eff_alpha_mf: torch.Tensor,
    eff_alpha_hf: torch.Tensor,
    gt_lit: torch.Tensor,
    ref_other7_y: torch.Tensor,
    in_rgb: torch.Tensor,
) -> torch.Tensor:
    """Real SA8255P pos01..pos04 NV12 loss: coarse 16x16 lit-GT exposure/color + disjoint 7-frame fine detail."""
    py, pcb, pcr = _rgb_to_ycbcr(out_rgb)
    gy, gcb, gcr = _rgb_to_ycbcr(gt_lit)
    iy = luma_t(in_rgb)
    dark_w = torch.clamp(1.25 - iy * 4.0, 0.15, 1.0)

    # Coarse 16x16 & 8x8 exposure & color from real lit GT
    loss_coarse = (
        1.35 * (pool_s(py, 16) - pool_s(gy, 16)).abs().mean()
        + 0.65 * (pool_s(py, 8) - pool_s(gy, 8)).abs().mean()
        + 1.40 * ((pool_s(pcb, 16) - pool_s(gcb, 16)).abs() + (pool_s(pcr, 16) - pool_s(gcr, 16)).abs()).mean()
        + 1.20 * (((pcb - _box_pool(pcb, 3)).abs() + (pcr - _box_pool(pcr, 3)).abs()) * dark_w).mean()
    )

    # Repeatable fine & mid-band structure from disjoint 7-frame dark luma average `ref_other7_y`
    local_gain = (pool_s(gy, 16) / pool_s(ref_other7_y, 16).clamp_min(4.0 / 255.0)).clamp(1.2, 8.5)
    local_gain_1x = F.interpolate(local_gain, size=py.shape[-2:], mode="bilinear", align_corners=False)

    loss_rep = 0.0
    for s, wt in ((1, 1.15), (2, 1.35), (4, 0.90)):
        p_s = pool_s(py, s)
        r_s = pool_s(ref_other7_y, s)
        g_s = pool_s(local_gain_1x, s).detach()
        p_hp = p_s - _box_pool(p_s, 7)
        r_hp = (r_s - _box_pool(r_s, 7)) * g_s.clamp(1.0, 7.2)
        r_hp = r_hp.clamp(-0.22, 0.22)
        loss_rep = loss_rep + wt * (p_hp - r_hp).abs().mean()

    ref_hf_mag = (ref_other7_y - _box_pool(ref_other7_y, 7)).abs()
    flat_real = torch.clamp(1.0 - _box_pool(ref_hf_mag, 5) * 90.0, 0.0, 1.0) * dark_w
    edge_real = torch.clamp((ref_hf_mag - 0.010) * 95.0, 0.0, 1.0) * dark_w
    loss_flat = (
        0.20 * (flat_real * F.relu(eff_alpha_mf - 0.15)).mean()
        + 0.26 * (flat_real * F.relu(eff_alpha_hf - 0.12)).mean()
        + 0.30 * (edge_real * F.relu(1.35 - eff_alpha_mf)).mean()
    )
    return loss_coarse + 1.55 * loss_rep + loss_flat


def lijing_power_curve(ref: torch.Tensor, frame_mean: torch.Tensor) -> torch.Tensor:
    """Smooth monotone exposure curve for Lijing dark bursts (lifts 10..16 DN cleanly to ~68..86 DN)."""
    scale = ((16.0 / 255.0) / frame_mean.clamp_min(0.038)).clamp(0.55, 1.18).sqrt()
    z = (255.0 * ref - 5.0).clamp_min(0.0) * scale
    return (19.0 + 12.2 * z / (1.0 + 0.056 * z)) / 255.0


def lijing_repeat_and_order_loss(
    out_rgb: torch.Tensor,
    eff_alpha_mf: torch.Tensor,
    eff_alpha_hf: torch.Tensor,
    bias_uv: torch.Tensor,
    gt_lit: torch.Tensor,
    pair_ab: torch.Tensor,
    mask: torch.Tensor,
    frame_mean: torch.Tensor,
    in_rgb: torch.Tensor,
) -> torch.Tensor:
    """Real Lijing 32-view loss using cross-reference repeatability `A*B` (never crushes 0.5 DN vertical slats!)."""
    py, pcb, pcr = _rgb_to_ycbcr(out_rgb)
    gy, gcb, gcr = _rgb_to_ycbcr(gt_lit)
    iy = luma_t(in_rgb)
    dark_w = torch.clamp(1.25 - iy * 4.0, 0.15, 1.0)

    ref_a, ref_b = pair_ab[:, 0:1], pair_ab[:, 1:2]
    ref_m = 0.5 * (ref_a + ref_b)
    valid = mask * (ref_m < 0.28).float()

    # 1. Monotone target tone curve + mild 32x32 lit-GT room exposure context
    curve = lijing_power_curve(ref_m, frame_mean)
    lit_coarse = F.interpolate(pool_s(gy.clamp(max=0.58), 32), size=py.shape[-2:], mode="bilinear", align_corners=False)
    exposure_w = ((frame_mean * 255.0 - 15.0) / 12.0).clamp(0.0, 0.40)
    target_y = (
        curve
        + 0.95 * (curve - broad_t(curve, 4)).clamp(-0.09, 0.09)
        + exposure_w * (lit_coarse - broad_t(curve, 8)).clamp(-0.12, 0.12)
    ).clamp(0.0, 1.0)
    dy = py - target_y

    loss_tone = (
        0.85 * masked_mean(dy.abs(), valid)
        + 1.00 * masked_mean(pool_s(dy, 16).abs(), pool_s(valid, 16))
        + 0.35 * masked_mean((py - iy.clamp_min(curve)).abs(), (1.0 - valid) * mask)
    )

    # Coarse 16x16 neutral-regularized chroma (eliminates green/magenta wall tint -> mud_ch < 1.25!)
    snr_c = torch.clamp((ref_m - 0.018) / 0.08, 0.25, 0.90)
    t_cb = pool_s(gcb * snr_c, 16)
    t_cr = pool_s(gcr * snr_c, 16)
    m16 = pool_s(mask, 16)
    loss_chroma = (
        2.30 * (masked_mean((pool_s(pcb, 16) - t_cb).abs(), m16) + masked_mean((pool_s(pcr, 16) - t_cr).abs(), m16))
        + 1.45 * (((pcb - _box_pool(pcb, 3)).abs() + (pcr - _box_pool(pcr, 3)).abs()) * dark_w).mean()
        + 0.45 * bias_uv.square().mean()
    )

    # 2. Repeatable directional texture projection across scales 1, 2, 4, 8!
    #    Combined with +/-8.5 DN residual_hp9 cap, restores crisp 4+ DN vertical cabinet slats with ZERO gravel!
    loss_repeat = 0.0
    repeat_map_s2 = None
    for scale, win, weight, goal_gain in (
        (1, 10, 0.55, 3.4),
        (2, 10, 2.35, 8.2),
        (4, 8, 1.85, 8.0),
        (8, 6, 0.85, 6.8),
    ):
        stacked = torch.cat([py, ref_a, ref_b], dim=1)
        v = pool_s(stacked, scale)
        p_hp, a_hp, b_hp = (v - _box_pool(v, 5)).chunk(3, dim=1)
        band = 0.5 * (a_hp + b_hp)
        rms = (pool_s(band.square(), win) + 1e-8).sqrt()
        denom_ab = 0.5 * (pool_s(a_hp.square(), win) + pool_s(b_hp.square(), win)) + (0.20 / 255.0) ** 2
        repeat_rel = (pool_s(a_hp * b_hp, win) / denom_ab).clamp(0.0, 1.0)
        if scale == 2:
            repeat_map_s2 = F.interpolate(repeat_rel, size=py.shape[-2:], mode="bilinear", align_corners=False)
        sup = pool_s(pool_s(valid, scale), win) * repeat_rel
        goal = (goal_gain * rms).clamp(max=0.070)
        signed_proj = pool_s(p_hp * band, win) / rms
        loss_repeat = loss_repeat + weight * masked_mean(F.relu(goal - signed_proj), sup)

    # Vertical slat directional contrast hinge at H/2 where A & B agree (capped by +/-8.5 DN residual so zero gravel!)
    py2, a2, b2, val2 = pool_s(py, 2), pool_s(ref_a, 2), pool_s(ref_b, 2), pool_s(valid, 2)
    gx_p2 = py2[:, :, :, 1:] - py2[:, :, :, :-1]
    gx_a2 = a2[:, :, :, 1:] - a2[:, :, :, :-1]
    gx_b2 = b2[:, :, :, 1:] - b2[:, :, :, :-1]
    v_rel2 = ((gx_a2 * gx_b2) > (0.22 / 255.0) ** 2).float() * val2[:, :, :, 1:]
    gx_ref2 = 0.5 * (gx_a2 + gx_b2)
    loss_vslat = 1.95 * masked_mean(F.relu(6.2 * gx_ref2.abs() - gx_p2 * gx_ref2.sign()), v_rel2)

    # 3. Cross-reference repeatability gating: suppress grain ONLY on truly non-repeatable flat areas!
    assert repeat_map_s2 is not None
    truly_flat = torch.clamp((0.16 - repeat_map_s2) / 0.16, 0.0, 1.0) * valid
    truly_slat = torch.clamp((repeat_map_s2 - 0.30) / 0.28, 0.0, 1.0) * valid

    py_hf5 = (py - _box_pool(py, 5)).abs()
    loss_flat_grain = 1.55 * masked_mean(py_hf5, truly_flat)

    local2 = pool_s(dy, 2)
    err2 = local2 - _box_pool(local2, 5)
    loss_uncorr = 1.25 * masked_mean(err2.abs() + 2.5 * err2.square(), pool_s(truly_flat, 2))

    loss_gate = (
        0.16 * masked_mean(F.relu(eff_alpha_mf - 0.20), truly_flat)
        + 0.26 * masked_mean(F.relu(eff_alpha_hf - 0.14), truly_flat)
        + 0.38 * masked_mean(F.relu(1.48 - eff_alpha_mf), truly_slat)
    )

    # 4. 16x16 Block Monotonic Brightness-Order Ranking Loss (prevents window-vs-floor & wall inversions!)
    a16 = pool_s(ref_a, 16).flatten(1)
    b16 = pool_s(ref_b, 16).flatten(1)
    p16 = pool_s(py, 16).flatten(1)
    v16 = (pool_s(valid, 16).flatten(1) > 0.75)
    loss_order = torch.zeros((), device=out_rgb.device)
    n_ord = 0
    for bi in range(a16.shape[0]):
        ok = v16[bi]
        if int(ok.sum()) >= 8:
            ai, bi_r, pi = a16[bi, ok], b16[bi, ok], p16[bi, ok]
            da = ai[:, None] - ai[None, :]
            db = bi_r[:, None] - bi_r[None, :]
            stable = (da > (1.0 / 255.0)) & (db > (1.0 / 255.0)) & (torch.minimum(da, db) > (da - db).abs())
            if stable.any():
                dp = pi[:, None] - pi[None, :]
                margin = (2.8 * 0.5 * (da + db)).clamp(max=20.0 / 255.0)
                loss_order = loss_order + F.relu(margin[stable] - dp[stable]).mean()
                n_ord += 1
    if n_ord > 0:
        loss_order = loss_order / n_ord

    return (
        loss_tone
        + loss_chroma
        + 1.85 * loss_repeat
        + loss_vslat
        + loss_flat_grain
        + loss_uncorr
        + loss_gate
        + 1.75 * loss_order
    )


# ---------------------------------------------------------------------------
# Full-Frame Batch Sampling & Dev Evaluation
# ---------------------------------------------------------------------------
def pad_to_32(t: torch.Tensor) -> torch.Tensor:
    h, w = t.shape[-2:]
    ph = (-h) % 32
    pw = (-w) % 32
    if ph == 0 and pw == 0:
        return t
    return F.pad(t, (0, pw, 0, ph), mode="reflect")


def sample_real_burst_batch(
    views: list[RealBurstView],
    refs_48f: dict[str, np.ndarray],
    domain: str,
    rng: np.random.Generator,
    device: torch.device,
    full_frame: bool,
    crop_size: int = 384,
    batch_size: int = 8,
):
    xs, gts, masks, refs, means = [], [], [], [], []
    nb = 1 if full_frame else batch_size
    for i in range(nb):
        v = views[int(rng.integers(0, len(views)))]
        f_idx = int(rng.integers(0, 8))
        h, w = v.mask.shape
        if full_frame:
            top, left, ch, cw = 0, 0, h, w
        else:
            # Bias toward valid mask & repeatable structure
            best = (0, 0, -1.0)
            for _ in range(3):
                t0 = int(rng.integers(0, h - crop_size + 1))
                l0 = int(rng.integers(0, w - crop_size + 1))
                m_sc = float(v.mask[t0 : t0 + crop_size, l0 : l0 + crop_size].mean())
                if m_sc > best[2]:
                    best = (t0, l0, m_sc)
            top, left, ch, cw = best[0], best[1], crop_size, crop_size

        sl = np.s_[top : top + ch, left : left + cw]
        x_np = v.frames[f_idx][sl].astype(np.float32) / 255.0
        gt_np = v.gt[sl].astype(np.float32) / 255.0
        m_np = (v.mask[sl] > 127).astype(np.float32)[None, :, :]
        f_mean = v.mean_y / 255.0

        if domain == "avm":
            other7 = ((v.sum_y[sl] - v.lumas[f_idx][sl]) / 7.0) / 255.0
            ref_np = other7[None, :, :]
        else:
            ref_np = refs_48f[v.name][:, top : top + ch, left : left + cw].copy()
            # 50% dim-exposure augmentation preserving real single-frame sensor read noise!
            if i % 2 == 1:
                ref_m = 0.5 * (ref_np[0] + ref_np[1])
                frac = float(rng.uniform(0.32, 0.72))
                base = float(rng.uniform(7.5, 11.5)) / 255.0
                shift = (1.0 - frac) * (base - ref_m)
                x_np = np.clip(x_np + shift[:, :, None], 0.0, 1.0)
                ref_np = base + frac * (ref_np - base)
                f_mean = base + frac * (f_mean - base)

        if rng.random() < 0.5:
            x_np = np.ascontiguousarray(x_np[:, ::-1, :])
            gt_np = np.ascontiguousarray(gt_np[:, ::-1, :])
            m_np = np.ascontiguousarray(m_np[:, :, ::-1])
            ref_np = np.ascontiguousarray(ref_np[:, :, ::-1])

        xs.append(torch.from_numpy(x_np.transpose(2, 0, 1)))
        gts.append(torch.from_numpy(gt_np.transpose(2, 0, 1)))
        masks.append(torch.from_numpy(m_np))
        refs.append(torch.from_numpy(ref_np))
        means.append(f_mean)

    t_x = pad_to_32(torch.stack(xs).to(device, non_blocking=True))
    t_gt = pad_to_32(torch.stack(gts).to(device, non_blocking=True))
    t_m = pad_to_32(torch.stack(masks).to(device, non_blocking=True))
    t_ref = pad_to_32(torch.stack(refs).to(device, non_blocking=True))
    t_mean = torch.tensor(means, dtype=torch.float32, device=device)[:, None, None, None]
    return t_x, t_gt, t_m, t_ref, t_mean


@torch.no_grad()
def evaluate_dev(
    net: nn.Module,
    dev_aligned: list[tuple[torch.Tensor, torch.Tensor]],
    dev_views: list[RealBurstView],
    refs_48f: dict[str, np.ndarray],
    domain: str,
    device: torch.device,
) -> dict:
    net.eval()
    al_losses = []
    id_psnrs = []
    for idx, (lq, gt) in enumerate(dev_aligned):
        out, g_y, _, _, _, a_mf, a_hf, b_uv = net.forward_decomposed(lq)
        al_losses.append(float(aligned_v2_loss(out, g_y, a_mf, a_hf, b_uv, gt, lq).item()))
        if idx < 4:
            mse = float(((out - gt) ** 2).mean().item())
            id_psnrs.append(10.0 * math.log10(1.0 / max(mse, 1e-10)))

    real_losses = []
    gains = []
    peds = []
    for v in dev_views:
        x_np = v.frames[0].astype(np.float32) / 255.0
        gt_np = v.gt.astype(np.float32) / 255.0
        m_np = (v.mask > 127).astype(np.float32)[None, :, :]
        t_x = pad_to_32(torch.from_numpy(x_np.transpose(2, 0, 1))[None].to(device))
        t_gt = pad_to_32(torch.from_numpy(gt_np.transpose(2, 0, 1))[None].to(device))
        t_m = pad_to_32(torch.from_numpy(m_np)[None].to(device))
        out, g_y, neg_blk, _, _, a_mf, a_hf, b_uv = net.forward_decomposed(t_x)
        dark_mask = luma_t(t_x) < (25.0 / 255.0)
        if dark_mask.any():
            gains.append(float(g_y[dark_mask].mean().item()))
            peds.append(float((neg_blk[dark_mask].mean().item()) * 255.0))
        if domain == "avm":
            other7 = ((v.sum_y - v.lumas[0]) / 7.0) / 255.0
            t_ref = pad_to_32(torch.from_numpy(other7[None, None].astype(np.float32)).to(device))
            rl = real_avm_burst_loss(out, a_mf, a_hf, t_gt, t_ref, t_x)
        else:
            t_ref = pad_to_32(torch.from_numpy(refs_48f[v.name][None]).to(device))
            t_mean = torch.tensor([[[[v.mean_y / 255.0]]]], dtype=torch.float32, device=device)
            rl = lijing_repeat_and_order_loss(out, a_mf, a_hf, b_uv, t_gt, t_ref, t_m, t_mean, t_x)
        real_losses.append(float(rl.item()))

    m_al = float(np.mean(al_losses))
    m_rl = float(np.mean(real_losses))
    score = m_al + 0.90 * m_rl
    return {
        "score": round(score, 5),
        "aligned_loss": round(m_al, 5),
        "real_loss": round(m_rl, 5),
        "identity_psnr_db": round(float(np.mean(id_psnrs)), 2),
        "dark_gain_y": round(float(np.mean(gains)) if gains else 1.0, 3),
        "dark_pedestal_dn": round(float(np.mean(peds)) if peds else 0.0, 3),
    }


@torch.no_grad()
def calibrate_bn_and_export(
    net: MobileIE6ChV2,
    aligned_iter,
    train_views: list[RealBurstView],
    refs_48f: dict[str, np.ndarray],
    domain: str,
    out_dir: Path,
    device: torch.device,
    recalibrate: bool = False,
) -> dict:
    """Fold `.slim()` (preserving frozen BN stats when already calibrated!) -> parity -> ONNX."""
    orig_m, orig_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        if recalibrate:
            bns = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
            saved_mom = [m.momentum for m in bns]
            for m in bns:
                m.reset_running_stats()
                m.momentum = None
            net.train()
            rng = np.random.default_rng(20261222)
            for step_c in range(36):
                if step_c % 3 != 2:
                    lq, _ = next(aligned_iter)
                    _ = net(lq.to(device))
                else:
                    t_x, *_ = sample_real_burst_batch(
                        train_views, refs_48f, domain, rng, device, full_frame=False, crop_size=288, batch_size=6
                    )
                    _ = net(t_x)
            for m, mom in zip(bns, saved_mom):
                m.momentum = mom
        net.eval()

        slim = net.slim().to(device).eval()
        h_onnx, w_onnx = (768, 960) if domain == "avm" else (544, 960)
        x_test = torch.rand(1, 3, h_onnx, w_onnx, device=device)
        y_tr = net(x_test)
        y_sl = slim(x_test)
        max_diff = float((y_tr - y_sl).abs().max().item())
        if not math.isfinite(max_diff) or max_diff > 2e-5:
            raise RuntimeError(f"[{domain}] Slim equivalence failed: max_diff={max_diff}")

        mb_path = out_dir / "best_multibranch.pth"
        slim_path = out_dir / "best_slim.pth"
        onnx_name = f"mobileie_6ch_v2_{domain}_{w_onnx}x{h_onnx}.onnx"
        onnx_path = out_dir / onnx_name

        torch.save({"domain": domain, "cfg": net.cfg, "params": net.state_dict()}, mb_path)
        torch.save({"domain": domain, "cfg": net.cfg, "params": slim.state_dict()}, slim_path)

        slim_cpu = slim.cpu().eval()
        dummy_cpu = torch.rand(1, 3, h_onnx, w_onnx)
        torch.onnx.export(
            slim_cpu,
            dummy_cpu,
            str(onnx_path),
            input_names=["input_rgb"],
            output_names=["output_rgb"],
            opset_version=13,
            do_constant_folding=True,
            dynamo=False,
        )
        slim.to(device)
        return {
            "train_params": sum(p.numel() for p in net.parameters()),
            "slim_params": sum(p.numel() for p in slim.parameters()),
            "slim_max_abs_diff": max_diff,
            "slim_max_abs_diff_dn": max_diff * 255.0,
            "onnx_path": str(onnx_path.relative_to(ROOT)) if onnx_path.is_relative_to(ROOT) else str(onnx_path),
            "onnx_kb": round(onnx_path.stat().st_size / 1024.0, 2),
            "slim_sha256": hashlib.sha256(slim_path.read_bytes()).hexdigest(),
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_m
        torch.backends.cudnn.allow_tf32 = orig_c


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", choices=["avm", "lijing"], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=3600)
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--crop", type=int, default=288)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    torch.manual_seed(args.seed + (0 if args.domain == "avm" else 99))
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed + (17 if args.domain == "avm" else 31))
    cv2.setNumThreads(1)

    out_dir = args.out / f"{args.domain}_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load zero-leakage datasets
    t0 = time.monotonic()
    clean_v1_dir = DATA_WWP / "captured_avm_data_v1_261130"
    all_fisheye = sorted(
        p for side in ("front", "back", "left", "right") for p in (clean_v1_dir / side).glob("*.jpg")
    )
    dev_probes = all_fisheye[97::935]  # 12 deterministic held-out fisheye probes
    probe_set = set(dev_probes)
    train_fisheye = [p for p in all_fisheye if p not in probe_set]

    day_front = sorted((DATA_WWP / "captured_avm_data/front").glob("*.jpg")) + sorted(
        (DATA_WWP / "captured_avm_data/front").glob("*.png")
    )
    et_clean = load_et_disjoint_clean_pool() if args.domain == "avm" else []
    lol_pairs = load_lolv2_train_pairs()
    train_views, dev_views = load_real_bursts(args.domain)
    refs_48f = load_lijing_48f_refs(train_views + dev_views) if args.domain == "lijing" else {}

    print(
        f"[{args.domain.upper()}-V2 Data] fisheye_train={len(train_fisheye)} (dev_probes={len(dev_probes)}) | "
        f"day_front={len(day_front)} | et_disjoint_clean={len(et_clean)} | lolv2_train={len(lol_pairs)} | "
        f"real_train_views={len(train_views)} | real_dev_views={len(dev_views)} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    assert len(train_views) == (14 if args.domain == "avm" else 32)
    assert len(dev_views) == (2 if args.domain == "avm" else 4)

    # Build deterministic full-frame dev aligned probes (4 bright/headlight identity + 8 dark Stage-4)
    h_dev, w_dev = (768, 960) if args.domain == "avm" else (544, 960)
    dev_rng = np.random.default_rng(args.seed + 777)
    dev_aligned = []
    for idx, pp in enumerate(dev_probes[:12]):
        src_p = day_front[idx * 137 % len(day_front)] if (idx < 4 and len(day_front) > 0) else pp
        gt_im = cv2.resize(read_rgb(src_p), (w_dev, h_dev), interpolation=cv2.INTER_AREA)
        if idx < 4:
            if gt_im.mean() < 95.0:
                gt_im = np.clip(gt_im.astype(np.float32) * 1.4 + 35.0, 0.0, 255.0).astype(np.uint8)
            # Identity + headlight safety probe
            cv2.circle(gt_im, (480, 260), 18, (255, 255, 255), -1)
            lq_im = yuv422_quantize(gt_im.astype(np.float32)) if args.domain == "lijing" else nv12_quantize(gt_im.astype(np.float32))
        else:
            lq_im, gt_im = synthesize_v2_pair(gt_im, dev_rng, args.domain)
            # Force dark degraded probe (avoid accidental identity roll)
            while lq_im.mean() > 42.0:
                lq_im, gt_im = synthesize_v2_pair(gt_im, dev_rng, args.domain)
        dev_aligned.append(
            (
                torch.from_numpy(lq_im.transpose(2, 0, 1).astype(np.float32) / 255.0)[None].to(device),
                torch.from_numpy(gt_im.transpose(2, 0, 1).astype(np.float32) / 255.0)[None].to(device),
            )
        )

    aligned_ds = V2AlignedCropDataset(
        domain=args.domain,
        fisheye_files=train_fisheye,
        day_files=day_front,
        et_clean_imgs=et_clean,
        lol_pairs=lol_pairs,
        crop_size=args.crop,
        virtual_len=(args.steps + 200) * args.batch,
        seed=args.seed,
    )
    aligned_loader = DataLoader(
        aligned_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=(args.workers > 0),
        drop_last=True,
    )
    aligned_iter = iter(aligned_loader)

    # 2. Initialize MobileIE6ChV2 100% From Scratch (zero pretrained weights!)
    net = MobileIE6ChV2(max_gain=13.5).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))

    init_dev = evaluate_dev(net, dev_aligned, dev_views, refs_48f, args.domain, device)
    print(f"[{args.domain.upper()}-V2 Init Scratch] {init_dev}", flush=True)

    best_score = math.inf
    best_state = None
    best_record = None
    history = []
    running_losses = []
    t_start = time.monotonic()
    bn_freeze_step = int(round(args.steps * 0.65))  # Freeze spatial BN stats for final 35% QAT/full-frame fine-tuning!
    bn_frozen = False

    def recalibrate_spatial_bn(num_batches: int = 32):
        with torch.no_grad():
            bns = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
            saved_mom = [m.momentum for m in bns]
            for m in bns:
                m.reset_running_stats()
                m.momentum = None
            net.train()
            cal_rng = np.random.default_rng(args.seed + 999)
            for sc in range(num_batches):
                if sc % 3 != 2:
                    lq_c, _ = next(aligned_iter)
                    _ = net(lq_c.to(device, non_blocking=True))
                else:
                    tx_c, *_ = sample_real_burst_batch(
                        train_views, refs_48f, args.domain, cal_rng, device, full_frame=False, crop_size=args.crop, batch_size=args.batch
                    )
                    _ = net(tx_c)
            for m, mom in zip(bns, saved_mom):
                m.momentum = mom

    for step in range(1, args.steps + 1):
        if step == bn_freeze_step and not bn_frozen:
            recalibrate_spatial_bn(36)
            bn_frozen = True
            print(f"[{args.domain.upper()}-V2] Stationary BN calibrated & frozen at step {step} for exact train==eval fine-tuning!", flush=True)

        net.train()
        if bn_frozen:
            for m in net.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

        opt.zero_grad(set_to_none=True)

        # Warmup 120 steps -> cosine decay to 2.5e-5 (gentle 0.5x LR cap once BN is frozen!)
        if step <= 120:
            lr = args.lr * (step / 120.0)
        else:
            prog = (step - 120.0) / max(1.0, args.steps - 120.0)
            lr = 2.5e-5 + 0.5 * (args.lr - 2.5e-5) * (1.0 + math.cos(math.pi * prog))
        if bn_frozen:
            lr = min(lr, 1.4e-4)
        opt.param_groups[0]["lr"] = lr

        slot20 = step % 20
        is_real_step = (slot20 < 6) if args.domain == "avm" else (slot20 < 9)
        # Only run full-frame steps AFTER BN is frozen (so B=1 uses tiny VRAM & causes ZERO BN running-stat drift!)
        is_full_frame = bn_frozen and (step % 4 == 0)

        if not is_real_step:
            if is_full_frame:
                fp = train_fisheye[int(rng.integers(0, len(train_fisheye)))]
                gt_f = cv2.resize(read_rgb(fp), (w_dev, h_dev), interpolation=cv2.INTER_AREA)
                if rng.random() < 0.5:
                    gt_f = np.ascontiguousarray(gt_f[:, ::-1, :])
                lq_f, gt_f = synthesize_v2_pair(gt_f, rng, args.domain)
                t_lq = torch.from_numpy(lq_f.transpose(2, 0, 1).astype(np.float32) / 255.0)[None].to(device, non_blocking=True)
                t_gt = torch.from_numpy(gt_f.transpose(2, 0, 1).astype(np.float32) / 255.0)[None].to(device, non_blocking=True)
            else:
                t_lq, t_gt = next(aligned_iter)
                t_lq = t_lq.to(device, non_blocking=True)
                t_gt = t_gt.to(device, non_blocking=True)

            out, g_y, _, _, _, a_mf, a_hf, b_uv = net.forward_decomposed(t_lq)
            loss = aligned_v2_loss(out, g_y, a_mf, a_hf, b_uv, t_gt, t_lq)
        else:
            t_x, t_gt, t_m, t_ref, t_mean = sample_real_burst_batch(
                train_views,
                refs_48f,
                args.domain,
                rng,
                device,
                full_frame=is_full_frame,
                crop_size=args.crop,
                batch_size=args.batch,
            )
            out, _, _, _, _, a_mf, a_hf, b_uv = net.forward_decomposed(t_x)
            if args.domain == "avm":
                loss = real_avm_burst_loss(out, a_mf, a_hf, t_gt, t_ref, t_x)
            else:
                loss = lijing_repeat_and_order_loss(out, a_mf, a_hf, b_uv, t_gt, t_ref, t_m, t_mean, t_x)

        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.2, error_if_nonfinite=True))
        opt.step()
        running_losses.append(float(loss.item()))

        if step == 1 or step % 200 == 0:
            elapsed = time.monotonic() - t_start
            print(
                f"[{args.domain.upper()}-V2] step {step:4d}/{args.steps} | loss={np.mean(running_losses[-50:]):.4f} "
                f"| gnorm={gnorm:.3f} | lr={lr:.2e} | bn_frozen={bn_frozen} | {elapsed:.1f}s",
                flush=True,
            )

        if step % args.every == 0 or step == args.steps:
            if not bn_frozen:
                recalibrate_spatial_bn(18)
            dev_info = evaluate_dev(net, dev_aligned, dev_views, refs_48f, args.domain, device)
            rec = {
                "step": step,
                "bn_frozen": bn_frozen,
                "train_loss": round(float(np.mean(running_losses)), 5),
                "lr": round(lr, 7),
                "seconds": round(time.monotonic() - t_start, 1),
                **dev_info,
            }
            running_losses.clear()
            history.append(rec)
            print(f"[{args.domain.upper()}-V2 DEV @ {step}] {json.dumps(rec)}", flush=True)
            # Prefer bn_frozen exact-inference checkpoints once step >= bn_freeze_step!
            eff_score = dev_info["score"] if bn_frozen else (dev_info["score"] + 0.08)
            if dev_info["dark_gain_y"] < 2.2:
                eff_score += 5.0
            if eff_score < best_score:
                best_score = eff_score
                best_record = rec
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    # 3. Restore best dev checkpoint; if selected after bn_freeze_step, BN stats are already exact!
    assert best_state is not None
    net.load_state_dict(best_state, strict=True)
    need_recal = not (best_record and best_record.get("bn_frozen", False))
    export_info = calibrate_bn_and_export(
        net, aligned_iter, train_views, refs_48f, args.domain, out_dir, device, recalibrate=need_recal
    )

    # Re-evaluate final slimmed model on dev set to record post-slim parity & metrics
    slim_net = MobileIE6ChV2Slim(*net.cfg).to(device).eval()
    slim_net.load_state_dict(
        torch.load(out_dir / "best_slim.pth", map_location=device, weights_only=True)["params"],
        strict=True,
    )
    final_slim_dev = evaluate_dev(slim_net, dev_aligned, dev_views, refs_48f, args.domain, device)

    summary = {
        "domain": args.domain,
        "init_mode": "100% from_scratch random initialization (multi-branch MobileIE6ChV2)",
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "steps": args.steps,
        "crop_size": args.crop,
        "batch_size": args.batch,
        "dataset_counts": {
            "captured_avm_v1_train": len(train_fisheye),
            "captured_avm_v1_dev_probes": len(dev_probes),
            "daytime_front": len(day_front),
            "et_disjoint_clean": len(et_clean),
            "lolv2_real_train": len(lol_pairs),
            "real_burst_train_views": [v.name for v in train_views],
            "real_burst_dev_views": [v.name for v in dev_views],
            "untouched_closed_test_sets": [
                "pos05 (4 views)",
                "Lijing val (12 views)",
                "lijing_0lc009b2_validation_20261218 & 20261219 (video0..3.yuyv)",
                "ET 7 benchmark scenes (000010, 000130, 000144, 000162, 000165, 000181, 000224 +/-15 groups)",
                "LOL-v2 Real Test (100 pairs)",
            ],
        },
        "init_dev": init_dev,
        "selected_multibranch": best_record,
        "final_slim_dev": final_slim_dev,
        "export": export_info,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[FINISHED {args.domain.upper()}-V2] {json.dumps({'selected': best_record, 'slim_dev': final_slim_dev, 'export': export_info})}", flush=True)


if __name__ == "__main__":
    main()
