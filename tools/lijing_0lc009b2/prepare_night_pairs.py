#!/usr/bin/env python3
"""Prepare aligned Lijing 0LC009B2 (ISX031 + MAX9295A, FOV 195°) paired dataset + ISP calibration bank.

Reads lossless 1920x1080 64-frame Full-Range BT.601 YUYV pairs from:
  $MULTINEX_DATA_ROOT/night_pairs/

Outputs to datasets/lijing_0lc009b2_pairs_20261214/:
  - {train,val}/gt/<id>.png              (64-frame noise-free bright GT, 960x540 INTER_AREA)
  - {train,val}/dark_1f/<id>_f{k}.png    (8 spaced single dark frames, subpixel ECC aligned to GT)
  - {train,val}/dark_mfnr/<id>_{4f,8f,64f}.png (multi-frame temporally averaged dark inputs)
  - {train,val}/mask/<id>.png            (valid mask excluding fisheye dead corners, moving people, screen changes)
  - lijing_0lc009b2_isp_profile.json     (spec sheet + measured WDR tone, magenta dark AWB, noise curves, MTF/shading)
  - lijing_0lc009b2_noise_bank.npz       (real Lijing ISX031 192x192x3 residual noise patches from TRAIN takes only)
  - manifest.csv                         (full per-pair alignment & quality metrics)
"""

from __future__ import annotations

import csv
import glob
import json
import os
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_ROOT = os.path.join(os.environ.get("MULTINEX_DATA_ROOT", os.path.abspath(os.path.join(ROOT, "../../../data"))), "night_pairs")
OUT_ROOT = os.path.join(ROOT, "datasets/lijing_0lc009b2_pairs_20261214")

# Strict position-level held-out validation split (covers BOTH lab & office_02 + darkest floors)
VAL_TAKES = {
    "pos04_20261212_190612",
    "pos10_20261212_192724",
    "office_02/pos01_20261212_194653",
}

TARGET_W, TARGET_H = 960, 540
SINGLE_FRAME_INDICES = [0, 8, 16, 24, 32, 40, 48, 56]


def yuyv_to_rgb_bt601_full(raw_u8: np.ndarray, w: int = 1920, h: int = 1080) -> np.ndarray:
    """Decode lossless V4L2 YUYV (colorspace=8, BT.601 Full-Range 0..255) to float32 RGB."""
    yuyv = raw_u8.reshape(h, w // 2, 4).astype(np.float32)
    Y = np.empty((h, w), dtype=np.float32)
    Y[:, 0::2] = yuyv[:, :, 0]
    Y[:, 1::2] = yuyv[:, :, 2]
    U = np.repeat(yuyv[:, :, 1], 2, axis=1) - 128.0
    V = np.repeat(yuyv[:, :, 3], 2, axis=1) - 128.0
    R = np.clip(Y + 1.402 * V, 0.0, 255.0)
    G = np.clip(Y - 0.344136 * U - 0.714136 * V, 0.0, 255.0)
    B = np.clip(Y + 1.772 * U, 0.0, 255.0)
    return np.stack([R, G, B], axis=-1)


def rgb_to_ycbcr(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def load_yuyv_burst_960(path: str, w: int = 1920, h: int = 1080, max_frames: int = 64) -> np.ndarray:
    """Load up to max_frames from a YUYV file and downscale each frame via INTER_AREA to (N, 540, 960, 3) float32."""
    fsz = w * h * 2
    n_avail = min(max_frames, os.path.getsize(path) // fsz)
    raw = np.fromfile(path, dtype=np.uint8, count=fsz * n_avail).reshape(n_avail, h * w * 2)
    out = np.empty((n_avail, TARGET_H, TARGET_W, 3), dtype=np.float32)
    for k in range(n_avail):
        rgb = yuyv_to_rgb_bt601_full(raw[k], w, h)
        out[k] = cv2.resize(rgb, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
    return out


def highpass_norm(img_rgb: np.ndarray) -> np.ndarray:
    y = 0.299 * img_rgb[..., 0] + 0.587 * img_rgb[..., 1] + 0.114 * img_rgb[..., 2]
    # Gamma stretch so dark edges match bright edge scale
    y_g = np.power(np.clip(y / 255.0, 0.0, 1.0), 0.45) * 255.0
    hp = y_g - cv2.GaussianBlur(y_g, (15, 15), 3.0)
    std = float(hp.std()) + 1e-6
    return (hp / std).astype(np.float32)


def ecc_align_dark_to_gt(dark_mean: np.ndarray, gt_mean: np.ndarray) -> Tuple[np.ndarray, float, float, float, float]:
    """Subpixel ECC Euclidean alignment of dark_mean onto gt_mean at 960x540.

    Returns (warp_2x3, shift_px, rot_deg, ncc_before, ncc_after).
    """
    tmpl = highpass_norm(gt_mean)
    src = highpass_norm(dark_mean)

    # Mask out outer fisheye border (top/bottom/left/right 5%)
    h, w = tmpl.shape
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    roi_mask[int(h * 0.06) : int(h * 0.94), int(w * 0.06) : int(w * 0.94)] = 1

    def calc_ncc(a, b):
        m = roi_mask > 0
        av, bv = a[m].astype(np.float64), b[m].astype(np.float64)
        av -= av.mean()
        bv -= bv.mean()
        return float(np.dot(av, bv) / (np.linalg.norm(av) * np.linalg.norm(bv) + 1e-12))

    ncc_before = calc_ncc(tmpl, src)

    # Initial translation estimate via phase correlation
    (dx0, dy0), _ = cv2.phaseCorrelate(src * roi_mask, tmpl * roi_mask)
    if abs(dx0) > 15.0 or abs(dy0) > 15.0:
        dx0, dy0 = 0.0, 0.0

    warp = np.array([[1.0, 0.0, dx0], [0.0, 1.0, dy0]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    try:
        _, warp_out = cv2.findTransformECC(
            tmpl,
            src,
            warp,
            cv2.MOTION_EUCLIDEAN,
            criteria,
            inputMask=roi_mask,
            gaussFiltSize=5,
        )
        # Verify alignment actually improved and stayed reasonable (< 12 px, < 2 deg)
        tx, ty = float(warp_out[0, 2]), float(warp_out[1, 2])
        rot_deg = float(np.degrees(np.arctan2(warp_out[1, 0], warp_out[0, 0])))
        shift_px = float(np.hypot(tx, ty))
        src_w = cv2.warpAffine(
            src, warp_out, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
        )
        ncc_after = calc_ncc(tmpl, src_w)
        if shift_px <= 12.0 and abs(rot_deg) <= 2.0 and ncc_after >= ncc_before - 0.01:
            return warp_out, shift_px, rot_deg, ncc_before, ncc_after
    except cv2.error:
        pass

    # Fallback to pure phase-correlation translation if ECC failed
    warp_fb = np.array([[1.0, 0.0, dx0], [0.0, 1.0, dy0]], dtype=np.float32)
    src_fb = cv2.warpAffine(
        src, warp_fb, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    ncc_fb = calc_ncc(tmpl, src_fb)
    if ncc_fb > ncc_before:
        return warp_fb, float(np.hypot(dx0, dy0)), 0.0, ncc_before, ncc_fb
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32), 0.0, 0.0, ncc_before, ncc_before


def apply_ecc_warp(img_f32: np.ndarray, warp: np.ndarray) -> np.ndarray:
    h, w = img_f32.shape[:2]
    warped = cv2.warpAffine(
        img_f32.astype(np.float32),
        warp,
        (w, h),
        flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.clip(warped, 0.0, 255.0)


def build_change_mask(dark_aligned_mean: np.ndarray, gt_mean: np.ndarray) -> Tuple[np.ndarray, float]:
    """Build soft validity mask in [0, 1] excluding:
      1. Extreme fisheye dead black corners (Y_gt < 5)
      2. Self-luminous monitors / RGB LEDs whose brightness inverts between off/on (Y_dark > 0.85 * Y_gt and Y_dark > 45)
      3. Moving objects / people (e.g. person standing behind robot in pos05_on) via local structural disagreement.
    """
    y_d, _, _ = rgb_to_ycbcr(dark_aligned_mean)
    y_g, _, _ = rgb_to_ycbcr(gt_mean)

    # 1. Fisheye valid region
    valid_fov = (y_g >= 5.0).astype(np.float32)

    # 2. Self-luminous monitor / LED regions (bright even when room lights are off!)
    self_lit = (y_d > 55.0) & (y_d > 0.70 * y_g)
    # Dilate slightly to cover LED halo
    self_lit_u8 = cv2.dilate(self_lit.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1)
    not_self_lit = 1.0 - 0.85 * self_lit_u8.astype(np.float32)

    # 3. Structural change detection (catches moving person / moved chair between off and on)
    # Compute local zero-mean normalized cross-correlation (ZNCC) in 25x25 patches on gamma-stretched Y
    yd_n = np.power(np.clip(y_d / 255.0, 0.0, 1.0), 0.45)
    yg_n = np.power(np.clip(y_g / 255.0, 0.0, 1.0), 0.45)
    k = (25, 25)
    mu_d = cv2.boxFilter(yd_n, cv2.CV_32F, k)
    mu_g = cv2.boxFilter(yg_n, cv2.CV_32F, k)
    var_d = np.maximum(cv2.boxFilter(yd_n * yd_n, cv2.CV_32F, k) - mu_d * mu_d, 1e-6)
    var_g = np.maximum(cv2.boxFilter(yg_n * yg_n, cv2.CV_32F, k) - mu_g * mu_g, 1e-6)
    cov = cv2.boxFilter(yd_n * yg_n, cv2.CV_32F, k) - mu_d * mu_g
    zncc = cov / np.sqrt(var_d * var_g)

    # Only flag structural change where GT actually has strong texture (std_g > 0.05) AND ZNCC is very negative (< -0.15)
    # (Flat floors have low std_g and naturally noisy ZNCC — NEVER mask out flat floors!)
    std_g = np.sqrt(var_g)
    changed = (std_g > 0.055) & (zncc < -0.10)
    changed_u8 = cv2.dilate(changed.astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1)
    not_changed = 1.0 - 0.90 * changed_u8.astype(np.float32)

    mask = valid_fov * not_self_lit * not_changed
    mask = cv2.GaussianBlur(mask, (7, 7), 1.5)
    mask = np.clip(mask, 0.0, 1.0)
    return mask, float(mask.mean())


def save_u8_png(path: str, img_f32: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    u8 = np.clip(img_f32 + 0.5, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(u8).save(path)


def discover_pairs() -> List[Tuple[str, str, str]]:
    pairs = []
    for sub in ["", "office_02"]:
        base = os.path.join(SRC_ROOT, sub) if sub else SRC_ROOT
        for d_off in sorted(glob.glob(os.path.join(base, "*_off"))):
            d_on = d_off[:-4] + "_on"
            if os.path.isdir(d_on):
                tag = (sub + "/" if sub else "") + os.path.basename(d_off)[:-4]
                pairs.append((tag, d_off, d_on))
    return pairs


def main():
    t_start = time.time()
    os.makedirs(OUT_ROOT, exist_ok=True)
    pairs = discover_pairs()
    if not pairs:
        raise SystemExit(f"No *_off / *_on pairs in {SRC_ROOT}. Set MULTINEX_DATA_ROOT.")
    print(f"[Discover] Found {len(pairs)} takes ({len(pairs) * 4} camera pairs)")

    # Calibration accumulators (from TRAIN takes only to avoid any leakage!)
    y_knots = np.array([4.0, 8.0, 12.0, 18.0, 25.0, 35.0, 50.0, 75.0, 110.0], dtype=np.float32)
    y_edges = np.array([0.0, 6.0, 10.0, 15.0, 21.5, 30.0, 42.5, 62.5, 92.5, 160.0], dtype=np.float32)
    nb = len(y_knots)

    # Per-bin sums for noise std, color cast R/G, B/G, and WDR tone curve
    acc_ny2 = np.zeros(nb, dtype=np.float64)
    acc_ncb2 = np.zeros(nb, dtype=np.float64)
    acc_ncr2 = np.zeros(nb, dtype=np.float64)
    acc_ncnt = np.zeros(nb, dtype=np.float64)

    acc_r = np.zeros(nb, dtype=np.float64)
    acc_g = np.zeros(nb, dtype=np.float64)
    acc_b = np.zeros(nb, dtype=np.float64)
    acc_ccnt = np.zeros(nb, dtype=np.float64)

    # WDR tone bins on Y_gt: [0..255] in 16 bins
    wdr_edges = np.linspace(0.0, 240.0, 17)
    wdr_d_sum = np.zeros(16, dtype=np.float64)
    wdr_g_sum = np.zeros(16, dtype=np.float64)
    wdr_cnt = np.zeros(16, dtype=np.float64)

    # Real 192x192 noise bank buckets (train takes only)
    bank_buckets: Dict[str, List[np.ndarray]] = {"dark": [], "mid": [], "bright": []}
    rng = np.random.default_rng(20261214)

    manifest_rows = []
    qa_panels = []

    for tag, d_off, d_on in pairs:
        split = "val" if tag in VAL_TAKES else "train"
        clean_tag = tag.replace("/", "__")
        meta = json.load(open(os.path.join(d_off, "video0.json")))
        w, h = meta["format"]["width"], meta["format"]["height"]

        for c in range(4):
            pair_id = f"{clean_tag}_v{c}"
            p_off = os.path.join(d_off, f"video{c}.yuyv")
            p_on = os.path.join(d_on, f"video{c}.yuyv")

            dark_burst = load_yuyv_burst_960(p_off, w, h, max_frames=64)  # (64, 540, 960, 3)
            on_burst = load_yuyv_burst_960(p_on, w, h, max_frames=64)

            dark_64 = dark_burst.mean(axis=0)
            gt_64 = on_burst.mean(axis=0)

            # Subpixel ECC alignment
            warp, shift_px, rot_deg, ncc_b, ncc_a = ecc_align_dark_to_gt(dark_64, gt_64)
            dark_64_al = apply_ecc_warp(dark_64, warp)
            mask, mask_mean = build_change_mask(dark_64_al, gt_64)

            # Save GT & mask & multi-frame averages & 8 single frames
            save_u8_png(os.path.join(OUT_ROOT, split, "gt", f"{pair_id}.png"), gt_64)
            save_u8_png(os.path.join(OUT_ROOT, split, "mask", f"{pair_id}.png"), mask * 255.0)
            save_u8_png(os.path.join(OUT_ROOT, split, "dark_mfnr", f"{pair_id}_64f.png"), dark_64_al)
            save_u8_png(
                os.path.join(OUT_ROOT, split, "dark_mfnr", f"{pair_id}_8f.png"),
                apply_ecc_warp(dark_burst[:8].mean(axis=0), warp),
            )
            save_u8_png(
                os.path.join(OUT_ROOT, split, "dark_mfnr", f"{pair_id}_4f.png"),
                apply_ecc_warp(dark_burst[:4].mean(axis=0), warp),
            )
            for fk in SINGLE_FRAME_INDICES:
                if fk < len(dark_burst):
                    save_u8_png(
                        os.path.join(OUT_ROOT, split, "dark_1f", f"{pair_id}_f{fk:02d}.png"),
                        apply_ecc_warp(dark_burst[fk], warp),
                    )

            y_d64, _, _ = rgb_to_ycbcr(dark_64_al)
            y_g64, _, _ = rgb_to_ycbcr(gt_64)

            # Extract Lijing ISP physical calibration strictly from TRAIN split
            if split == "train":
                # 1. Per-bin temporal noise std (using 8 spaced frames, unbiased * sqrt(64/63))
                scale_ub = np.sqrt(64.0 / 63.0)
                y_clean = y_d64
                valid_px = mask > 0.7
                for fk in SINGLE_FRAME_INDICES[:4]:
                    res = (dark_burst[fk] - dark_64) * scale_ub  # unwarped pure sensor residual!
                    ry, rcb, rcr = rgb_to_ycbcr(res)
                    for b in range(nb):
                        m = valid_px & (y_clean >= y_edges[b]) & (y_clean < y_edges[b + 1])
                        cnt = int(m.sum())
                        if cnt > 200:
                            acc_ny2[b] += float((ry[m] ** 2).sum())
                            acc_ncb2[b] += float((rcb[m] ** 2).sum())
                            acc_ncr2[b] += float((rcr[m] ** 2).sum())
                            acc_ncnt[b] += cnt

                # 2. Per-bin empirical dark color cast (ratio relative to neutral GT pixels!)
                # Select near-neutral GT pixels (|R-G|<8 & |B-G|<8) so scene color doesn't bias camera AWB estimate!
                neutral_gt = (
                    valid_px
                    & (np.abs(gt_64[..., 0] - gt_64[..., 1]) < 10.0)
                    & (np.abs(gt_64[..., 2] - gt_64[..., 1]) < 10.0)
                    & (y_g64 > 25.0)
                )
                for b in range(nb):
                    m = neutral_gt & (y_d64 >= y_edges[b]) & (y_d64 < y_edges[b + 1])
                    cnt = int(m.sum())
                    if cnt > 100:
                        acc_r[b] += float(dark_64_al[..., 0][m].sum())
                        acc_g[b] += float(dark_64_al[..., 1][m].sum())
                        acc_b[b] += float(dark_64_al[..., 2][m].sum())
                        acc_ccnt[b] += cnt

                # 3. WDR tone compression curve Y_dark vs Y_gt
                for wb in range(16):
                    m = valid_px & (y_g64 >= wdr_edges[wb]) & (y_g64 < wdr_edges[wb + 1])
                    cnt = int(m.sum())
                    if cnt > 200:
                        wdr_d_sum[wb] += float(y_d64[m].sum())
                        wdr_g_sum[wb] += float(y_g64[m].sum())
                        wdr_cnt[wb] += cnt

                # 4. Sample 192x192 real residual noise patches for noise bank
                y_mean_unw = 0.299 * dark_64[..., 0] + 0.587 * dark_64[..., 1] + 0.114 * dark_64[..., 2]
                for fk in SINGLE_FRAME_INDICES[:4]:
                    res = ((dark_burst[fk] - dark_64) * scale_ub).astype(np.float16)
                    for _ in range(3):
                        y0 = int(rng.integers(24, TARGET_H - 192 - 24))
                        x0 = int(rng.integers(24, TARGET_W - 192 - 24))
                        py = float(y_mean_unw[y0 : y0 + 192, x0 : x0 + 192].mean())
                        bkey = "dark" if py < 25.0 else ("mid" if py < 50.0 else "bright")
                        if len(bank_buckets[bkey]) < 320:
                            bank_buckets[bkey].append(res[y0 : y0 + 192, x0 : x0 + 192])

            manifest_rows.append({
                "pair_id": pair_id,
                "take": tag,
                "cam": c,
                "split": split,
                "y_dark_mean": round(float(y_d64.mean()), 2),
                "y_dark_p10": round(float(np.percentile(y_d64, 10)), 2),
                "y_gt_mean": round(float(y_g64.mean()), 2),
                "shift_px": round(shift_px, 3),
                "rot_deg": round(rot_deg, 3),
                "ncc_before": round(ncc_b, 4),
                "ncc_after": round(ncc_a, 4),
                "mask_valid_mean": round(mask_mean, 4),
            })

            if split == "val" and c in (0, 1):
                # Build QA visual strip: Dark*3 | GT | Mask
                d_vis = np.clip(dark_64_al * 3.0, 0, 255).astype(np.uint8)
                g_vis = np.clip(gt_64, 0, 255).astype(np.uint8)
                m_vis = np.repeat((mask * 255.0).astype(np.uint8)[..., None], 3, axis=2)
                strip = np.concatenate(
                    [cv2.resize(d_vis, (480, 270)), cv2.resize(g_vis, (480, 270)), cv2.resize(m_vis, (480, 270))],
                    axis=1,
                )
                pil = Image.fromarray(strip)
                dr = ImageDraw.Draw(pil)
                dr.rectangle([0, 0, 560, 20], fill=(0, 0, 0))
                dr.text((5, 3), f"{pair_id} shift={shift_px:.2f}px NCC:{ncc_b:.3f}->{ncc_a:.3f} mask={mask_mean:.2f}", fill=(255, 255, 0))
                qa_panels.append(pil)

        print(f"  [{split:5s}] {tag:32s} done (4 cams)")

    # Finalize ISP calibration profile
    sig_y = np.sqrt(acc_ny2 / np.maximum(acc_ncnt, 1.0))
    sig_cb = np.sqrt(acc_ncb2 / np.maximum(acc_ncnt, 1.0))
    sig_cr = np.sqrt(acc_ncr2 / np.maximum(acc_ncnt, 1.0))

    rg_curve = acc_r / np.maximum(acc_g, 1.0)
    bg_curve = acc_b / np.maximum(acc_g, 1.0)
    # Fill any sparse high-Y bins smoothly toward 1.0
    for b in range(nb):
        if acc_ccnt[b] < 500:
            rg_curve[b] = 1.0
            bg_curve[b] = 1.0
        if acc_ncnt[b] < 500:
            sig_y[b] = sig_y[max(0, b - 1)] if b > 0 else 2.5
            sig_cb[b] = sig_cb[max(0, b - 1)] if b > 0 else 1.2
            sig_cr[b] = sig_cr[max(0, b - 1)] if b > 0 else 1.5

    wdr_y_in = (wdr_g_sum / np.maximum(wdr_cnt, 1.0)).tolist()
    wdr_y_out = (wdr_d_sum / np.maximum(wdr_cnt, 1.0)).tolist()

    profile = {
        "camera_model": "Lijing 0LC009B2-AT-V1.0 (ISX031 + MAX9295A, FOV 195deg)",
        "spec_sheet": {
            "sensor": "Sony ISX031 (1/2.42 inch, 3.0um, 1920x1536 effective -> 1920x1080@30fps)",
            "isp": "On-chip ISX031 ISP (16Mbit SPI NOR flash, I2C 0x34)",
            "dynamic_range_db": 120.0,
            "min_illumination_lux": 0.8,
            "output_format": "YUV422 8-bit Full-Range (V4L2 YUYV/UYVY colorspace=8)",
            "lens": "2G4P+IR, F/2.0, EFL=1.51mm, IR-Cut 650+/-10nm",
            "fov_deg": {"horizontal": 195.0, "vertical": 112.0},
            "mtf_60lpmm": {"center_pct": 60.0, "field_0p7_pct": 40.0},
            "lens_shading_0p7f_max_diff_pct": 10.0,
        },
        "measured_calibration_960x540_inter_area": {
            "y_knots": [float(x) for x in y_knots],
            "noise_std_Y": [round(float(x), 4) for x in sig_y],
            "noise_std_Cb": [round(float(x), 4) for x in sig_cb],
            "noise_std_Cr": [round(float(x), 4) for x in sig_cr],
            "neutral_awb_RG": [round(float(x), 4) for x in rg_curve],
            "neutral_awb_BG": [round(float(x), 4) for x in bg_curve],
            "noise_bin_counts": [int(x) for x in acc_ncnt],
            "awb_bin_counts": [int(x) for x in acc_ccnt],
            "wdr_tone_gt_Y": [round(float(x), 2) for x in wdr_y_in],
            "wdr_tone_dark_Y": [round(float(x), 2) for x in wdr_y_out],
        },
    }
    prof_path = os.path.join(OUT_ROOT, "lijing_0lc009b2_isp_profile.json")
    with open(prof_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)

    # Save noise bank (ensure every bucket is non-empty by falling back to dark/mid if bright is sparse)
    for k in ("mid", "bright"):
        if len(bank_buckets[k]) == 0:
            bank_buckets[k] = bank_buckets["dark"][:64]
    bank_path = os.path.join(OUT_ROOT, "lijing_0lc009b2_noise_bank.npz")
    np.savez_compressed(
        bank_path,
        dark=np.stack(bank_buckets["dark"], axis=0),
        mid=np.stack(bank_buckets["mid"], axis=0),
        bright=np.stack(bank_buckets["bright"], axis=0),
    )

    # Save manifest CSV
    csv_path = os.path.join(OUT_ROOT, "manifest.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(manifest_rows)

    if qa_panels:
        qa = Image.new("RGB", (qa_panels[0].width, sum(p.height for p in qa_panels)))
        yy = 0
        for p in qa_panels:
            qa.paste(p, (0, yy))
            yy += p.height
        qa.save(os.path.join(OUT_ROOT, "qa_alignment_val.jpg"), quality=92)

    print("\n================ CALIBRATION SUMMARY (Lijing 0LC009B2) ================")
    print("Y_knots :", [round(float(x), 1) for x in y_knots])
    print("sigma_Y :", [round(float(x), 3) for x in sig_y])
    print("sigma_Cb:", [round(float(x), 3) for x in sig_cb])
    print("sigma_Cr:", [round(float(x), 3) for x in sig_cr])
    print("AWB R/G :", [round(float(x), 3) for x in rg_curve])
    print("AWB B/G :", [round(float(x), 3) for x in bg_curve])
    print("Bank sizes:", {k: len(v) for k, v in bank_buckets.items()})
    print(f"[Done] Saved aligned dataset & ISP calibration to {OUT_ROOT} in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
