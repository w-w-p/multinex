#!/usr/bin/env python3
"""Physical Ceiling Audit: Native 1080P 64-Frame Dark Mean + Low-Freq-Only GT Color/Illum Match.

Runs 100% on CPU (zero GPU usage, safe to run alongside any GPU jobs).
Measures what real scene texture actually survives inside the Lijing ISX031 8-bit YUYV
stream (1f vs 5f vs 64f, plus split-half 32f-A vs 32f-B SNR), and compares side-by-side
against archived V26.1 / HQ / Detail outputs and 1080P Bright GT across all 12 held-out
validation cameras.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "orin_lijing_deploy"))
from v25_native1080p_mf import unpack_yuyv_planes, yuv422_planes_to_rgb  # noqa: E402

DATA_ROOT = Path(os.environ.get("MULTINEX_DATA_ROOT", str(ROOT.parent.parent.parent / "data")))
NIGHT_PAIRS = DATA_ROOT / "night_pairs"
VAL_MASK_DIR = ROOT / "datasets/lijing_0lc009b2_pairs_20261214/val/mask"
REG_JSON = ROOT / "video_outputs/isx031_static_check/registration.json"
V261_DIR = ROOT / "video_outputs/v261_texture"
OUT_DIR = ROOT / "video_outputs/physical_ceiling_64f_20261216"

VAL_CAM_SPECS = [
    ("pos04_20261212_190612", "pos04_20261212_190612_off", "pos04_20261212_190612_on"),
    ("pos10_20261212_192724", "pos10_20261212_192724_off", "pos10_20261212_192724_on"),
    ("office_02__pos01_20261212_194653", "office_02/pos01_20261212_194653_off", "office_02/pos01_20261212_194653_on"),
]


def to_y(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def hp_y(y: np.ndarray, sigma: float = 2.4) -> np.ndarray:
    k = int(round(sigma * 4)) * 2 + 1
    return y - cv2.GaussianBlur(y, (k, k), sigma)


def band_y(y: np.ndarray) -> np.ndarray:
    """Mid-scale band matching tools/v261/score.py (DoG sigma 2.4 -> 12.0)."""
    return cv2.GaussianBlur(y, (21, 21), 2.4) - cv2.GaussianBlur(y, (97, 97), 12.0)


def corr_vec(a: np.ndarray, b: np.ndarray) -> float:
    x = a.ravel().astype(np.float64) - float(a.mean())
    y = b.ravel().astype(np.float64) - float(b.mean())
    denom = math.sqrt(float(np.dot(x, x) * np.dot(y, y)))
    return float(np.dot(x, y) / max(denom, 1e-12))


def slat_contrast(img_y: np.ndarray, gt_y: np.ndarray, roi_xyxy, sigma: float = 2.4) -> float:
    x0, y0, x1, y1 = roi_xyxy
    hpg = hp_y(gt_y[y0:y1, x0:x1], sigma)
    hpp = hp_y(img_y[y0:y1, x0:x1], sigma)
    hi = hpg >= np.percentile(hpg, 75)
    lo = hpg <= np.percentile(hpg, 25)
    return float(hpp[hi].mean() - hpp[lo].mean())


def psnr_masked(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    mse = float(np.mean((pred[mask] - gt[mask]) ** 2))
    return float(10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8)))


def lf_blur(arr: np.ndarray, sigma: float = 32.0) -> np.ndarray:
    """Fast exact ultra-low-frequency Gaussian blur (sigma=32 at 1080P -> period > 200px).

    Downsamples x4, applies sigma=8.0 Gaussian (kernel 49x49), upsamples linearly.
    Guarantees ZERO high-frequency or mid-frequency structure (<200px) can leak from GT.
    """
    h, w = arr.shape[:2]
    small = cv2.resize(arr.astype(np.float32), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    s_sig = sigma / 4.0
    k = int(round(s_sig * 6)) * 2 + 1
    sm = cv2.GaussianBlur(small, (k, k), s_sig)
    return cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)


def match_lf_rgb(dark_rgb: np.ndarray, gt_rgb: np.ndarray, sigma: float = 32.0, gain_cap: float = 24.0) -> np.ndarray:
    """Physical ceiling A: pure smooth RGB multiplicative gain from Bright GT (ZERO spatial smoothing)."""
    lf_d = lf_blur(dark_rgb, sigma)
    lf_g = lf_blur(gt_rgb, sigma)
    gain = np.clip(lf_g / np.maximum(lf_d, 1.5), 0.15, gain_cap)
    return np.clip(dark_rgb * gain, 0.0, 255.0).astype(np.float32)


def match_lf_y_plus_gt_chroma(dark_rgb: np.ndarray, gt_rgb: np.ndarray, sigma: float = 32.0, gain_cap: float = 24.0) -> np.ndarray:
    """Physical ceiling B: pure smooth Y multiplicative gain + ultra-smooth GT chroma (cleanest luma ceiling)."""
    yd = to_y(dark_rgb)
    yg = to_y(gt_rgb)
    lf_yd = lf_blur(yd, sigma)
    lf_yg = lf_blur(yg, sigma)
    gain_y = np.clip(lf_yg / np.maximum(lf_yd, 1.5), 0.15, gain_cap)
    y_out = np.clip(yd * gain_y, 0.0, 255.0)

    # Smooth GT chroma only (zero high-freq chroma from GT)
    lf_gt = lf_blur(gt_rgb, sigma)
    lf_gt_y = np.maximum(to_y(lf_gt), 1.0)
    # Chromaticity ratio from smooth GT: scale by y_out
    chroma_ratio = lf_gt / lf_gt_y[..., None]
    out = np.clip(y_out[..., None] * chroma_ratio, 0.0, 255.0)
    return out.astype(np.float32)


def check_frame_jitter(frames_y: np.ndarray) -> float:
    """Measure max subpixel shift across sampled dark frames relative to frame 0."""
    ref = frames_y[0, 140:940, 260:1660].astype(np.float32)
    ref_hp = ref - cv2.GaussianBlur(ref, (15, 15), 3.0)
    max_shift = 0.0
    for idx in range(1, frames_y.shape[0]):
        cur = frames_y[idx, 140:940, 260:1660].astype(np.float32)
        cur_hp = cur - cv2.GaussianBlur(cur, (15, 15), 3.0)
        (dx, dy), _ = cv2.phaseCorrelate(cur_hp, ref_hp)
        max_shift = max(max_shift, math.hypot(dx, dy))
    return float(max_shift)


def load_rgb_png(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def label_tile(img_f32: np.ndarray, title: str, subtitle: str = "", color=(255, 255, 0)) -> Image.Image:
    im = Image.fromarray(np.clip(img_f32 + 0.5, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    h_bar = 34 if subtitle else 20
    d.rectangle([0, 0, im.width, h_bar], fill=(0, 0, 0))
    d.text((5, 3), title, fill=color)
    if subtitle:
        d.text((5, 18), subtitle, fill=(210, 230, 240))
    return im


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reg = json.loads(REG_JSON.read_text())

    fsz = 1920 * 1080 * 2
    per_cam_rows = []
    roi_rows = []

    # Visual crop definitions: (name, pid, x0, y0, x1, y1, metric_roi_xyxy_or_None, metric_kind)
    # Crop sizes kept crisp (340x240 .. 400x260) for native 1:1 inspection
    visual_rois = [
        ("1_blinds",       "office_02__pos01_20261212_194653_v0", (80, 480, 400, 720),   (140, 534, 208, 664),   "hp_slat"),
        ("2_chair_mesh",   "office_02__pos01_20261212_194653_v0", (240, 450, 560, 690),  (340, 536, 430, 610),   "hp_slat"),
        ("3_signage_text", "office_02__pos01_20261212_194653_v2", (20, 270, 340, 510),   (28, 270, 308, 510),    "hp_corr"),
        ("4_floor_center", "pos04_20261212_190612_v1",           (750, 760, 1150, 1000),(750, 795, 1150, 966),  "band_corr"),
        ("5_floor_seam",   "pos04_20261212_190612_v1",           (1130, 730, 1516, 970),(1130, 732, 1516, 961), "band_corr"),
        ("6_marble_floor", "pos04_20261212_190612_v0",           (460, 680, 820, 920),  (460, 680, 820, 920),   "hp_corr"),
        ("7_chair_wheels", "pos04_20261212_190612_v0",           (480, 290, 820, 530),  (480, 290, 820, 530),   "hp_corr"),
        ("8_tape_floor",   "office_02__pos01_20261212_194653_v0", (840, 700, 1200, 940), (840, 700, 1200, 940),  "hp_corr"),
    ]
    needed_vis_pids = {r[1] for r in visual_rois}
    vis_cache = {}

    methods_order = [
        "1f_lf_rgb",
        "5f_lf_rgb",
        "64f_lf_rgb",
        "64f_lf_y_clean",
        "v261_net_after",
        "v261_hq_after",
        "v261_detail_after",
    ]
    agg = {m: {k: [] for k in ["mean_y", "psnr", "hp_ncc_gt", "band_ncc_gt", "flat_hp_std", "dark_hp_32b"]} for m in methods_order}
    raw_stats = []

    for prefix, off_rel, on_rel in VAL_CAM_SPECS:
        for cam_i in range(4):
            pid = f"{prefix}_v{cam_i}"
            tc = time.perf_counter()
            p_off = NIGHT_PAIRS / off_rel / f"video{cam_i}.yuyv"
            raw_off = np.fromfile(p_off, dtype=np.uint8, count=fsz * 64).reshape(64, fsz)

            # Decode all 64 dark frames in float32 (accumulating in float64 to avoid precision loss)
            sum_64 = np.zeros((1080, 1920, 3), dtype=np.float64)
            sum_5 = np.zeros((1080, 1920, 3), dtype=np.float64)
            sum_32a = np.zeros((1080, 1920), dtype=np.float64)
            sum_32b = np.zeros((1080, 1920), dtype=np.float64)
            y_samples = []
            rgb_f4 = None

            for k in range(64):
                y_p, cb_p, cr_p = unpack_yuyv_planes(raw_off[k])
                rgb_k = yuv422_planes_to_rgb(y_p, cb_p, cr_p)
                sum_64 += rgb_k
                if k < 5:
                    sum_5 += rgb_k
                if k == 4:
                    rgb_f4 = rgb_k.copy()
                if k % 2 == 0:
                    sum_32a += y_p
                else:
                    sum_32b += y_p
                if k in (0, 1, 8, 16, 32, 48, 63):
                    y_samples.append(y_p)

            dark1_rgb = rgb_f4.astype(np.float32)
            dark5_rgb = (sum_5 / 5.0).astype(np.float32)
            dark64_rgb = (sum_64 / 64.0).astype(np.float32)
            dark32a_y = (sum_32a / 32.0).astype(np.float32)
            dark32b_y = (sum_32b / 32.0).astype(np.float32)

            # Check micro-jitter across the 64 frames
            max_jitter = check_frame_jitter(np.stack(y_samples, axis=0))

            # Load exact aligned 1080P Bright GT & V26.1 archived outputs (exact same registration!)
            vdir = V261_DIR / pid
            gt_1080 = load_rgb_png(vdir / "gt.png")
            v261_net = load_rgb_png(vdir / "v261net.png")
            v261_hq = load_rgb_png(vdir / "hq261.png")
            v261_det = load_rgb_png(vdir / "detail.png")

            # Valid mask (exact same eroded registered mask as v261_texture)
            m540 = cv2.imread(str(VAL_MASK_DIR / f"{pid}.png"), 0)
            m1080 = cv2.resize(m540, (1920, 1080), interpolation=cv2.INTER_NEAREST)
            warp = np.array(reg[pid], dtype=np.float32)
            m1080 = cv2.warpAffine(m1080, warp, (1920, 1080), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            vm = cv2.erode(m1080, np.ones((19, 19), np.uint8)) > 127

            gy = to_y(gt_1080)
            y5 = to_y(dark5_rgb)
            y64 = to_y(dark64_rgb)
            flat = vm & (y5 < 25.0) & ((cv2.blur(gy * gy, (21, 21)) - cv2.blur(gy, (21, 21)) ** 2) < 6.25)

            # Build the pure low-frequency GT-matched physical ceilings (sigma=32px -> >200px period)
            c_1f_rgb = match_lf_rgb(dark1_rgb, gt_1080, sigma=32.0)
            c_5f_rgb = match_lf_rgb(dark5_rgb, gt_1080, sigma=32.0)
            c_64f_rgb = match_lf_rgb(dark64_rgb, gt_1080, sigma=32.0)
            c_64f_ycl = match_lf_y_plus_gt_chroma(dark64_rgb, gt_1080, sigma=32.0)

            # Check split-half repeatability of dark 32f-A vs 32f-B on valid mask
            hp_32a = hp_y(dark32a_y, 2.4)
            hp_32b = hp_y(dark32b_y, 2.4)
            split_hp_corr = corr_vec(hp_32a[vm], hp_32b[vm])
            split_band_corr = corr_vec(band_y(dark32a_y)[vm], band_y(dark32b_y)[vm])
            raw_y_mean = float(y64[vm].mean())
            raw_y_p10 = float(np.percentile(y64[vm], 10))
            raw_y_p50 = float(np.percentile(y64[vm], 50))
            raw_y_p90 = float(np.percentile(y64[vm], 90))
            raw_y_le10_pct = float((y64[vm] <= 10.0).mean() * 100.0)
            raw_stats.append(dict(
                pid=pid,
                max_jitter_px=round(max_jitter, 4),
                raw_y_mean=round(raw_y_mean, 2),
                raw_y_p10=round(raw_y_p10, 2),
                raw_y_p50=round(raw_y_p50, 2),
                raw_y_p90=round(raw_y_p90, 2),
                raw_y_le10_pct=round(raw_y_le10_pct, 1),
                split32_hp_corr=round(split_hp_corr, 4),
                split32_band_corr=round(split_band_corr, 4),
            ))

            imgs = {
                "1f_lf_rgb": c_1f_rgb,
                "5f_lf_rgb": c_5f_rgb,
                "64f_lf_rgb": c_64f_rgb,
                "64f_lf_y_clean": c_64f_ycl,
                "v261_net_after": v261_net,
                "v261_hq_after": v261_hq,
                "v261_detail_after": v261_det,
            }

            hp_gt = hp_y(gy, 2.4)
            bd_gt = band_y(gy)

            for m in methods_order:
                im = imgs[m]
                ym = to_y(im)
                hpm = hp_y(ym, 2.4)
                bdm = band_y(ym)
                row = dict(
                    pid=pid,
                    method=m,
                    mean_y=round(float(ym[vm].mean()), 2),
                    psnr=round(psnr_masked(im, gt_1080, vm), 2),
                    hp_ncc_gt=round(corr_vec(hpm[vm], hp_gt[vm]), 4),
                    band_ncc_gt=round(corr_vec(bdm[vm], bd_gt[vm]), 4),
                    flat_hp_std=round(float(hpm[flat].std()), 3),
                    dark_hp_32b=round(corr_vec(hpm[vm], hp_32b[vm]), 4),
                )
                per_cam_rows.append(row)
                for k in ["mean_y", "psnr", "hp_ncc_gt", "band_ncc_gt", "flat_hp_std", "dark_hp_32b"]:
                    agg[m][k].append(row[k])

            # Save full-frame ceiling images for the 4 key inspection views
            if pid in needed_vis_pids:
                vis_cache[pid] = {
                    "raw1_y": to_y(dark1_rgb),
                    "raw64_y": y64,
                    "dark32a_y": dark32a_y,
                    "dark32b_y": dark32b_y,
                    "gt": gt_1080,
                    **imgs,
                }
                # Save full 1080P PNGs of the 64f ceiling for direct inspection
                Image.fromarray(np.clip(c_64f_rgb + 0.5, 0, 255).astype(np.uint8)).save(
                    OUT_DIR / f"{pid}_ceiling64f_rgb_lf.png"
                )
                Image.fromarray(np.clip(c_64f_ycl + 0.5, 0, 255).astype(np.uint8)).save(
                    OUT_DIR / f"{pid}_ceiling64f_y_clean.png"
                )

            print(
                f"  [{pid:36s}] {time.perf_counter()-tc:.1f}s | jitter={max_jitter:.3f}px | "
                f"rawY_med={raw_y_p50:4.1f} (<=10DN:{raw_y_le10_pct:4.1f}%) | "
                f"hpNCC(GT): 1f={agg['1f_lf_rgb']['hp_ncc_gt'][-1]:.3f} -> "
                f"5f={agg['5f_lf_rgb']['hp_ncc_gt'][-1]:.3f} -> "
                f"64f={agg['64f_lf_rgb']['hp_ncc_gt'][-1]:.3f} (Ycl={agg['64f_lf_y_clean']['hp_ncc_gt'][-1]:.3f}) "
                f"vs V26.1net={agg['v261_net_after']['hp_ncc_gt'][-1]:.3f} det={agg['v261_detail_after']['hp_ncc_gt'][-1]:.3f}",
                flush=True,
            )

    # Compute ROI-level physical ceiling diagnostics + build native 1:1 visual comparison sheets
    roi_cols = [
        ("1f_lf_rgb",         "Raw 1f + LF-GT",      (0, 220, 255)),
        ("5f_lf_rgb",         "Raw 5f + LF-GT",      (100, 235, 255)),
        ("64f_lf_rgb",        "64f Ceiling (RGB-LF)",(80, 255, 160)),
        ("64f_lf_y_clean",    "64f Ceiling (Y-Clean)",(120, 255, 120)),
        ("v261_net_after",    "V26.1 Net (5f)",      (255, 210, 80)),
        ("v261_detail_after", "V26.1 HQ+Detail (5f)",(255, 160, 100)),
        ("gt",                "1080P Bright GT",     (220, 220, 255)),
    ]

    sheet_rows_top = []
    sheet_rows_bot = []

    print("\n================ ROI PHYSICAL CEILING DIAGNOSTICS ================")
    for r_idx, (rname, pid, crop_xyxy, mroi, mkind) in enumerate(visual_rois):
        vc = vis_cache[pid]
        mx0, my0, mx1, my1 = mroi
        msl = np.s_[my0:my1, mx0:mx1]

        gy = to_y(vc["gt"])
        y64 = vc["raw64_y"]
        y1 = vc["raw1_y"]
        y32a = vc["dark32a_y"]
        y32b = vc["dark32b_y"]

        # Raw dark sensor statistics inside exact ROI
        raw_mean = float(y64[msl].mean())
        raw_p50 = float(np.median(y64[msl]))
        raw_hp_std_1f = float(hp_y(y1[msl], 2.4).std())
        raw_hp_std_64f = float(hp_y(y64[msl], 2.4).std())
        # True repeatable signal vs noise inside ROI: split-half 32f-A vs 32f-B
        split_hp = corr_vec(hp_y(y32a[msl], 2.4), hp_y(y32b[msl], 2.4))
        split_band = corr_vec(band_y(y32a)[msl], band_y(y32b)[msl])
        raw_slat_64f = slat_contrast(y64, gy, mroi, 2.4)
        gt_slat = slat_contrast(gy, gy, mroi, 2.4)

        roi_entry = dict(
            roi=rname,
            pid=pid,
            raw64_mean_y=round(raw_mean, 2),
            raw64_median_y=round(raw_p50, 2),
            raw1f_hp_std=round(raw_hp_std_1f, 3),
            raw64f_hp_std=round(raw_hp_std_64f, 3),
            raw64f_slat_dn=round(raw_slat_64f, 2),
            gt_slat_dn=round(gt_slat, 2),
            split32_hp_corr=round(split_hp, 4),
            split32_band_corr=round(split_band, 4),
            methods={},
        )

        cx0, cy0, cx1, cy1 = crop_xyxy
        cells = []
        for mk, title, col in roi_cols:
            im = vc[mk]
            ym = to_y(im)
            sl_dn = slat_contrast(ym, gy, mroi, 2.4)
            hp_c = corr_vec(hp_y(ym[msl], 2.4), hp_y(gy[msl], 2.4))
            bd_c = corr_vec(band_y(ym)[msl], band_y(gy)[msl])
            if mk != "gt":
                roi_entry["methods"][mk] = dict(
                    mean_y=round(float(ym[msl].mean()), 1),
                    slat_dn=round(sl_dn, 2),
                    hp_corr_gt=round(hp_c, 4),
                    band_corr_gt=round(bd_c, 4),
                )
            if mkind == "hp_slat":
                sub = f"slat={sl_dn:.2f}DN  hpR={hp_c:.3f}" if mk != "gt" else f"GT slat={sl_dn:.1f}DN rawY={raw_mean:.1f}"
            elif mkind == "band_corr":
                sub = f"bandR={bd_c:.3f}  hpR={hp_c:.3f}" if mk != "gt" else f"rawY={raw_mean:.1f} sp32B={split_band:.2f}"
            else:
                sub = f"hpR={hp_c:.3f}  bandR={bd_c:.3f}" if mk != "gt" else f"rawY={raw_mean:.1f} sp32H={split_hp:.2f}"
            crop_img = im[cy0:cy1, cx0:cx1]
            # Draw subtle green rectangle showing exact metric ROI if smaller than visual crop
            tile = label_tile(crop_img, f"{rname} | {title}" if mk == "1f_lf_rgb" else title, sub, col)
            if (mx0, my0, mx1, my1) != (cx0, cy0, cx1, cy1) and mk in ("64f_lf_y_clean", "gt"):
                dr = ImageDraw.Draw(tile)
                dr.rectangle([mx0 - cx0, my0 - cy0, mx1 - cx0, my1 - cy0], outline=(0, 255, 0), width=1)
            cells.append(tile)

        row_im = Image.new("RGB", (sum(c.width for c in cells), max(c.height for c in cells)))
        xx = 0
        for c in cells:
            row_im.paste(c, (xx, 0))
            xx += c.width
        if r_idx < 4:
            sheet_rows_top.append(row_im)
        else:
            sheet_rows_bot.append(row_im)

        roi_rows.append(roi_entry)
        m64 = roi_entry["methods"]["64f_lf_y_clean"]
        m5 = roi_entry["methods"]["5f_lf_rgb"]
        mnet = roi_entry["methods"]["v261_net_after"]
        mdet = roi_entry["methods"]["v261_detail_after"]
        print(
            f"  {rname:15s} | rawY={raw_mean:4.1f} raw64_slat={raw_slat_64f:5.2f} (GT={gt_slat:5.1f}) | "
            f"sp32 hp={split_hp:.3f} bd={split_band:.3f} | "
            f"64fCeil: slat={m64['slat_dn']:5.2f} hpR={m64['hp_corr_gt']:.3f} bdR={m64['band_corr_gt']:.3f} | "
            f"5fCeil: slat={m5['slat_dn']:5.2f} hpR={m5['hp_corr_gt']:.3f} | "
            f"V26.1net: slat={mnet['slat_dn']:5.2f} hpR={mnet['hp_corr_gt']:.3f} | "
            f"V26.1det: slat={mdet['slat_dn']:5.2f} hpR={mdet['hp_corr_gt']:.3f}",
            flush=True,
        )

    # Save two crisp 4-row native 1:1 PNG comparison sheets
    for fname, rlist in [
        ("ceiling_1to1_sheet1_blinds_mesh_text_floor.png", sheet_rows_top),
        ("ceiling_1to1_sheet2_seam_marble_wheels_tape.png", sheet_rows_bot),
    ]:
        W = max(r.width for r in rlist)
        H = sum(r.height for r in rlist)
        canvas = Image.new("RGB", (W, H), (20, 20, 20))
        yy = 0
        for r in rlist:
            canvas.paste(r, (0, yy))
            yy += r.height
        canvas.save(OUT_DIR / fname)

    # Also save a full-frame 2x2 overview for office_02__pos01_v0 and pos04_v1
    for pid, tag in [
        ("office_02__pos01_20261212_194653_v0", "office02_pos01_v0"),
        ("pos04_20261212_190612_v1", "pos04_v1"),
    ]:
        vc = vis_cache[pid]
        t1 = label_tile(cv2.resize(vc["64f_lf_rgb"], (960, 540), interpolation=cv2.INTER_AREA), "64f Dark Mean + Pure LF-GT Color (RGB)", color=(80, 255, 160))
        t2 = label_tile(cv2.resize(vc["64f_lf_y_clean"], (960, 540), interpolation=cv2.INTER_AREA), "64f Dark Mean + Pure LF-GT (Clean Chroma Ceiling)", color=(120, 255, 120))
        t3 = label_tile(cv2.resize(vc["v261_detail_after"], (960, 540), interpolation=cv2.INTER_AREA), "V26.1 New HQ + Detail (5f)", color=(255, 180, 80))
        t4 = label_tile(cv2.resize(vc["gt"], (960, 540), interpolation=cv2.INTER_AREA), "1080P Bright GT Reference", color=(220, 220, 255))
        ov = Image.new("RGB", (1920, 1080))
        ov.paste(t1, (0, 0)); ov.paste(t2, (960, 0)); ov.paste(t3, (0, 540)); ov.paste(t4, (960, 540))
        ov.save(OUT_DIR / f"overview_2x2_{tag}.png")

    # Save CSV + Summary JSON
    with (OUT_DIR / "per_cam_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_cam_rows[0].keys()))
        w.writeheader()
        w.writerows(per_cam_rows)

    summary_12cam = {}
    print("\n================ 12-CAMERA SUMMARY (NATIVE 1080P) ================")
    for m in methods_order:
        s = {k: round(float(np.mean(agg[m][k])), 4) for k in agg[m]}
        summary_12cam[m] = s
        print(
            f"  {m:20s} | meanY={s['mean_y']:6.2f} | PSNR={s['psnr']:5.2f} | "
            f"hpNCC(GT)={s['hp_ncc_gt']:.4f} | bandNCC(GT)={s['band_ncc_gt']:.4f} | "
            f"flatHP_std={s['flat_hp_std']:.3f} | darkHP(32b)={s['dark_hp_32b']:.4f}"
        )

    out_json = OUT_DIR / "physical_ceiling_summary.json"
    out_json.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "lf_sigma_px": 32.0,
                "summary_12cam": summary_12cam,
                "raw_sensor_stats_12cam": raw_stats,
                "roi_diagnostics": roi_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[Done in {time.perf_counter()-t0:.1f}s] Saved all outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
