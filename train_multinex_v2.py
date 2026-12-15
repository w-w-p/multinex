#!/usr/bin/env python3
"""Train MultinexV2 with calibrated AVM fisheye extreme-low-light physical degradation.

Features:
  - Uses daytime AVM fisheye frames (captured_avm_data_v1_261130) as 100% pixel-aligned GT.
  - Online calibrated degradation matching real SA8295P/SA8255P extreme-dark AVM frames:
      * 70% extreme dark (-6.5..-3.5 EV, green cast, Poisson-Gaussian noise, non-uniform mask, JPEG Q=65..92)
      * 20% medium dark (-3.5..-1.5 EV, mild noise + JPEG)
      * 10% daytime identity (-0.5..0.0 EV, prevents over-brightening well-lit frames)
  - Upgraded Loss: Charbonnier (L1) + Sobel Edge Loss + Multi-scale SSIM / Chroma Loss (+ optional VGG Perceptual).
  - Periodic visual preview on real extreme-dark AVM frames (e.g. 38623077.jpg).
"""
import argparse
import glob
import io
import json
import math
import os
import random
import sys
import time
import importlib.util

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

MNX_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("MULTINEX_DATA_ROOT", os.path.abspath(os.path.join(MNX_ROOT, "../../../data")))
_spec = importlib.util.spec_from_file_location(
    "MultinexV2_arch", os.path.join(MNX_ROOT, "basicsr/models/archs/MultinexV2_arch.py")
)
_v2_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v2_mod)
MultinexV2 = _v2_mod.MultinexV2
MultinexV23 = _v2_mod.MultinexV23
MultinexV24 = _v2_mod.MultinexV24
count_params = _v2_mod.count_params


# ---------------------------------------------------------------------------
# Calibrated AVM Low-Light Physical Degradation (sRGB -> Linear -> Noise -> JPEG)
# ---------------------------------------------------------------------------
def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)


def bayer_rggb_noise_demosaic(
    lin_rgb: np.ndarray,
    shot_k: float,
    read_sig: float,
    rng: np.random.Generator,
    use_black_level: bool = False,
) -> np.ndarray:
    """Apply 14-bit RGGB Bayer Poisson-Gaussian noise and vectorized bilinear demosaic (pure numpy).
    When use_black_level=True, follows real sensor ISP order:
      add black level (BL=1024 in 14-bit, equiv to 64 in 10-bit) -> add noise -> 14-bit quantize
      -> subtract BL (keeping signed negative residuals through demosaic) -> clip(0, 1) after demosaic.
    """
    h, w, _ = lin_rgb.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    img = lin_rgb[:h2, :w2, :]

    full_well = 15583.0
    cfa = np.empty((h2, w2), dtype=np.float32)
    cfa[0::2, 0::2] = img[0::2, 0::2, 0]  # R
    cfa[0::2, 1::2] = img[0::2, 1::2, 1]  # Gr
    cfa[1::2, 0::2] = img[1::2, 0::2, 1]  # Gb
    cfa[1::2, 1::2] = img[1::2, 1::2, 2]  # B

    sig_dn = np.clip(cfa, 0.0, 1.0) * full_well
    shot_var = np.maximum(sig_dn * shot_k, 0.0)
    noise = rng.normal(0.0, np.sqrt(shot_var + read_sig ** 2)).astype(np.float32)
    if use_black_level:
        bl = 1024.0  # 64 in 10-bit == 1024 in 14-bit
        raw_q = np.clip(np.round(sig_dn + bl + noise), 0.0, 16383.0)
        c = (raw_q - bl) / full_well  # signed linear; avoids positive-mean bias before demosaic
    else:
        c = np.clip((sig_dn + noise) / full_well, 0.0, 1.0)

    # Pad 1 pixel on all sides (reflect) for clean bilinear demosaic
    p = np.pad(c, ((1, 1), (1, 1)), mode="reflect")
    out = np.empty((h2, w2, 3), dtype=np.float32)

    # R channel
    out[0::2, 0::2, 0] = c[0::2, 0::2]
    out[0::2, 1::2, 0] = 0.5 * (p[1:-1:2, 1:-1:2] + p[1:-1:2, 3::2])
    out[1::2, 0::2, 0] = 0.5 * (p[1:-1:2, 1:-1:2] + p[3::2, 1:-1:2])
    out[1::2, 1::2, 0] = 0.25 * (p[1:-1:2, 1:-1:2] + p[1:-1:2, 3::2] + p[3::2, 1:-1:2] + p[3::2, 3::2])

    # G channel
    out[0::2, 1::2, 1] = c[0::2, 1::2]
    out[1::2, 0::2, 1] = c[1::2, 0::2]
    out[0::2, 0::2, 1] = 0.25 * (p[0:-2:2, 1:-1:2] + p[2::2, 1:-1:2] + p[1:-1:2, 0:-2:2] + p[1:-1:2, 2::2])
    out[1::2, 1::2, 1] = 0.25 * (p[1:-1:2, 2::2] + p[3::2, 2::2] + p[2::2, 1:-1:2] + p[2::2, 3::2])

    # B channel
    out[1::2, 1::2, 2] = c[1::2, 1::2]
    out[1::2, 0::2, 2] = 0.5 * (p[2::2, 0:-2:2] + p[2::2, 2::2])
    out[0::2, 1::2, 2] = 0.5 * (p[0:-2:2, 2::2] + p[2::2, 2::2])
    out[0::2, 0::2, 2] = 0.25 * (p[0:-2:2, 0:-2:2] + p[0:-2:2, 2::2] + p[2::2, 0:-2:2] + p[2::2, 2::2])

    out = np.clip(out, 0.0, 1.0)
    if h2 != h or w2 != w:
        full_out = lin_rgb.copy()
        full_out[:h2, :w2, :] = out
        return full_out
    return out


def _gauss_blur_2d(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast separable 2D Gaussian blur in float32 (pure numpy, no cv2/PIL mode limits)."""
    rad = max(1, int(round(3.0 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    # Horizontal pass
    p = np.pad(img, ((0, 0), (rad, rad)), mode="reflect")
    tmp = np.zeros_like(img, dtype=np.float32)
    for i, w in enumerate(k):
        tmp += w * p[:, i : i + img.shape[1]]
    # Vertical pass
    p2 = np.pad(tmp, ((rad, rad), (0, 0)), mode="reflect")
    out = np.zeros_like(img, dtype=np.float32)
    for i, w in enumerate(k):
        out += w * p2[i : i + img.shape[0], :]
    return out


def yuv_chroma_denoise(srgb_255: np.ndarray, uv_blur_sigma: float) -> np.ndarray:
    """Apply automotive ISP 4:2:0 chroma-only denoising (leaves Y luma grain untouched)."""
    h, w, _ = srgb_255.shape
    r, g, b = srgb_255[..., 0], srgb_255[..., 1], srgb_255[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.168736 * r - 0.331264 * g + 0.5 * b
    v = 0.5 * r - 0.418688 * g - 0.081312 * b

    hw, hh = max(1, w // 2), max(1, h // 2)
    u_half = np.asarray(Image.fromarray(u.astype(np.float32), mode="F").resize((hw, hh), Image.Resampling.BILINEAR), dtype=np.float32)
    v_half = np.asarray(Image.fromarray(v.astype(np.float32), mode="F").resize((hw, hh), Image.Resampling.BILINEAR), dtype=np.float32)
    u_half = _gauss_blur_2d(u_half, uv_blur_sigma)
    v_half = _gauss_blur_2d(v_half, uv_blur_sigma)
    u = np.asarray(Image.fromarray(u_half, mode="F").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    v = np.asarray(Image.fromarray(v_half, mode="F").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)

    r_out = y + 1.402 * v
    g_out = y - 0.344136 * u - 0.714136 * v
    b_out = y + 1.772 * u
    return np.clip(np.stack([r_out, g_out, b_out], axis=-1) + 0.5, 0, 255).astype(np.uint8)


def yuv422_quantize_full_range(srgb_255: np.ndarray) -> np.ndarray:
    """Exact 8-bit Full-Range BT.601 YUV 4:2:2 (YUYV/UYVY) horizontal 2x chroma subsampling + quantization.

    Matches Lijing 0LC009B2-AT-V1.0 output format (YUV422 8-bit Full-Range, colorspace=8).
    """
    h, w, _ = srgb_255.shape
    r, g, b = srgb_255[..., 0], srgb_255[..., 1], srgb_255[..., 2]
    y = np.clip(0.299 * r + 0.587 * g + 0.114 * b + 0.5, 0.0, 255.0).astype(np.uint8).astype(np.float32)
    u = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    v = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0

    # Horizontal 2x subsampling (YUV 4:2:2) + 8-bit quantization
    w2 = (w // 2) * 2
    u_sub = 0.5 * (u[:, 0:w2:2] + u[:, 1:w2:2])
    v_sub = 0.5 * (v[:, 0:w2:2] + v[:, 1:w2:2])
    u_q = np.clip(u_sub + 0.5, 0.0, 255.0).astype(np.uint8).astype(np.float32) - 128.0
    v_q = np.clip(v_sub + 0.5, 0.0, 255.0).astype(np.uint8).astype(np.float32) - 128.0

    u_full = np.repeat(u_q, 2, axis=1)
    v_full = np.repeat(v_q, 2, axis=1)
    if w2 < w:
        u_full = np.pad(u_full, ((0, 0), (0, w - w2)), mode="edge")
        v_full = np.pad(v_full, ((0, 0), (0, w - w2)), mode="edge")

    r_out = y + 1.402 * v_full
    g_out = y - 0.344136 * u_full - 0.714136 * v_full
    b_out = y + 1.772 * u_full
    return np.clip(np.stack([r_out, g_out, b_out], axis=-1) + 0.5, 0.0, 255.0).astype(np.uint8)


_LIJING_CAL_CACHE = None


def _get_lijing_isp_calibration():
    """Load Lijing 0LC009B2-AT-V1.0 measured ISP profile & real noise bank (lazy cached)."""
    global _LIJING_CAL_CACHE
    if _LIJING_CAL_CACHE is None:
        cal_dir = os.path.join(MNX_ROOT, "datasets/lijing_0lc009b2_pairs_20261214")
        prof_path = os.path.join(cal_dir, "lijing_0lc009b2_isp_profile.json")
        bank_path = os.path.join(cal_dir, "lijing_0lc009b2_noise_bank.npz")
        if os.path.isfile(prof_path):
            prof = json.load(open(prof_path, "r", encoding="utf-8"))["measured_calibration_960x540_inter_area"]
        else:
            # Conservative fallback matching initial 13-take audit before prepare_night_pairs finishes
            prof = {
                "y_knots": [4.0, 8.0, 12.0, 18.0, 25.0, 35.0, 50.0, 75.0, 110.0],
                "noise_std_Y": [2.2, 2.8, 3.1, 3.2, 3.0, 2.6, 2.2, 1.8, 1.5],
                "noise_std_Cb": [1.4, 1.6, 1.6, 1.5, 1.3, 1.1, 0.9, 0.7, 0.6],
                "noise_std_Cr": [1.6, 1.8, 1.8, 1.7, 1.5, 1.2, 1.0, 0.8, 0.6],
                "neutral_awb_RG": [1.55, 1.52, 1.48, 1.40, 1.30, 1.18, 1.08, 1.02, 1.00],
                "neutral_awb_BG": [1.62, 1.58, 1.54, 1.45, 1.35, 1.22, 1.10, 1.03, 1.00],
            }
        bank = None
        bstats = None
        if os.path.isfile(bank_path):
            data = np.load(bank_path)
            bank = {k: data[k] for k in ("dark", "mid", "bright")}
            bstats = {}
            for k, arr in bank.items():
                f32 = arr.astype(np.float32)
                r, g, b = f32[..., 0], f32[..., 1], f32[..., 2]
                y = 0.299 * r + 0.587 * g + 0.114 * b
                cb = -0.168736 * r - 0.331264 * g + 0.5 * b
                cr = 0.5 * r - 0.418688 * g - 0.081312 * b
                bstats[k] = {"Y": float(y.std()), "Cb": float(cb.std()), "Cr": float(cr.std())}
        _LIJING_CAL_CACHE = {
            "y_knots": np.array(prof["y_knots"], dtype=np.float32),
            "sig_Y": np.array(prof["noise_std_Y"], dtype=np.float32),
            "sig_Cb": np.array(prof["noise_std_Cb"], dtype=np.float32),
            "sig_Cr": np.array(prof["noise_std_Cr"], dtype=np.float32),
            "awb_RG": np.array(prof["neutral_awb_RG"], dtype=np.float32),
            "awb_BG": np.array(prof["neutral_awb_BG"], dtype=np.float32),
            "bank": bank,
            "bstats": bstats,
        }
    return _LIJING_CAL_CACHE


def synthesize_lijing_0lc009b2_lowlight(gt_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Dedicated physical ISP + optical degradation for Lijing 0LC009B2-AT-V1.0 (ISX031 + MAX9295A, FOV 195deg).

    Models exact spec-sheet + measured characteristics:
      1. 2G4P+IR F/2.0 lens radial MTF falloff (Center 60% -> 0.7F 40% @ 60lp/mm) & shading (0.7F <= 10%).
      2. ISX031 >= 120dB WDR soft-knee tone compression + 0.8 LUX dark floor (Y=4..60).
      3. Lijing NOR-flash built-in ISP dark AWB magenta/purple shift (measured R/G & B/G curves).
      4. Measured real Lijing ISX031 192x192 noise bank scaled per-pixel by Y/Cb/Cr noise curves + low-freq dark chroma clouds.
      5. Exact 8-bit Full-Range YUV 4:2:2 (YUYV/UYVY) horizontal 2x chroma subsampling & quantization.
    """
    h, w = gt_u8.shape[:2]
    mode_p = rng.random()

    # 12% daytime/well-lit preservation so bright frames remain color-true & sharp
    if mode_p < 0.12:
        if mode_p < 0.05:
            return yuv422_quantize_full_range(gt_u8.astype(np.float32))
        ev = float(rng.uniform(-0.35, 0.15))
        lin = srgb_to_linear(gt_u8.astype(np.float32) / 255.0) * (2.0 ** ev)
        return yuv422_quantize_full_range(linear_to_srgb(np.clip(lin, 0.0, 1.0)) * 255.0)

    cal = _get_lijing_isp_calibration()
    rgb = gt_u8.astype(np.float32) / 255.0
    lin = srgb_to_linear(rgb)

    # 1. Optical radial coordinates + lens shading (0.7F Y dif <= 10% + realistic fisheye illumination gradient)
    yy, xx = np.ogrid[-1.0:1.0:complex(h), -1.0:1.0:complex(w)]
    r2 = np.clip(xx * xx + yy * yy, 0.0, 2.0)

    # Mild radial MTF softness (60% center -> 40% 0.7F)
    if rng.random() < 0.75:
        blur_sig = float(rng.uniform(0.45, 0.85))
        lin_blur = cv2.GaussianBlur(lin, (3, 3), blur_sig)
        # Weight increases smoothly toward outer field
        mtf_w = np.clip((r2 - 0.15) / 1.1, 0.0, 1.0).astype(np.float32)[..., None] * float(rng.uniform(0.4, 0.85))
        lin = lin * (1.0 - mtf_w) + lin_blur * mtf_w

    # Spatial lighting non-uniformity + spec shading
    cx, cy = rng.uniform(-0.6, 0.6, size=2)
    sx, sy = rng.uniform(0.30, 0.75, size=2)
    floor = float(rng.uniform(0.28, 0.65))
    peak = float(rng.uniform(1.3, 2.4))
    shading_v = float(rng.uniform(0.08, 0.24))  # matches <=10% at 0.7F (0.49 * 0.18 = 8.8%)
    spot = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    mask = (floor + (peak - floor) * spot) * np.exp(-shading_v * r2)
    mask = np.maximum(mask, 0.30 * float(mask.mean()))

    # 2. Target dark luminance matching Lijing <0.8 LUX lab/garage/night distribution
    u_bin = rng.random()
    if u_bin < 0.35:
        y_target = float(rng.uniform(4.5, 16.0))
    elif u_bin < 0.75:
        y_target = float(rng.uniform(16.0, 32.0))
    elif u_bin < 0.93:
        y_target = float(rng.uniform(32.0, 58.0))
    else:
        y_target = float(rng.uniform(58.0, 95.0))

    base_lin = lin * mask[:, :, None]
    # 120dB WDR soft-knee highlight compression before darkening
    k_wdr = float(rng.uniform(0.15, 0.65))
    base_lin = (base_lin * (1.0 + k_wdr)) / (1.0 + k_wdr * base_lin)

    base_y_lin = float((0.299 * base_lin[..., 0] + 0.587 * base_lin[..., 1] + 0.114 * base_lin[..., 2]).mean())
    target_y_lin = float(srgb_to_linear(np.array(y_target / 255.0, dtype=np.float32)))
    lin_gain = float(np.clip(target_y_lin / max(base_y_lin, 1e-5), 1e-4, 1.0))
    signal = np.clip(base_lin * lin_gain, 0.0, 1.0)
    srgb = linear_to_srgb(signal) * 255.0

    # 3. Measured Lijing ISX031 built-in ISP dark AWB magenta/purple bias (R/G > 1, B/G > 1 in dark)
    y_px = 0.299 * srgb[..., 0] + 0.587 * srgb[..., 1] + 0.114 * srgb[..., 2]
    rg_curve = np.interp(y_px, cal["y_knots"], cal["awb_RG"]).astype(np.float32)
    bg_curve = np.interp(y_px, cal["y_knots"], cal["awb_BG"]).astype(np.float32)
    # Jitter around Lijing's measured range (covers lab R/G~1.55 and office_02 R/G~1.15, plus mild ambient shift)
    cast_strength = float(rng.uniform(0.55, 1.18))
    rg_eff = 1.0 + (rg_curve - 1.0) * cast_strength * float(rng.uniform(0.88, 1.12))
    bg_eff = 1.0 + (bg_curve - 1.0) * cast_strength * float(rng.uniform(0.88, 1.12))
    # Preserve luminance Y while shifting chromaticity (push R/B up and G slightly down so Y stays exact)
    r_s = srgb[..., 0] * np.clip(rg_eff, 0.85, 1.85)
    g_s = srgb[..., 1]
    b_s = srgb[..., 2] * np.clip(bg_eff, 0.85, 1.90)
    y_after = 0.299 * r_s + 0.587 * g_s + 0.114 * b_s
    y_scale = np.clip(y_px / np.maximum(y_after, 1e-3), 0.65, 1.25)
    srgb = np.clip(np.stack([r_s * y_scale, g_s * y_scale, b_s * y_scale], axis=-1), 0.0, 255.0)

    # 4. Real Lijing ISX031 luminance-adaptive sensor + ISP noise injection
    y_clean = 0.299 * srgb[..., 0] + 0.587 * srgb[..., 1] + 0.114 * srgb[..., 2]
    sig_y = np.interp(y_clean, cal["y_knots"], cal["sig_Y"]).astype(np.float32)
    sig_cb = np.interp(y_clean, cal["y_knots"], cal["sig_Cb"]).astype(np.float32)
    sig_cr = np.interp(y_clean, cal["y_knots"], cal["sig_Cr"]).astype(np.float32)

    # 20% of samples use reduced noise (simulating 4f/8f multi-frame temporal denoised inputs!)
    s_noise = float(rng.uniform(0.35, 0.65)) if rng.random() < 0.20 else float(rng.uniform(0.80, 1.25))

    if cal["bank"] is not None:
        bkey = "dark" if y_target < 25.0 else ("mid" if y_target < 50.0 else "bright")
        noise_tile = _sample_real_noise_tile(cal["bank"][bkey], h, w, rng)
        tr, tg, tb = noise_tile[..., 0], noise_tile[..., 1], noise_tile[..., 2]
        ty = 0.299 * tr + 0.587 * tg + 0.114 * tb
        tcb = -0.168736 * tr - 0.331264 * tg + 0.5 * tb
        tcr = 0.5 * tr - 0.418688 * tg - 0.081312 * tb
        bs = cal["bstats"][bkey]
        ny = (ty / max(bs["Y"], 1e-6)) * sig_y * s_noise
        ncb = (tcb / max(bs["Cb"], 1e-6)) * sig_cb * s_noise
        ncr = (tcr / max(bs["Cr"], 1e-6)) * sig_cr * s_noise
    else:
        ny = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32) * sig_y * s_noise
        ncb = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32) * sig_cb * s_noise
        ncr = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32) * sig_cr * s_noise

    # Mild low-frequency dark ISP chroma clouds (16..32px) so model suppresses mud blobs
    if y_target < 26.0 and rng.random() < 0.65:
        grid_div = int(rng.choice([16, 24, 32]))
        gh, gw = max(2, h // grid_div), max(2, w // grid_div)
        amp = float(rng.uniform(0.7, 2.0))
        c_cb = cv2.resize(rng.normal(0.0, amp, size=(gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        c_cr = cv2.resize(rng.normal(0.0, amp, size=(gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        dark_w = np.clip(1.0 - y_clean / 26.0, 0.0, 1.0)
        ncb = ncb + c_cb * dark_w
        ncr = ncr + c_cr * dark_w

    nr = ny + 1.402 * ncr
    ng = ny - 0.344136 * ncb - 0.714136 * ncr
    nb = ny + 1.772 * ncb
    noisy_srgb = np.clip(srgb + np.stack([nr, ng, nb], axis=-1), 0.0, 255.0)

    # 5. Exact 8-bit Full-Range YUV 4:2:2 quantization (no JPEG smear on lossless Lijing stream)
    return yuv422_quantize_full_range(noisy_srgb)


_NOISE_BANK_CACHE = None
_NOISE_BANK_STATS_CACHE = None

# Smoothed monotonic per-pixel luminance noise curves (pos01..pos04, 960x768 BILINEAR, *sqrt(8/7), BT.601 YCbCr)
# Preserves Y<20 clipping-floor peak (7.5 -> 20.0); monotonic + 3-pt smoothed for Y>=20.
_G1_KNOTS_Y = np.array([7.5, 20.0, 30.0, 40.0, 50.0, 60.0, 72.5, 90.0, 115.0], dtype=np.float32)
_G1_CURVES = {
    "g1_flat": {
        "Y":  np.array([3.3790, 5.6230, 4.1708, 3.2432, 2.5628, 2.1422, 1.9815, 1.8595, 1.4740], dtype=np.float32),
        "Cb": np.array([1.0740, 1.3040, 1.0494, 0.8946, 0.7742, 0.6850, 0.6120, 0.5342, 0.4860], dtype=np.float32),
        "Cr": np.array([1.2560, 1.7830, 1.4340, 1.1684, 0.9768, 0.8464, 0.7364, 0.6342, 0.5690], dtype=np.float32),
    },
    "g1_all": {
        "Y":  np.array([3.7630, 6.0610, 5.1090, 4.1500, 3.2606, 2.6904, 2.5123, 2.4281, 2.1710], dtype=np.float32),
        "Cb": np.array([1.0940, 1.2940, 1.1262, 0.9658, 0.8220, 0.7148, 0.6326, 0.5568, 0.5120], dtype=np.float32),
        "Cr": np.array([1.3200, 1.7960, 1.5834, 1.2968, 1.0594, 0.9000, 0.7738, 0.6692, 0.5980], dtype=np.float32),
    },
    # Calibrated against ET SA8295P full-range UYVY static burst (session_20261209_153049 g=000..019, 960x768 INTER_AREA)
    # and extreme-dark frames (g=160, session_175808 g=128): stronger Y=5..40 noise & deeper Y=2..15 tail.
    "g2_et_dark": {
        "Y":  np.array([5.3000, 6.0800, 5.2000, 3.8500, 3.5500, 3.3000, 2.8000, 2.1000, 1.5500], dtype=np.float32),
        "Cb": np.array([1.1500, 1.3200, 1.0800, 0.9200, 0.8100, 0.7000, 0.6300, 0.5400, 0.4900], dtype=np.float32),
        "Cr": np.array([1.3500, 1.7800, 1.3800, 1.1200, 0.9200, 0.8000, 0.7000, 0.6200, 0.5600], dtype=np.float32),
    },
}


def _get_real_noise_bank():
    global _NOISE_BANK_CACHE, _NOISE_BANK_STATS_CACHE
    if _NOISE_BANK_CACHE is None:
        p = os.path.join(MNX_ROOT, "datasets/avm_real_nv12_paired_20261203/isx031_real_noise_bank_pos1to4.npz")
        data = np.load(p)
        _NOISE_BANK_CACHE = {k: data[k] for k in ("dark", "mid", "bright")}
        stats = {}
        for k, arr in _NOISE_BANK_CACHE.items():
            f32 = arr.astype(np.float32)
            r, g, b = f32[..., 0], f32[..., 1], f32[..., 2]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b
            stats[k] = {"Y": float(y.std()), "Cb": float(cb.std()), "Cr": float(cr.std())}
        _NOISE_BANK_STATS_CACHE = stats
    return _NOISE_BANK_CACHE


def _get_real_noise_bank_stats():
    if _NOISE_BANK_STATS_CACHE is None:
        _get_real_noise_bank()
    return _NOISE_BANK_STATS_CACHE


def _sample_real_noise_tile(bucket_arr: np.ndarray, h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Assemble an (h, w, 3) float32 real ISX031 noise residual tile from 192x192 bank patches."""
    n, ph, pw, _ = bucket_arr.shape
    ny = (h + ph - 1) // ph
    nx = (w + pw - 1) // pw
    canvas = np.empty((ny * ph, nx * pw, 3), dtype=np.float32)
    for iy in range(ny):
        for ix in range(nx):
            idx = int(rng.integers(0, n))
            patch = bucket_arr[idx].astype(np.float32)
            if rng.random() < 0.5:
                patch = patch[:, ::-1, :]
            if rng.random() < 0.5:
                patch = patch[::-1, :, :]
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                patch = np.rot90(patch, k_rot)
            canvas[iy * ph : (iy + 1) * ph, ix * pw : (ix + 1) * pw, :] = patch
    return canvas[:h, :w, :]


def synthesize_avm_lowlight(
    gt_u8: np.ndarray,
    rng: np.random.Generator,
    v21: bool = True,
    enable_block_blend: bool = True,
    enable_dark_jpeg: bool = True,
    noise_mode: str = "old",
) -> np.ndarray:
    """Synthesize realistic extreme-dark AVM fisheye input from daytime AVM uint8 RGB.

    v21 improvements:
      - 25% daytime/near-identity preservation (10% exact identity) to prevent over-brightening daytime frames.
      - Stronger authentic green cast (R/G ~ 0.18..0.65, B/G ~ 0.15..0.60) matching real Y=5.6 RGB=[4,11,3].
      - Heavier dark sensor noise + coarse 2x2 ISP chroma grain.
      - Simulated H.265 / low-bitrate 8x8/16x16 dark macroblock banding + JPEG Q=45..88.
    """
    if noise_mode == "lijing_0lc009b2":
        return synthesize_lijing_0lc009b2_lowlight(gt_u8, rng)

    mode_p = rng.random()
    h, w = gt_u8.shape[:2]

    day_thresh = 0.25 if v21 else 0.10
    med_thresh = 0.40 if v21 else 0.30

    # Daytime / near-identity preservation
    if mode_p < day_thresh:
        if v21 and mode_p < 0.10:
            # Exact identity (with optional mild JPEG so daytime sharpness stays 1:1)
            if rng.random() < 0.5:
                buf = io.BytesIO()
                Image.fromarray(gt_u8).save(buf, format="JPEG", quality=int(rng.integers(78, 95)), subsampling=2)
                return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
            return gt_u8.copy()
        ev = rng.uniform(-0.4, 0.15) if v21 else rng.uniform(-0.5, 0.0)
        rgb = gt_u8.astype(np.float32) / 255.0
        lin = srgb_to_linear(rgb) * (2.0 ** ev)
        out = (linear_to_srgb(lin) * 255.0 + 0.5).astype(np.uint8)
        return out

    rgb = gt_u8.astype(np.float32) / 255.0
    lin = srgb_to_linear(rgb)

    y, x = np.ogrid[-1.0:1.0:complex(h), -1.0:1.0:complex(w)]
    radius = x * x + y * y

    is_medium = mode_p < med_thresh
    if is_medium:
        ev = rng.uniform(-3.5, -1.2)
        red_gain = rng.uniform(0.80, 1.0)
        blue_gain = rng.uniform(0.80, 1.0)
        shot_k = rng.uniform(1.5, 5.0)
        read_sig = rng.uniform(2.0, 9.0)
    else:
        # Extreme dark matching real AVM garage frames (Y_mean ~ 4..18, strong green cast RGB=[4,11,3])
        ev = rng.uniform(-6.8, -3.5) if v21 else rng.uniform(-6.5, -3.5)
        red_gain = rng.uniform(0.18, 0.65) if v21 else rng.uniform(0.30, 0.85)
        blue_gain = rng.uniform(0.15, 0.60) if v21 else rng.uniform(0.25, 0.85)
        shot_k = rng.uniform(6.0, 18.0) if v21 else rng.uniform(4.0, 14.0)
        read_sig = rng.uniform(12.0, 32.0) if v21 else rng.uniform(8.0, 24.0)

    # Non-uniform spatial illumination mask (spot + fisheye vignette)
    cx, cy = rng.uniform(-0.65, 0.65, size=2)
    sx, sy = rng.uniform(0.25, 0.70, size=2)
    floor = rng.uniform(0.22, 0.58)
    peak = rng.uniform(1.5, 2.8)
    vignette = rng.uniform(0.20, 0.65)
    spot = np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
    mask = (floor + (peak - floor) * spot) * np.exp(-vignette * radius)

    if noise_mode in ("f1_bayer_uv_ab", "f1_realcurve", "real_bank", "g1_flat", "g1_all", "g2_et_dark"):
        # Fix A: Clamp spatial mask floor so darkest region is at most ~1.7 EV below frame mean (no -9 EV holes)
        mask_mean = float(mask.mean())
        mask = np.maximum(mask, 0.30 * mask_mean)
        # Sample target sRGB mean luminance Y_target aligned with real vehicle 32x32 histogram + dark garage tail
        u_bin = rng.random()
        if noise_mode == "g2_et_dark":
            # Heavier pitch-black underground garage coverage (30% in Y=2.5..14)
            if u_bin < 0.30:
                y_target = float(rng.uniform(2.5, 14.0))
            elif u_bin < 0.60:
                y_target = float(rng.uniform(14.0, 30.0))
            elif u_bin < 0.85:
                y_target = float(rng.uniform(30.0, 55.0))
            else:
                y_target = float(rng.uniform(55.0, 95.0))
        elif u_bin < 0.18:
            y_target = float(rng.uniform(7.0, 15.0))
        elif u_bin < 0.40:
            y_target = float(rng.uniform(15.0, 30.0))
        elif u_bin < 0.75:
            y_target = float(rng.uniform(30.0, 55.0))
        else:
            y_target = float(rng.uniform(55.0, 95.0))
        # Solve linear exposure gain so mean sRGB Y of (lin * mask * gain) matches y_target
        base_lin = lin * mask[:, :, None]
        base_y_lin = float((0.299 * base_lin[..., 0] + 0.587 * base_lin[..., 1] + 0.114 * base_lin[..., 2]).mean())
        target_y_lin = float(srgb_to_linear(np.array(y_target / 255.0, dtype=np.float32)))
        lin_gain = np.clip(target_y_lin / max(base_y_lin, 1e-5), 1e-4, 1.0)
        signal = base_lin * lin_gain
        # Calibrated dark green cast for f1_bayer_uv_ab (real_bank applies measured curve directly in sRGB)
        red_gain = float(rng.uniform(0.72, 0.92))
        blue_gain = float(rng.uniform(0.76, 0.95))
    else:
        signal = lin * mask[:, :, None] * (2.0 ** ev)

    if noise_mode in ("real_bank", "f1_realcurve", "g1_flat", "g1_all", "g2_et_dark"):
        # Direct real-ISX031 empirical color-cast curve (from pos01..pos04 & ET UYVY dark captures):
        # 1. Clean darkened sRGB
        srgb = linear_to_srgb(np.clip(signal, 0.0, 1.0)) * 255.0
        # 2. Apply measured ISX031 per-pixel luminance-dependent green/yellow-green cast curve:
        y_px = 0.299 * srgb[..., 0] + 0.587 * srgb[..., 1] + 0.114 * srgb[..., 2]
        if noise_mode == "g2_et_dark":
            # Extended down to Y=3 using ET UYVY measurements (session_153049 g=160 & session_175808 g=128)
            rg_curve = np.interp(y_px, [3.0, 12.0, 25.0, 45.0, 70.0, 95.0], [0.52, 0.63, 0.78, 0.88, 0.96, 1.00]).astype(np.float32)
            bg_curve = np.interp(y_px, [3.0, 12.0, 25.0, 45.0, 70.0, 95.0], [0.42, 0.56, 0.70, 0.82, 0.93, 1.00]).astype(np.float32)
            rg_jit = float(rng.uniform(0.85, 1.12))
            bg_jit = float(rng.uniform(0.78, 1.18))
            srgb[..., 0] *= np.clip(rg_curve * rg_jit, 0.35, 1.05)
            srgb[..., 2] *= np.clip(bg_curve * bg_jit, 0.30, 1.05)
        else:
            # Y=15 -> R/G=0.65, B/G=0.70; Y=40 -> R/G=0.80, B/G=0.84; Y=65 -> R/G=0.93, B/G=0.95; Y>=90 -> 1.0
            rg_curve = np.interp(y_px, [15.0, 40.0, 65.0, 95.0], [0.65, 0.80, 0.93, 1.00]).astype(np.float32)
            bg_curve = np.interp(y_px, [15.0, 40.0, 65.0, 95.0], [0.70, 0.84, 0.95, 1.00]).astype(np.float32)
            rg_jit = float(rng.uniform(0.92, 1.08))
            bg_jit = float(rng.uniform(0.92, 1.08))
            srgb[..., 0] *= np.clip(rg_curve * rg_jit, 0.45, 1.05)
            srgb[..., 2] *= np.clip(bg_curve * bg_jit, 0.50, 1.05)
        if noise_mode == "real_bank":
            # 3a. Overlay real ISX031 zero-mean ISP noise residual tile from matching luminance bucket
            bank = _get_real_noise_bank()
            bkey = "dark" if y_target < 40.0 else ("mid" if y_target < 65.0 else "bright")
            noise_tile = _sample_real_noise_tile(bank[bkey], h, w, rng)
            # Slight scale jitter s in [0.75, 1.35] (slightly stronger in extreme dark Y<20)
            s_noise = float(rng.uniform(0.90, 1.45)) if y_target < 20.0 else float(rng.uniform(0.75, 1.30))
            u8 = np.clip(srgb + noise_tile * s_noise + 0.5, 0.0, 255.0).astype(np.uint8)
        elif noise_mode in ("g1_flat", "g1_all", "g2_et_dark"):
            # 3b. Per-pixel luminance-adaptive real noise scaling in YCbCr (G1-flat / G1-all / G2-ET-dark)
            clean_srgb = np.clip(srgb, 0.0, 255.0)
            bank = _get_real_noise_bank()
            bstats = _get_real_noise_bank_stats()
            bkey = "dark" if y_target < 40.0 else ("mid" if y_target < 65.0 else "bright")
            noise_tile = _sample_real_noise_tile(bank[bkey], h, w, rng)
            tr, tg, tb = noise_tile[..., 0], noise_tile[..., 1], noise_tile[..., 2]
            ty = 0.299 * tr + 0.587 * tg + 0.114 * tb
            tcb = -0.168736 * tr - 0.331264 * tg + 0.5 * tb
            tcr = 0.5 * tr - 0.418688 * tg - 0.081312 * tb

            bs = bstats[bkey]
            curve = _G1_CURVES[noise_mode]
            y_clean = 0.299 * clean_srgb[..., 0] + 0.587 * clean_srgb[..., 1] + 0.114 * clean_srgb[..., 2]
            sig_y = np.interp(y_clean, _G1_KNOTS_Y, curve["Y"]).astype(np.float32)
            sig_cb = np.interp(y_clean, _G1_KNOTS_Y, curve["Cb"]).astype(np.float32)
            sig_cr = np.interp(y_clean, _G1_KNOTS_Y, curve["Cr"]).astype(np.float32)

            s_noise = float(rng.uniform(0.85, 1.15)) if noise_mode == "g2_et_dark" else float(rng.uniform(0.85, 1.10))
            ny = (ty / max(bs["Y"], 1e-6)) * sig_y * s_noise
            ncb = (tcb / max(bs["Cb"], 1e-6)) * sig_cb * s_noise
            ncr = (tcr / max(bs["Cr"], 1e-6)) * sig_cr * s_noise

            # In extreme-dark g2_et_dark mode, inject mild low-frequency ISP chroma clouds (30-100px)
            # so the network learns to suppress pitch-black garage mud blobs rather than amplifying them.
            if noise_mode == "g2_et_dark" and y_target < 24.0 and rng.random() < 0.70:
                grid_div = int(rng.choice([16, 24, 32]))
                gh, gw = max(2, h // grid_div), max(2, w // grid_div)
                cloud_amp = float(rng.uniform(0.8, 2.2))
                c_cb = rng.normal(0.0, cloud_amp, size=(gh, gw)).astype(np.float32)
                c_cr = rng.normal(0.0, cloud_amp, size=(gh, gw)).astype(np.float32)
                c_cb = cv2.resize(c_cb, (w, h), interpolation=cv2.INTER_LINEAR)
                c_cr = cv2.resize(c_cr, (w, h), interpolation=cv2.INTER_LINEAR)
                dark_w = np.clip(1.0 - y_clean / 24.0, 0.0, 1.0)
                ncb = ncb + c_cb * dark_w
                ncr = ncr + c_cr * dark_w

            nr = ny + 1.402 * ncr
            ng = ny - 0.344136 * ncb - 0.714136 * ncr
            nb = ny + 1.772 * ncb
            u8 = np.clip(clean_srgb + np.stack([nr, ng, nb], axis=-1) + 0.5, 0.0, 255.0).astype(np.uint8)
        else:
            # 3c. Decoupling control (f1_realcurve): measured color-cast curve + original F1 Bayer+UV noise
            signal_cast = srgb_to_linear(np.clip(srgb / 255.0, 0.0, 1.0))
            sk_b = float(rng.uniform(4.5, 7.5))
            rs_b = float(rng.uniform(54.0, 74.0))
            uv_sig = float(rng.uniform(1.5, 2.2))
            noisy_lin = bayer_rggb_noise_demosaic(
                signal_cast,
                shot_k=sk_b,
                read_sig=rs_b,
                rng=rng,
                use_black_level=True,
            )
            srgb_noisy = linear_to_srgb(noisy_lin) * 255.0
            u8 = yuv_chroma_denoise(srgb_noisy, uv_blur_sigma=uv_sig)
    else:
        # Smoothly weaken green cast in brighter regions
        shade = np.exp(-signal.max(axis=2) / 0.045)
        signal[:, :, 0] *= 1.0 - (1.0 - red_gain) * shade
        signal[:, :, 2] *= 1.0 - (1.0 - blue_gain) * shade

        # Noise injection stage
        if noise_mode in ("d1_bayer_uv", "f1_bayer_uv_ab"):
            # Calibrated to real vehicle NV12 960x768 curve: Y_std ~ 4.18/4.02/2.17/1.64, U/Y & V/Y ~ 0.15-0.17
            sk_b = float(rng.uniform(4.5, 7.5))
            rs_b = float(rng.uniform(54.0, 74.0))
            uv_sig = float(rng.uniform(1.5, 2.2))
            noisy_lin = bayer_rggb_noise_demosaic(
                signal,
                shot_k=sk_b,
                read_sig=rs_b,
                rng=rng,
                use_black_level=(noise_mode == "f1_bayer_uv_ab"),
            )
            srgb = linear_to_srgb(noisy_lin) * 255.0
            u8 = yuv_chroma_denoise(srgb, uv_blur_sigma=uv_sig)
        elif noise_mode == "d2_bayer_light":
            # Light Bayer noise control (matches 00695 mesh_corr ~0.6 but ~3x lighter Y_std than real vehicle)
            sk_b = float(rng.uniform(2.5, 5.5))
            rs_b = float(rng.uniform(4.5, 9.5))
            noisy_lin = bayer_rggb_noise_demosaic(signal, shot_k=sk_b, read_sig=rs_b, rng=rng)
            srgb = linear_to_srgb(noisy_lin)
            u8 = np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
        else:
            # Original RGB independent 14-bit Poisson-Gaussian noise + optional 2x2 coarse grain
            full_well = 15583.0
            sig_dn = np.clip(signal, 0.0, 1.0) * full_well
            shot_var = np.maximum(sig_dn * shot_k, 0.0)
            fine_noise = rng.normal(0.0, np.sqrt(shot_var + read_sig ** 2)).astype(np.float32)

            # Coarse 2x2 ISP demosaic/chroma grain (very common in automotive low-light sensors)
            if v21 and not is_medium and rng.random() < 0.7:
                coarse = rng.normal(0.0, read_sig * 0.65, size=(max(1, h // 2), max(1, w // 2), 3)).astype(np.float32)
                coarse = np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1)[:h, :w, :]
                # Green channel carries stronger dark grain in automotive ISP
                coarse[:, :, 1] *= 1.35
                fine_noise = fine_noise + coarse

            noisy_dn = sig_dn + fine_noise
            noisy_lin = np.clip(noisy_dn / full_well, 0.0, 1.0)

            srgb = linear_to_srgb(noisy_lin)
            u8 = np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # Simulated H.265 / HEVC dark macroblock quantization & deblocking smear (8x8 / 16x16 blocks)
    if enable_block_blend and v21 and not is_medium and rng.random() < 0.55:
        blk = 8 if rng.random() < 0.65 else 16
        bh, bw = h // blk, w // blk
        if bh > 0 and bw > 0:
            crop = u8[: bh * blk, : bw * blk].reshape(bh, blk, bw, blk, 3)
            blk_mean = crop.mean(axis=(1, 3), keepdims=True)
            # Stronger block quantization in darkest regions (where HEVC skips high-freq coefficients)
            dark_w = np.clip(1.0 - blk_mean.mean(axis=-1, keepdims=True) / 28.0, 0.0, 1.0) * rng.uniform(0.35, 0.75)
            blended = crop * (1.0 - dark_w) + blk_mean * dark_w
            u8[: bh * blk, : bw * blk] = np.clip(blended + 0.5, 0, 255).astype(np.uint8).reshape(bh * blk, bw * blk, 3)

    # Realistic vehicle JPEG / video codec compression
    # Always draw random numbers to keep RNG stream identical across A/B/C ablations
    p_jpeg = rng.random()
    q_jpeg = int(rng.integers(48, 88)) if v21 else int(rng.integers(65, 93))
    apply_jpeg = (p_jpeg < 0.90) and (is_medium or enable_dark_jpeg)
    if apply_jpeg:
        buf = io.BytesIO()
        Image.fromarray(u8).save(buf, format="JPEG", quality=q_jpeg, subsampling=2)
        u8 = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))

    return u8


class AVMDegradationDataset(Dataset):
    def __init__(
        self,
        img_dirs,
        crop_size=384,
        max_images=0,
        seed=42,
        enable_block_blend=True,
        enable_dark_jpeg=True,
        noise_mode="old",
    ):
        self.files = []
        for d in img_dirs:
            self.files.extend(sorted(glob.glob(os.path.join(d, "*.jpg"))))
            self.files.extend(sorted(glob.glob(os.path.join(d, "*.png"))))
        if max_images > 0 and len(self.files) > max_images:
            rng = random.Random(seed)
            self.files = rng.sample(self.files, max_images)
        self.crop_size = crop_size
        self.seed = seed
        self.epoch = 0
        self.enable_block_blend = enable_block_blend
        self.enable_dark_jpeg = enable_dark_jpeg
        self.noise_mode = noise_mode
        print(
            f"[Dataset] Loaded {len(self.files)} daytime AVM GT frames from {len(img_dirs)} dirs "
            f"| enable_block_blend={enable_block_blend} | enable_dark_jpeg={enable_dark_jpeg} | noise_mode={noise_mode}"
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed * 1000003 + self.epoch * 10007 + idx)
        gt = np.asarray(Image.open(self.files[idx]).convert("RGB"))
        h, w = gt.shape[:2]
        cs = self.crop_size

        # Match 960x768 operating scale via INTER_AREA when high-res 1920x1536 ET PNGs are mixed in
        if w > 960 or h > 768:
            scale = max(1, int(round(min(w / 960.0, h / 768.0))))
            src_cs = min(h, w, cs * scale)
            top = int(rng.integers(0, h - src_cs + 1))
            left = int(rng.integers(0, w - src_cs + 1))
            gt = gt[top : top + src_cs, left : left + src_cs]
            if src_cs != cs:
                gt = cv2.resize(gt, (cs, cs), interpolation=cv2.INTER_AREA)
        elif h > cs and w > cs:
            top = int(rng.integers(0, h - cs + 1))
            left = int(rng.integers(0, w - cs + 1))
            gt = gt[top : top + cs, left : left + cs]

        if rng.random() < 0.5:
            gt = np.ascontiguousarray(gt[:, ::-1, :])

        lq = synthesize_avm_lowlight(
            gt,
            rng,
            enable_block_blend=self.enable_block_blend,
            enable_dark_jpeg=self.enable_dark_jpeg,
            noise_mode=self.noise_mode,
        )

        t_lq = torch.from_numpy(lq.transpose(2, 0, 1).astype(np.float32) / 255.0)
        t_gt = torch.from_numpy(gt.transpose(2, 0, 1).astype(np.float32) / 255.0)
        return t_lq, t_gt


class LijingRealPairsDataset(Dataset):
    """ECC-aligned, change-masked real paired dataset from Lijing 0LC009B2 (night_pairs).

    Each item randomly samples a valid crop from one of the aligned camera pairs, mixing:
      - 75% single dark frames (8 spaced frames per pair = 8x natural sensor noise realizations)
      - 25% multi-frame temporally averaged dark frames (4f / 8f) so the model preserves sharp
        floor/object textures when input SNR is high instead of blindly smearing into mud.
    Returns (t_lq, t_gt, t_mask).
    """

    def __init__(self, split_dir: str, crop_size: int = 384, seed: int = 42, mfnr_prob: float = 0.25):
        self.split_dir = split_dir
        self.crop_size = crop_size
        self.seed = seed
        self.mfnr_prob = mfnr_prob
        self.epoch = 0

        gt_paths = sorted(glob.glob(os.path.join(split_dir, "gt", "*.png")))
        self.entries = []
        for gp in gt_paths:
            pid = os.path.splitext(os.path.basename(gp))[0]
            mp = os.path.join(split_dir, "mask", f"{pid}.png")
            f1s = sorted(glob.glob(os.path.join(split_dir, "dark_1f", f"{pid}_f*.png")))
            mfs = [
                p
                for p in [
                    os.path.join(split_dir, "dark_mfnr", f"{pid}_4f.png"),
                    os.path.join(split_dir, "dark_mfnr", f"{pid}_8f.png"),
                ]
                if os.path.isfile(p)
            ]
            if f1s:
                self.entries.append({"id": pid, "gt": gp, "mask": mp if os.path.isfile(mp) else "", "dark_1f": f1s, "dark_mfnr": mfs})
        print(f"[LijingRealPairs] Loaded {len(self.entries)} aligned real pairs from {split_dir} (mfnr_prob={mfnr_prob})")

    def __len__(self):
        return len(self.entries)

    def sample_item(self, idx: int, rng: np.random.Generator):
        e = self.entries[idx % len(self.entries)]
        gt = np.asarray(Image.open(e["gt"]).convert("RGB"))
        if e["dark_mfnr"] and rng.random() < self.mfnr_prob:
            lq_path = e["dark_mfnr"][int(rng.integers(0, len(e["dark_mfnr"])))]
        else:
            lq_path = e["dark_1f"][int(rng.integers(0, len(e["dark_1f"])))]
        lq = np.asarray(Image.open(lq_path).convert("RGB"))
        if e["mask"]:
            mask = np.asarray(Image.open(e["mask"]).convert("L"), dtype=np.float32) / 255.0
        else:
            mask = np.ones(gt.shape[:2], dtype=np.float32)

        h, w = gt.shape[:2]
        cs = min(self.crop_size, h, w)
        # Try up to 6 crops to bias away from dead black corners / masked areas
        best_crop = None
        best_score = -1.0
        for _ in range(6):
            top = int(rng.integers(0, h - cs + 1))
            left = int(rng.integers(0, w - cs + 1))
            sc = float(mask[top : top + cs, left : left + cs].mean())
            if sc > best_score:
                best_score = sc
                best_crop = (top, left)
            if sc > 0.85:
                break
        top, left = best_crop
        gt = gt[top : top + cs, left : left + cs]
        lq = lq[top : top + cs, left : left + cs]
        mask = mask[top : top + cs, left : left + cs]

        if rng.random() < 0.5:
            gt = np.ascontiguousarray(gt[:, ::-1, :])
            lq = np.ascontiguousarray(lq[:, ::-1, :])
            mask = np.ascontiguousarray(mask[:, ::-1])

        t_lq = torch.from_numpy(lq.transpose(2, 0, 1).astype(np.float32) / 255.0)
        t_gt = torch.from_numpy(gt.transpose(2, 0, 1).astype(np.float32) / 255.0)
        t_mask = torch.from_numpy(mask[None, :, :].astype(np.float32))
        return t_lq, t_gt, t_mask

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed * 100003 + self.epoch * 10009 + idx)
        return self.sample_item(idx, rng)


class MixedAVMLijingDataset(Dataset):
    """Co-trains real aligned Lijing 0LC009B2 pairs + Lijing-ISP degraded outdoor AVM scenes."""

    def __init__(self, syn_ds: AVMDegradationDataset, real_ds: LijingRealPairsDataset, real_ratio: float = 0.50, seed: int = 42):
        self.syn_ds = syn_ds
        self.real_ds = real_ds
        self.real_ratio = float(np.clip(real_ratio, 0.0, 1.0))
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return max(len(self.syn_ds), len(self.real_ds) * 40)

    def __getitem__(self, idx):
        self.syn_ds.epoch = self.epoch
        self.real_ds.epoch = self.epoch
        rng = np.random.default_rng(self.seed * 999983 + self.epoch * 10037 + idx)
        if len(self.real_ds) > 0 and rng.random() < self.real_ratio:
            r_idx = int(rng.integers(0, len(self.real_ds)))
            return self.real_ds.sample_item(r_idx, rng)
        t_lq, t_gt = self.syn_ds[idx % len(self.syn_ds)]
        t_mask = torch.ones((1, t_gt.shape[1], t_gt.shape[2]), dtype=torch.float32)
        return t_lq, t_gt, t_mask


# ---------------------------------------------------------------------------
# Upgraded Loss: Charbonnier (L1) + Sobel Edge + Chroma Consistency (+ optional VGG)
# ---------------------------------------------------------------------------
class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred, target, mask=None):
        err = torch.sqrt((pred - target) ** 2 + self.eps2)
        if mask is not None:
            return (err * mask).sum() / (mask.sum() * pred.shape[1]).clamp(min=1.0)
        return torch.mean(err)


class SobelEdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx.repeat(3, 1, 1, 1))
        self.register_buffer("ky", ky.repeat(3, 1, 1, 1))

    def forward(self, pred, target, mask=None):
        px = F.conv2d(pred, self.kx, padding=1, groups=3)
        py = F.conv2d(pred, self.ky, padding=1, groups=3)
        tx = F.conv2d(target, self.kx, padding=1, groups=3)
        ty = F.conv2d(target, self.ky, padding=1, groups=3)
        if mask is not None:
            denom = (mask.sum() * pred.shape[1]).clamp(min=1.0)
            return ((px - tx).abs() * mask).sum() / denom + ((py - ty).abs() * mask).sum() / denom
        return F.l1_loss(px, tx) + F.l1_loss(py, ty)


class ChromaLoss(nn.Module):
    """Penalizes color cast (e.g. green/magenta tint) in YCbCr chroma channels."""
    def __init__(self):
        super().__init__()
        self.register_buffer("w_cb", torch.tensor([-0.168736, -0.331264, 0.5]).view(1, 3, 1, 1))
        self.register_buffer("w_cr", torch.tensor([0.5, -0.418688, -0.081312]).view(1, 3, 1, 1))

    def forward(self, pred, target, mask=None):
        p_cb = (pred * self.w_cb).sum(dim=1, keepdim=True)
        t_cb = (target * self.w_cb).sum(dim=1, keepdim=True)
        p_cr = (pred * self.w_cr).sum(dim=1, keepdim=True)
        t_cr = (target * self.w_cr).sum(dim=1, keepdim=True)
        if mask is not None:
            denom = mask.sum().clamp(min=1.0)
            return ((p_cb - t_cb).abs() * mask).sum() / denom + ((p_cr - t_cr).abs() * mask).sum() / denom
        return F.l1_loss(p_cb, t_cb) + F.l1_loss(p_cr, t_cr)


_Y_W = (0.299, 0.587, 0.114)
_CB_W = (-0.168736, -0.331264, 0.5)
_CR_W = (0.5, -0.418688, -0.081312)


def _ycbcr(x: torch.Tensor):
    y = (x * torch.tensor(_Y_W, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)).sum(1, keepdim=True)
    cb = (x * torch.tensor(_CB_W, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)).sum(1, keepdim=True)
    cr = (x * torch.tensor(_CR_W, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)).sum(1, keepdim=True)
    return y, cb, cr


class SNRWeightedGradientLoss(nn.Module):
    """Multi-scale gradient loss on Y, weighted by GT structure and inverse luminance.

    Flat dark regions (low GT gradient) get little weight, so the model is not pushed
    to hallucinate edges in noise; real thin edges get strong weight even at low Y.
    The value is a ratio: structure-weighted |grad(pred)-grad(gt)| divided by the batch's
    mean GT gradient, so it is dimensionless. Measured 6.96x Charbonnier (median) on real
    g1_flat batches. An earlier version ran fully in fp16 under autocast, where sqrt(0)
    yields an inf gradient; combined with scale-invariant AdamW that drove six different
    runs to a single degenerate checkpoint. All arithmetic here is forced to fp32.
    """

    def __init__(self, scales=(1, 2, 4), dark_boost=1.0, y_ref=64.0):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        self.scales = scales
        self.dark_boost = dark_boost
        self.y_ref = y_ref

    def _grad(self, x):
        # fp32 conv + sqrt: fp16 sqrt at exactly zero produces inf gradients
        kx, ky = self.kx.float(), self.ky.float()
        gx = F.conv2d(x.float(), kx, padding=1)
        gy = F.conv2d(x.float(), ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, pred, target):
        total = 0.0
        for s in self.scales:
            if s > 1:
                p = F.avg_pool2d(pred, s, s, ceil_mode=True)
                t = F.avg_pool2d(target, s, s, ceil_mode=True)
            else:
                p, t = pred, target
            py, _, _ = _ycbcr(p.float())
            ty, _, _ = _ycbcr(t.float())
            gp = self._grad(py)
            gt = self._grad(ty)
            # Structure weight: GT gradient relative to the batch mean; dark boost on low luma
            g_mean = gt.detach().mean() + 1e-6
            g_norm = gt.detach() / g_mean
            w = torch.clamp(g_norm, max=4.0) + 0.25
            dark = torch.clamp(1.0 - ty.detach() * 255.0 / self.y_ref, 0.0, 1.0)
            w = w * (1.0 + self.dark_boost * dark)
            total = total + (torch.abs(gp - gt) * w).mean() / g_mean
        return total / len(self.scales)


class FFTBandLoss(nn.Module):
    """L1 on Y amplitude spectrum inside a normalized radial band (default 2-5 px features)."""

    def __init__(self, lo=0.16, hi=0.42):
        super().__init__()
        self.lo = lo
        self.hi = hi

    def forward(self, pred, target):
        # fp32 throughout: fft/abs under autocast yields inf gradients at zero bins
        py, _, _ = _ycbcr(pred.float())
        ty, _, _ = _ycbcr(target.float())
        fp = torch.view_as_real(torch.fft.rfft2(py, norm="ortho"))
        ft = torch.view_as_real(torch.fft.rfft2(ty, norm="ortho"))
        ap = torch.sqrt(fp[..., 0] ** 2 + fp[..., 1] ** 2 + 1e-12)
        at = torch.sqrt(ft[..., 0] ** 2 + ft[..., 1] ** 2 + 1e-12)
        h, w = py.shape[-2:]
        fy = torch.fft.fftfreq(h, device=py.device).view(1, 1, -1, 1)
        fx = torch.fft.rfftfreq(w, device=py.device).view(1, 1, 1, -1)
        r = torch.sqrt(fx * fx + fy * fy)
        band = ((r >= self.lo) & (r <= self.hi)).to(py.dtype)
        num = (torch.abs(ap - at) * band).sum()
        den = band.sum() * py.shape[0] + 1e-6
        return num / den


class FlatChromaHFLoss(nn.Module):
    """Penalize Cb/Cr high-frequency energy only where GT is flat (kills chroma speckle on floors).

    The mask uses the full-resolution GT luma gradient. Blurring the prediction moves chroma
    energy out of the top band but leaves speckle in the flat mask, so the loss reacts.
    """

    def __init__(self, grad_thresh=0.02, sigmas=(1.2, 2.4)):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        self.grad_thresh = grad_thresh
        self.sigmas = sigmas

    def _hp(self, c, sigma):
        rad = max(1, int(round(3.0 * sigma)))
        x = torch.arange(-rad, rad + 1, dtype=torch.float32, device=c.device)
        k = torch.exp(-0.5 * (x / sigma) ** 2)
        k = k / k.sum()
        kk = (k[:, None] * k[None, :]).view(1, 1, 2 * rad + 1, 2 * rad + 1)
        return c - F.conv2d(F.pad(c, (rad, rad, rad, rad), mode="reflect"), kk)

    def forward(self, pred, target):
        ty, _, _ = _ycbcr(target.float())
        gx = F.conv2d(ty, self.kx.float(), padding=1)
        gy = F.conv2d(ty, self.ky.float(), padding=1)
        g = torch.sqrt(gx * gx + gy * gy + 1e-6).detach()
        mask = (g < self.grad_thresh).to(torch.float32)
        m = mask.sum()
        if m <= 0:
            return pred.float().new_zeros(())
        _, pcb, pcr = _ycbcr(pred.float())
        acc = 0.0
        for s in self.sigmas:
            hb, hr = self._hp(pcb, s), self._hp(pcr, s)
            acc = acc + ((hb.abs() + hr.abs()) * mask).sum() / m
        return acc / len(self.sigmas)


class LowFreqChromaLoss(nn.Module):
    """Penalizes large-scale (16x/32x) Cb/Cr blotches to eliminate 30-100px brown/green dark-garage mud blobs."""

    def __init__(self, scales=(16, 32)):
        super().__init__()
        self.scales = scales

    def forward(self, pred, target):
        _, pcb, pcr = _ycbcr(pred.float())
        _, tcb, tcr = _ycbcr(target.float())
        acc = 0.0
        for s in self.scales:
            pb = F.avg_pool2d(pcb, s, s, ceil_mode=True)
            tb = F.avg_pool2d(tcb, s, s, ceil_mode=True)
            pr = F.avg_pool2d(pcr, s, s, ceil_mode=True)
            tr = F.avg_pool2d(tcr, s, s, ceil_mode=True)
            acc = acc + F.l1_loss(pb, tb) + F.l1_loss(pr, tr)
        return acc / len(self.scales)


class LowFreqLumaLoss(nn.Module):
    """Penalizes large-scale (16x/32x) luminance blotches/clouds on uniform dark floors & desks."""

    def __init__(self, scales=(16, 32)):
        super().__init__()
        self.scales = scales

    def forward(self, pred, target):
        py, _, _ = _ycbcr(pred.float())
        ty, _, _ = _ycbcr(target.float())
        acc = 0.0
        for s in self.scales:
            p_d = F.avg_pool2d(py, s, s, ceil_mode=True)
            t_d = F.avg_pool2d(ty, s, s, ceil_mode=True)
            acc = acc + F.l1_loss(p_d, t_d)
        return acc / len(self.scales)


class DarkNeutralRegLoss(nn.Module):
    """Guides near-zero-signal dark pixels (Y_lq < y_thresh) with neutral GT toward clean gray, preventing color mud."""

    def __init__(self, y_thresh=12.0 / 255.0, chroma_thresh=0.06):
        super().__init__()
        self.y_thresh = float(y_thresh)
        self.chroma_thresh = float(chroma_thresh)

    def forward(self, pred, target, lq=None):
        _, pcb, pcr = _ycbcr(pred.float())
        ty, tcb, tcr = _ycbcr(target.float())
        if lq is not None:
            ly, _, _ = _ycbcr(lq.float())
            dark_w = torch.clamp(1.0 - ly.detach() / max(self.y_thresh, 1e-6), 0.0, 1.0)
        else:
            dark_w = torch.clamp(1.0 - ty.detach() / 0.25, 0.0, 1.0)
        neutral_mask = ((tcb.detach().abs() + tcr.detach().abs()) < self.chroma_thresh).to(torch.float32)
        w = dark_w * neutral_mask
        denom = w.sum()
        if denom <= 1e-6:
            return pred.float().new_zeros(())
        err = (pcb - tcb).abs() + (pcr - tcr).abs()
        return (err * w).sum() / denom


class VGGPerceptualLoss(nn.Module):
    """Frozen VGG19 relu2_2 + relu3_3 perceptual L1 loss in fp32 to restore floor grain and sharp edges."""

    def __init__(self, weights_path=""):
        super().__init__()
        import torchvision.models as tv_models
        if weights_path:
            vgg = tv_models.vgg19(weights=None)
            sd = torch.load(weights_path, map_location="cpu", weights_only=True)
            vgg.load_state_dict(sd, strict=False)
        else:
            vgg = tv_models.vgg19(weights=tv_models.VGG19_Weights.DEFAULT)
        feats = vgg.features
        self.slice1 = nn.Sequential(*list(feats.children())[:9]).eval()   # up to relu2_2
        self.slice2 = nn.Sequential(*list(feats.children())[9:18]).eval()  # up to relu3_3
        for p in self.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        return super().train(False)

    def forward(self, pred, target):
        p = (pred.float() - self.mean) / self.std
        t = (target.float() - self.mean) / self.std
        p1 = self.slice1(p)
        t1 = self.slice1(t).detach()
        p2 = self.slice2(p1)
        t2 = self.slice2(t1).detach()
        return F.l1_loss(p1, t1) + F.l1_loss(p2, t2)


class MultinexV2Loss(nn.Module):
    def __init__(self, w_charb=1.0, w_edge=0.5, w_chroma=0.25,
                 w_snr_edge=0.0, w_fft=0.0, w_flat_chroma=0.0,
                 w_lf_chroma=0.0, w_lf_luma=0.0, w_dark_neutral=0.0, w_perc=0.0, vgg_weights=""):
        super().__init__()
        self.charb = CharbonnierLoss()
        self.edge = SobelEdgeLoss()
        self.chroma = ChromaLoss()
        self.snr_edge = SNRWeightedGradientLoss() if w_snr_edge > 0 else None
        self.fft = FFTBandLoss() if w_fft > 0 else None
        self.flat_chroma = FlatChromaHFLoss() if w_flat_chroma > 0 else None
        self.lf_chroma = LowFreqChromaLoss() if w_lf_chroma > 0 else None
        self.lf_luma = LowFreqLumaLoss() if w_lf_luma > 0 else None
        self.dark_neutral = DarkNeutralRegLoss() if w_dark_neutral > 0 else None
        self.perc = VGGPerceptualLoss(weights_path=vgg_weights) if w_perc > 0 else None
        self.w_charb = w_charb
        self.w_edge = w_edge
        self.w_chroma = w_chroma
        self.w_snr_edge = w_snr_edge
        self.w_fft = w_fft
        self.w_flat_chroma = w_flat_chroma
        self.w_lf_chroma = w_lf_chroma
        self.w_lf_luma = w_lf_luma
        self.w_dark_neutral = w_dark_neutral
        self.w_perc = w_perc

    def forward(self, pred, target, lq=None, mask=None):
        l_c = self.charb(pred, target, mask=mask)
        l_e = self.edge(pred, target, mask=mask)
        l_ch = self.chroma(pred, target, mask=mask)
        loss = self.w_charb * l_c + self.w_edge * l_e + self.w_chroma * l_ch
        parts = {"charb": l_c.item(), "edge": l_e.item(), "chroma": l_ch.item()}
        # For auxiliary full-patch losses, blend out masked-invalid pixels toward GT so change regions don't pollute grads
        pred_m = pred * mask + target * (1.0 - mask) if mask is not None else pred
        if self.snr_edge is not None:
            l_s = self.snr_edge(pred_m, target)
            loss = loss + self.w_snr_edge * l_s
            parts["snr_edge"] = l_s.item()
        if self.fft is not None:
            l_f = self.fft(pred_m, target)
            loss = loss + self.w_fft * l_f
            parts["fft"] = l_f.item()
        if self.flat_chroma is not None:
            l_fc = self.flat_chroma(pred_m, target)
            loss = loss + self.w_flat_chroma * l_fc
            parts["flat_chroma"] = l_fc.item()
        if self.lf_chroma is not None:
            l_lf = self.lf_chroma(pred_m, target)
            loss = loss + self.w_lf_chroma * l_lf
            parts["lf_chroma"] = l_lf.item()
        if self.lf_luma is not None:
            l_ll = self.lf_luma(pred_m, target)
            loss = loss + self.w_lf_luma * l_ll
            parts["lf_luma"] = l_ll.item()
        if self.dark_neutral is not None:
            l_dn = self.dark_neutral(pred_m, target, lq=lq)
            loss = loss + self.w_dark_neutral * l_dn
            parts["dark_neutral"] = l_dn.item()
        if self.perc is not None:
            l_p = self.perc(pred_m, target)
            loss = loss + self.w_perc * l_p
            parts["perc"] = l_p.item()
        return loss, parts


@torch.no_grad()
def evaluate_lijing_val(model, device, val_dir: str, out_preview_path: str = ""):
    """Evaluate held-out Lijing 0LC009B2 validation pairs (PSNR, dark mud, dark green/magenta exc, floor HP NCC)."""
    model.eval()
    gt_paths = sorted(glob.glob(os.path.join(val_dir, "gt", "*.png")))
    if not gt_paths:
        return None
    psnrs, muds, gexcs, nccs = [], [], [], []
    panels = []
    for idx, gp in enumerate(gt_paths):
        pid = os.path.splitext(os.path.basename(gp))[0]
        lq_p = os.path.join(val_dir, "dark_1f", f"{pid}_f00.png")
        mp = os.path.join(val_dir, "mask", f"{pid}.png")
        if not os.path.isfile(lq_p):
            continue
        lq = np.asarray(Image.open(lq_p).convert("RGB"), dtype=np.float32)
        gt = np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32)
        mask = (np.asarray(Image.open(mp).convert("L"), dtype=np.float32) / 255.0) if os.path.isfile(mp) else np.ones(gt.shape[:2], dtype=np.float32)

        h, w = lq.shape[:2]
        ph = (32 - h % 32) % 32
        pw = (32 - w % 32) % 32
        lq_pad = cv2.copyMakeBorder(lq, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else lq
        t = torch.from_numpy((lq_pad / 255.0).transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(device)
        pr = model(t)[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0
        pr = pr[:h, :w]

        vm = mask > 0.5
        mse = float(np.mean((pr[vm] - gt[vm]) ** 2)) if vm.sum() > 100 else float(np.mean((pr - gt) ** 2))
        psnrs.append(10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8)))

        y_in = 0.299 * lq[..., 0] + 0.587 * lq[..., 1] + 0.114 * lq[..., 2]
        dm = vm & (y_in < 25.0)
        if dm.sum() > 500:
            r, g, b = pr[..., 0], pr[..., 1], pr[..., 2]
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b
            cb_lf = cv2.GaussianBlur(cb, (21, 21), 5.0)
            cr_lf = cv2.GaussianBlur(cr, (21, 21), 5.0)
            muds.append(float(0.5 * (cb_lf[dm].std() + cr_lf[dm].std())))
            gexcs.append(float(g[dm].mean() - 0.5 * (r[dm].mean() + b[dm].mean())))

        y_pr = 0.299 * pr[..., 0] + 0.587 * pr[..., 1] + 0.114 * pr[..., 2]
        y_gt = 0.299 * gt[..., 0] + 0.587 * gt[..., 1] + 0.114 * gt[..., 2]
        hp_pr = (y_pr - cv2.GaussianBlur(y_pr, (5, 5), 1.2))[vm]
        hp_gt = (y_gt - cv2.GaussianBlur(y_gt, (5, 5), 1.2))[vm]
        a, bv = hp_pr - hp_pr.mean(), hp_gt - hp_gt.mean()
        nccs.append(float(np.dot(a, bv) / (np.linalg.norm(a) * np.linalg.norm(bv) + 1e-8)))

        if out_preview_path and len(panels) < 4 and ("pos10" in pid or "office_02" in pid):
            row = np.concatenate(
                [
                    cv2.resize(np.clip(lq * 3.0, 0, 255).astype(np.uint8), (480, 270)),
                    cv2.resize(np.clip(pr + 0.5, 0, 255).astype(np.uint8), (480, 270)),
                    cv2.resize(np.clip(gt + 0.5, 0, 255).astype(np.uint8), (480, 270)),
                ],
                axis=1,
            )
            pil = Image.fromarray(row)
            d = ImageDraw.Draw(pil)
            d.rectangle([0, 0, 520, 20], fill=(0, 0, 0))
            d.text((5, 3), f"{pid} PSNR={psnrs[-1]:.2f} NCC={nccs[-1]:.3f}", fill=(255, 255, 0))
            panels.append(pil)

    if out_preview_path and panels:
        canvas = Image.new("RGB", (panels[0].width, sum(p.height for p in panels)))
        yy = 0
        for p in panels:
            canvas.paste(p, (0, yy))
            yy += p.height
        canvas.save(out_preview_path, quality=92)

    return {
        "val_psnr": float(np.mean(psnrs)),
        "val_dark_mud": float(np.mean(muds)) if muds else 0.0,
        "val_dark_g_exc": float(np.mean(gexcs)) if gexcs else 0.0,
        "val_hp_ncc": float(np.mean(nccs)),
    }


@torch.no_grad()
def save_real_dark_preview(model, device, dark_paths, out_path):
    model.eval()
    panels = []
    for p in dark_paths[:3]:
        im = np.asarray(Image.open(p).convert("RGB"))
        t = torch.from_numpy(im.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(device)
        out = model(t)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        out_u8 = (out * 255.0 + 0.5).astype(np.uint8)
        pair = np.concatenate([im, out_u8], axis=1)
        pil = Image.fromarray(pair).resize((960, 384), Image.Resampling.BILINEAR)
        d = ImageDraw.Draw(pil)
        d.text((8, 6), f"Input Y={im.mean():.1f}", fill=(255, 255, 0))
        d.text((488, 6), f"MultinexV2 Y={out_u8.mean():.1f}", fill=(0, 255, 255))
        panels.append(pil)
    if panels:
        canvas = Image.new("RGB", (960, 384 * len(panels)))
        for i, pan in enumerate(panels):
            canvas.paste(pan, (0, i * 384))
        canvas.save(out_path, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="v2", choices=["v2", "v23", "v24"], help="Model architecture: v2, v23, or v24 (5-scale global-context Orin)")
    ap.add_argument("--base_ch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--crop_size", type=int, default=384)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--max_images", type=int, default=4000, help="0 for all images")
    ap.add_argument("--extra_gt_dirs", nargs="*", default=[], help="Optional extra clean bright GT image dirs (e.g. full-range ET PNGs)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default=os.path.join(MNX_ROOT, "experiments/multinex_v2_c16_avm"))
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--disable_block_blend", action="store_true", help="Ablation switch: disable 8x8/16x16 block blend")
    ap.add_argument("--disable_dark_jpeg", action="store_true", help="Ablation switch: disable JPEG on extreme-dark branch")
    ap.add_argument("--noise_mode", default="old", choices=["old", "d1_bayer_uv", "d2_bayer_light", "f1_bayer_uv_ab", "f1_realcurve", "real_bank", "g1_flat", "g1_all", "g2_et_dark", "lijing_0lc009b2"])
    ap.add_argument("--lijing_pairs_dir", default="", help="Optional aligned Lijing 0LC009B2 pairs root (contains train/ and val/)")
    ap.add_argument("--real_pair_ratio", type=float, default=0.50, help="Fraction of samples drawn from real Lijing pairs when --lijing_pairs_dir is set")
    ap.add_argument("--mfnr_prob", type=float, default=0.25, help="Probability of using 4f/8f temporally averaged dark input on real pairs")
    # Step-2A / 2C loss switches (A0 baseline = all zero, reproduces G1-flat)
    ap.add_argument("--w_snr_edge", type=float, default=0.0, help="2A: SNR-weighted multi-scale Y gradient loss weight")
    ap.add_argument("--w_fft", type=float, default=0.0, help="2A: FFT band loss weight (2-5 px features)")
    ap.add_argument("--w_flat_chroma", type=float, default=0.0, help="2A: flat-region chroma high-freq suppression weight")
    ap.add_argument("--w_lf_chroma", type=float, default=0.0, help="2C: large-scale (16/32px) Cb/Cr consistency loss (anti-mud-blob)")
    ap.add_argument("--w_lf_luma", type=float, default=0.0, help="2D: large-scale (16/32px) Y consistency loss (anti-luminance-blotch)")
    ap.add_argument("--w_dark_neutral", type=float, default=0.0, help="2C: extreme-dark neutral chroma regularization weight")
    ap.add_argument("--w_perc", type=float, default=0.0, help="2C: VGG19 relu2_2+relu3_3 perceptual loss weight (recommended 0.05-0.08)")
    ap.add_argument("--vgg_weights", default="", help="Optional local path to VGG19 weights .pth for offline training")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    print(
        f"[Train] Device={device} | arch={args.arch} | base_ch={args.base_ch} | crop={args.crop_size} | bs={args.batch_size} "
        f"| seed={args.seed} | block_blend={not args.disable_block_blend} "
        f"| dark_jpeg={not args.disable_dark_jpeg} | noise_mode={args.noise_mode}"
    )

    gt_dirs = [
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/front"),
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/back"),
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/left"),
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/right"),
    ] + list(args.extra_gt_dirs)
    gt_dirs = [d for d in gt_dirs if os.path.isdir(d)]
    syn_ds = AVMDegradationDataset(
        gt_dirs,
        crop_size=args.crop_size,
        max_images=args.max_images,
        seed=args.seed,
        enable_block_blend=(not args.disable_block_blend),
        enable_dark_jpeg=(not args.disable_dark_jpeg),
        noise_mode=args.noise_mode,
    )
    val_lijing_dir = ""
    if args.lijing_pairs_dir and os.path.isdir(os.path.join(args.lijing_pairs_dir, "train")):
        real_ds = LijingRealPairsDataset(
            os.path.join(args.lijing_pairs_dir, "train"),
            crop_size=args.crop_size,
            seed=args.seed,
            mfnr_prob=args.mfnr_prob,
        )
        ds = MixedAVMLijingDataset(syn_ds, real_ds, real_ratio=args.real_pair_ratio, seed=args.seed)
        if os.path.isdir(os.path.join(args.lijing_pairs_dir, "val")):
            val_lijing_dir = os.path.join(args.lijing_pairs_dir, "val")
    else:
        ds = syn_ds
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"), drop_last=True)

    dark_dir = os.path.join(DATA_ROOT, "captured_avm_data_261130/front")
    dark_all = sorted(glob.glob(os.path.join(dark_dir, "*.jpg")))
    dark_preview = [p for p in dark_all if "38623077" in p] + dark_all[::60]

    model_cls = {"v2": MultinexV2, "v23": MultinexV23, "v24": MultinexV24}[args.arch]
    model = model_cls(in_ch=3, out_ch=3, base_ch=args.base_ch).to(device)
    print(f"[Model] {model_cls.__name__}(base_ch={args.base_ch}) params={count_params(model):,}")
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt)
        print(f"[Resume] Loaded {args.resume}")

    criterion = MultinexV2Loss(
        w_snr_edge=args.w_snr_edge,
        w_fft=args.w_fft,
        w_flat_chroma=args.w_flat_chroma,
        w_lf_chroma=args.w_lf_chroma,
        w_lf_luma=args.w_lf_luma,
        w_dark_neutral=args.w_dark_neutral,
        w_perc=args.w_perc,
        vgg_weights=args.vgg_weights,
    ).to(device)
    print(
        f"[Loss] snr_edge={args.w_snr_edge} fft={args.w_fft} flat_chroma={args.w_flat_chroma} "
        f"lf_chroma={args.w_lf_chroma} lf_luma={args.w_lf_luma} dark_neutral={args.w_dark_neutral} perc={args.w_perc}"
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(dl), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_loss = 1e9
    best_val_psnr = -1e9
    for ep in range(1, args.epochs + 1):
        ds.epoch = ep
        model.train()
        t0 = time.time()
        run_loss = 0.0
        for step, batch in enumerate(dl, 1):
            if len(batch) == 3:
                lq, gt, mask = batch
                mask = mask.to(device, non_blocking=True)
            else:
                lq, gt = batch
                mask = None
            lq, gt = lq.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(lq)
                loss, parts = criterion(pred, gt, lq=lq, mask=mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            run_loss += loss.item()
            if step % 100 == 0 or step == len(dl):
                extra = " ".join(
                    f"{k}={parts[k]:.4f}" for k in ("snr_edge", "fft", "flat_chroma", "lf_chroma", "dark_neutral", "perc") if k in parts
                )
                print(
                    f"Ep {ep:02d}/{args.epochs} [{step:04d}/{len(dl)}] "
                    f"loss={run_loss/step:.4f} (charb={parts['charb']:.4f} edge={parts['edge']:.4f} chroma={parts['chroma']:.4f}) "
                    f"{extra} lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )
        avg = run_loss / len(dl)
        dt = time.time() - t0
        val_info = None
        if val_lijing_dir:
            pv_path = os.path.join(args.out_dir, f"lijing_val_ep{ep:02d}.jpg") if (ep == 1 or ep % 5 == 0 or ep == args.epochs) else ""
            val_info = evaluate_lijing_val(model, device, val_lijing_dir, out_preview_path=pv_path)
            print(
                f"[Epoch {ep:02d}] avg_loss={avg:.4f} | VAL PSNR={val_info['val_psnr']:.2f} "
                f"mud={val_info['val_dark_mud']:.2f} g_exc={val_info['val_dark_g_exc']:+.2f} "
                f"hpNCC={val_info['val_hp_ncc']:.3f} | time={dt:.1f}s",
                flush=True,
            )
        else:
            print(f"[Epoch {ep:02d}] avg_loss={avg:.4f} time={dt:.1f}s", flush=True)

        save_obj = {"params": model.state_dict(), "epoch": ep, "base_ch": args.base_ch, "arch": args.arch, "val_metrics": val_info}
        torch.save(save_obj, os.path.join(args.out_dir, "latest.pth"))
        if val_info is not None:
            if val_info["val_psnr"] > best_val_psnr:
                best_val_psnr = val_info["val_psnr"]
                torch.save(save_obj, os.path.join(args.out_dir, "best.pth"))
        elif avg < best_loss:
            best_loss = avg
            torch.save(save_obj, os.path.join(args.out_dir, "best.pth"))
        if dark_preview and (ep == 1 or ep % 5 == 0 or ep == args.epochs):
            save_real_dark_preview(model, device, dark_preview, os.path.join(args.out_dir, f"preview_ep{ep:02d}.jpg"))


if __name__ == "__main__":
    main()
