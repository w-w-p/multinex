#!/usr/bin/env python3
"""Stage 4: Calibrated On-Chip ISP 2DNR Edge-Stopping Smear & Correlated Block-Noise Degradation.

Physically calibrated against real measured Sony ISX031 post-ISP dark captures:
  - Lijing 0LC009B2-AT (YUYV 4:2:2 Full-Range):
      * Y spatial noise lag corr [dx=1, dy=1] = [0.486, 0.483], 5x5 clump std = 1.41 DN
      * Cb/Cr spatial noise lag corr [dx=1, 2, 4, 8] = [0.77, 0.70, 0.59, 0.41]
      * Faint dark real-edge survival ratio after on-chip 2DNR = 0.53 (47% contrast loss!)
      * Dark AWB magenta/purple bias (R/G ~ 1.55, B/G ~ 1.60 at Y < 18)
  - Vehicle SA8255P/SA8295P Sensing ISX031 (NV12 4:2:0):
      * Dark AWB green bias (R/G ~ 0.52..0.65, B/G ~ 0.42..0.70 at Y < 20)
      * Correlated 2DNR oatmeal clumps + 4:2:0 chroma subsampling + low-freq dark floor clouds.

Also provides a `stage4_2dnr=False` switch (naive pixel-wise i.i.d. noise without 2DNR smear)
for clean controlled ablation.
"""
from __future__ import annotations

import io
import json
import math
import os
import cv2
import numpy as np
from PIL import Image

MNX_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def yuv422_quantize(srgb_255: np.ndarray) -> np.ndarray:
    """Exact 8-bit Full-Range BT.601 YUV 4:2:2 horizontal 2x subsampling & quantization."""
    h, w, _ = srgb_255.shape
    r, g, b = srgb_255[..., 0], srgb_255[..., 1], srgb_255[..., 2]
    y = np.clip(0.299 * r + 0.587 * g + 0.114 * b + 0.5, 0.0, 255.0).astype(np.uint8).astype(np.float32)
    u = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    v = 0.5 * r - 0.418688 * g - 0.081312 * g - 0.081312 * b + 128.0
    # Exact BT.601 Cr = 0.5*R - 0.418688*G - 0.081312*B + 128
    v = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0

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


def nv12_quantize(srgb_255: np.ndarray) -> np.ndarray:
    """Exact 8-bit Full-Range BT.601 NV12 (YUV 4:2:0) 2x2 chroma subsampling & quantization."""
    h, w, _ = srgb_255.shape
    r, g, b = srgb_255[..., 0], srgb_255[..., 1], srgb_255[..., 2]
    y = np.clip(0.299 * r + 0.587 * g + 0.114 * b + 0.5, 0.0, 255.0).astype(np.uint8).astype(np.float32)
    u = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    v = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0

    h2, w2 = (h // 2) * 2, (w // 2) * 2
    u_sub = 0.25 * (u[0:h2:2, 0:w2:2] + u[0:h2:2, 1:w2:2] + u[1:h2:2, 0:w2:2] + u[1:h2:2, 1:w2:2])
    v_sub = 0.25 * (v[0:h2:2, 0:w2:2] + v[0:h2:2, 1:w2:2] + v[1:h2:2, 0:w2:2] + v[1:h2:2, 1:w2:2])
    u_q = np.clip(u_sub + 0.5, 0.0, 255.0).astype(np.uint8).astype(np.float32) - 128.0
    v_q = np.clip(v_sub + 0.5, 0.0, 255.0).astype(np.uint8).astype(np.float32) - 128.0

    u_full = np.repeat(np.repeat(u_q, 2, axis=0), 2, axis=1)
    v_full = np.repeat(np.repeat(v_q, 2, axis=0), 2, axis=1)
    if h2 < h or w2 < w:
        u_full = np.pad(u_full, ((0, h - h2), (0, w - w2)), mode="edge")
        v_full = np.pad(v_full, ((0, h - h2), (0, w - w2)), mode="edge")

    r_out = y + 1.402 * v_full
    g_out = y - 0.344136 * u_full - 0.714136 * v_full
    b_out = y + 1.772 * u_full
    return np.clip(np.stack([r_out, g_out, b_out], axis=-1) + 0.5, 0.0, 255.0).astype(np.uint8)


_CAL = {}


def _load_domain_cal(domain: str):
    if domain in _CAL:
        return _CAL[domain]
    if domain == "lijing":
        cdir = os.path.join(MNX_ROOT, "datasets/lijing_0lc009b2_pairs_20261214")
        prof = json.load(open(os.path.join(cdir, "lijing_0lc009b2_isp_profile.json"), "r", encoding="utf-8"))[
            "measured_calibration_960x540_inter_area"
        ]
        npz = np.load(os.path.join(cdir, "lijing_0lc009b2_noise_bank.npz"))
        bank = {k: npz[k] for k in ("dark", "mid", "bright")}
        bstats = {}
        for k, arr in bank.items():
            f32 = arr.astype(np.float32)
            r, g, b = f32[..., 0], f32[..., 1], f32[..., 2]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b
            bstats[k] = {"Y": float(y.std()), "Cb": float(cb.std()), "Cr": float(cr.std())}
        _CAL[domain] = {
            "y_knots": np.array(prof["y_knots"], dtype=np.float32),
            "sig_Y": np.array(prof["noise_std_Y"], dtype=np.float32),
            "sig_Cb": np.array(prof["noise_std_Cb"], dtype=np.float32),
            "sig_Cr": np.array(prof["noise_std_Cr"], dtype=np.float32),
            "awb_RG": np.array(prof["neutral_awb_RG"], dtype=np.float32),
            "awb_BG": np.array(prof["neutral_awb_BG"], dtype=np.float32),
            "bank": bank,
            "bstats": bstats,
        }
    else:
        p = os.path.join(MNX_ROOT, "datasets/avm_real_nv12_paired_20261203/isx031_real_noise_bank_pos1to4.npz")
        npz = np.load(p)
        bank = {k: npz[k] for k in ("dark", "mid", "bright")}
        bstats = {}
        for k, arr in bank.items():
            f32 = arr.astype(np.float32)
            r, g, b = f32[..., 0], f32[..., 1], f32[..., 2]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b
            bstats[k] = {"Y": float(y.std()), "Cb": float(cb.std()), "Cr": float(cr.std())}
        _CAL[domain] = {
            "y_knots": np.array([3.5, 7.5, 15.0, 25.0, 40.0, 60.0, 90.0, 120.0], dtype=np.float32),
            "sig_Y": np.array([4.10, 4.45, 5.55, 4.65, 3.35, 2.30, 1.85, 1.50], dtype=np.float32),
            "sig_Cb": np.array([1.10, 1.22, 1.30, 1.12, 0.90, 0.70, 0.55, 0.48], dtype=np.float32),
            "sig_Cr": np.array([1.28, 1.52, 1.76, 1.50, 1.18, 0.86, 0.64, 0.56], dtype=np.float32),
            "awb_RG": np.array([0.55, 0.61, 0.65, 0.74, 0.81, 0.91, 0.99, 1.00], dtype=np.float32),
            "awb_BG": np.array([0.46, 0.58, 0.70, 0.78, 0.85, 0.93, 0.99, 1.00], dtype=np.float32),
            "bank": bank,
            "bstats": bstats,
        }
    return _CAL[domain]


def _sample_bank_tile(bucket_arr: np.ndarray, h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    n, ph, pw, _ = bucket_arr.shape
    ny, nx = (h + ph - 1) // ph, (w + pw - 1) // pw
    canvas = np.empty((ny * ph, nx * pw, 3), dtype=np.float32)
    for iy in range(ny):
        for ix in range(nx):
            patch = bucket_arr[int(rng.integers(0, n))].astype(np.float32)
            if rng.random() < 0.5:
                patch = patch[:, ::-1, :]
            if rng.random() < 0.5:
                patch = patch[::-1, :, :]
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                patch = np.rot90(patch, k_rot)
            canvas[iy * ph : (iy + 1) * ph, ix * pw : (ix + 1) * pw, :] = patch
    return canvas[:h, :w, :]


def apply_onchip_2dnr_smear(
    clean_srgb: np.ndarray,
    sig_y: np.ndarray,
    sig_cb: np.ndarray,
    sig_cr: np.ndarray,
    cal: dict,
    y_target: float,
    rng: np.random.Generator,
    use_real_bank: bool = True,
) -> np.ndarray:
    """Explicit Stage-4 Simulation of Sony ISX031 On-Chip 2DNR Edge-Stopping Smear & Clump Noise.

    1. Attenuates faint low-contrast dark textures (|dY| < T_edge) by ~42-55% (matching measured 0.53
       faint-edge survival) while leaving high-contrast lamp/monitor edges sharp.
    2. Passes pre-2DNR raw sensor noise through the exact same edge-stopping 2DNR kernel + multi-scale
       chroma low-pass filter so output noise matches real ISX031 spatial lag correlations:
         Y  dx1 ~ 0.48, 5x5 clump std ~ 0.48 * raw_std
         Cb/Cr dx1..8 ~ [0.77, 0.70, 0.59, 0.41].
    """
    h, w, _ = clean_srgb.shape
    r, g, b = clean_srgb[..., 0], clean_srgb[..., 1], clean_srgb[..., 2]
    y_c = 0.299 * r + 0.587 * g + 0.114 * b
    cb_c = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr_c = 0.5 * r - 0.418688 * g - 0.081312 * b

    # Step A: Edge-stopping 2DNR texture softening ("磨皮") on faint dark details
    blur_sig = float(rng.uniform(0.90, 1.45))
    y_lp3 = cv2.GaussianBlur(y_c, (5, 5), blur_sig)
    y_lp7 = cv2.GaussianBlur(y_c, (7, 7), blur_sig * 1.4)
    edge_mag = np.abs(y_c - y_lp3)
    # In dark zones (Y < 45), edges weaker than T_edge (~3.5..7.5 DN) get smoothed by ISX031 2DNR!
    t_edge = float(rng.uniform(3.5, 7.5))
    dark_gate = np.clip(1.25 - y_c / 55.0, 0.15, 1.0)
    edge_stop = np.exp(-((edge_mag / t_edge) ** 2))  # ~1 on faint textures/flat, ~0 on strong lamp borders
    smear_strength = float(rng.uniform(0.42, 0.62)) * dark_gate * edge_stop
    y_smeared = y_c * (1.0 - smear_strength) + (0.65 * y_lp3 + 0.35 * y_lp7) * smear_strength

    # Chroma 2DNR smear on signal chroma (bleeds faint dark color edges like real 4:2:2/4:2:0 ISP)
    cb_smeared = cv2.GaussianBlur(cb_c, (5, 5), 1.3) * 0.6 + cb_c * 0.4
    cr_smeared = cv2.GaussianBlur(cr_c, (5, 5), 1.3) * 0.6 + cr_c * 0.4

    # Step B: Correlated 2DNR Clump / Block Noise ("磨皮块噪")
    # 20% reduced-noise samples simulate 4f/8f multi-frame inputs so model stays sharp on clean inputs too
    s_noise = float(rng.uniform(0.38, 0.68)) if rng.random() < 0.20 else float(rng.uniform(0.85, 1.22))

    # Pre-2DNR raw white noise filtered through 2DNR spatial smoothing -> correlated oatmeal clumps!
    raw_ny = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    ny_corr = 0.38 * raw_ny + 0.46 * cv2.GaussianBlur(raw_ny, (3, 3), 0.85) + 0.26 * cv2.GaussianBlur(raw_ny, (7, 7), 1.8)
    ny_corr = ny_corr / max(float(ny_corr.std()), 1e-6)

    raw_cb = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    raw_cr = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    ncb_corr = 0.25 * cv2.GaussianBlur(raw_cb, (5, 5), 1.4) + 0.50 * cv2.GaussianBlur(raw_cb, (13, 13), 3.6) + 0.25 * cv2.GaussianBlur(raw_cb, (25, 25), 7.5)
    ncr_corr = 0.25 * cv2.GaussianBlur(raw_cr, (5, 5), 1.4) + 0.50 * cv2.GaussianBlur(raw_cr, (13, 13), 3.6) + 0.25 * cv2.GaussianBlur(raw_cr, (25, 25), 7.5)
    ncb_corr = ncb_corr / max(float(ncb_corr.std()), 1e-6)
    ncr_corr = ncr_corr / max(float(ncr_corr.std()), 1e-6)

    if use_real_bank and cal["bank"] is not None:
        bkey = "dark" if y_target < 28.0 else ("mid" if y_target < 55.0 else "bright")
        tile = _sample_bank_tile(cal["bank"][bkey], h, w, rng)
        tr, tg, tb = tile[..., 0], tile[..., 1], tile[..., 2]
        ty = (0.299 * tr + 0.587 * tg + 0.114 * tb) / max(cal["bstats"][bkey]["Y"], 1e-6)
        tcb = (-0.168736 * tr - 0.331264 * tg + 0.5 * tb) / max(cal["bstats"][bkey]["Cb"], 1e-6)
        tcr = (0.5 * tr - 0.418688 * tg - 0.081312 * tb) / max(cal["bstats"][bkey]["Cr"], 1e-6)
        # Blend 55% real measured ISX031 tile + 45% fresh correlated 2DNR clump realization (infinite diversity!)
        norm_f = math.hypot(0.55, 0.45)
        ny_unit = (0.55 * ty + 0.45 * ny_corr) / norm_f
        ncb_unit = (0.55 * tcb + 0.45 * ncb_corr) / norm_f
        ncr_unit = (0.55 * tcr + 0.45 * ncr_corr) / norm_f
    else:
        ny_unit, ncb_unit, ncr_unit = ny_corr, ncb_corr, ncr_corr

    ny = ny_unit * sig_y * s_noise
    ncb = ncb_unit * sig_cb * s_noise
    ncr = ncr_unit * sig_cr * s_noise

    # Step C: WDR / 2DNR 8x8..32x32 dark luminance & chroma blotches ("泥巴云团")
    if y_target < 32.0 and rng.random() < 0.75:
        gdiv = int(rng.choice([12, 20, 32]))
        gh, gw = max(2, h // gdiv), max(2, w // gdiv)
        dark_w = np.clip(1.0 - y_c / 30.0, 0.0, 1.0)
        y_cloud = cv2.resize(rng.normal(0.0, float(rng.uniform(0.5, 1.4)), size=(gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        cb_cloud = cv2.resize(rng.normal(0.0, float(rng.uniform(0.7, 2.0)), size=(gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        cr_cloud = cv2.resize(rng.normal(0.0, float(rng.uniform(0.7, 2.0)), size=(gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        ny = ny + y_cloud * dark_w
        ncb = ncb + cb_cloud * dark_w
        ncr = ncr + cr_cloud * dark_w

    # Optional 4x4 / 8x8 blockiness in darkest regions
    y_out = y_smeared + ny
    cb_out = cb_smeared + ncb
    cr_out = cr_smeared + ncr
    if y_target < 24.0 and rng.random() < 0.45:
        blk = int(rng.choice([4, 8]))
        bh, bw = h // blk, w // blk
        if bh > 0 and bw > 0:
            yc = y_out[: bh * blk, : bw * blk].reshape(bh, blk, bw, blk)
            ym = yc.mean(axis=(1, 3), keepdims=True)
            bw_gate = np.clip(1.0 - ym / 22.0, 0.0, 1.0) * float(rng.uniform(0.20, 0.45))
            y_out[: bh * blk, : bw * blk] = (yc * (1.0 - bw_gate) + ym * bw_gate).reshape(bh * blk, bw * blk)

    r_out = y_out + 1.402 * cr_out
    g_out = y_out - 0.344136 * cb_out - 0.714136 * cr_out
    b_out = y_out + 1.772 * cb_out
    return np.clip(np.stack([r_out, g_out, b_out], axis=-1), 0.0, 255.0)


def synthesize_post_isp_lowlight(
    gt_u8: np.ndarray,
    rng: np.random.Generator,
    domain: str = "lijing",
    stage4_2dnr: bool = True,
) -> np.ndarray:
    """Synthesize post-ISP 8-bit low-light input with or without Stage-4 2DNR Smear & Clump Noise."""
    h, w = gt_u8.shape[:2]
    mode_p = rng.random()

    # 14% Daytime & Bright-Headlight Identity Anchor (prevents daytime washout & headlight blackening!)
    if mode_p < 0.14:
        if mode_p < 0.07:
            return yuv422_quantize(gt_u8.astype(np.float32)) if domain == "lijing" else nv12_quantize(gt_u8.astype(np.float32))
        ev = float(rng.uniform(-0.35, 0.12))
        lin = srgb_to_linear(gt_u8.astype(np.float32) / 255.0) * (2.0 ** ev)
        srgb_id = linear_to_srgb(np.clip(lin, 0.0, 1.0)) * 255.0
        return yuv422_quantize(srgb_id) if domain == "lijing" else nv12_quantize(srgb_id)

    cal = _load_domain_cal(domain)
    rgb = gt_u8.astype(np.float32) / 255.0
    lin = srgb_to_linear(rgb)

    # Radial fisheye coordinates + mild outer-field MTF softness + vignette
    yy, xx = np.ogrid[-1.0:1.0:complex(h), -1.0:1.0:complex(w)]
    r2 = np.clip(xx * xx + yy * yy, 0.0, 2.0).astype(np.float32)
    if rng.random() < 0.70:
        lin_b = cv2.GaussianBlur(lin, (3, 3), float(rng.uniform(0.45, 0.85)))
        mw = (np.clip((r2 - 0.15) / 1.1, 0.0, 1.0)[..., None] * float(rng.uniform(0.35, 0.75))).astype(np.float32)
        lin = lin * (1.0 - mw) + lin_b * mw

    cx, cy = rng.uniform(-0.6, 0.6, size=2)
    sx, sy = rng.uniform(0.30, 0.75, size=2)
    floor = float(rng.uniform(0.28, 0.62))
    peak = float(rng.uniform(1.35, 2.45))
    vig = float(rng.uniform(0.10, 0.28)) if domain == "lijing" else float(rng.uniform(0.18, 0.50))
    spot = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)).astype(np.float32)
    illum_mask = (floor + (peak - floor) * spot) * np.exp(-vig * r2)
    illum_mask = np.maximum(illum_mask, 0.30 * float(illum_mask.mean()))

    # Sample target luminance distribution
    u_bin = rng.random()
    if u_bin < 0.36:
        y_target = float(rng.uniform(4.5, 16.0))
    elif u_bin < 0.74:
        y_target = float(rng.uniform(16.0, 34.0))
    elif u_bin < 0.92:
        y_target = float(rng.uniform(34.0, 60.0))
    else:
        y_target = float(rng.uniform(60.0, 95.0))

    base_lin = lin * illum_mask[:, :, None]
    # WDR highlight soft-knee compression (keeps lamp/screen cores bright in dark rooms!)
    k_wdr = float(rng.uniform(0.15, 0.60))
    base_lin = (base_lin * (1.0 + k_wdr)) / (1.0 + k_wdr * base_lin)

    base_y_lin = float((0.299 * base_lin[..., 0] + 0.587 * base_lin[..., 1] + 0.114 * base_lin[..., 2]).mean())
    target_y_lin = float(srgb_to_linear(np.array(y_target / 255.0, dtype=np.float32)))
    lin_gain = float(np.clip(target_y_lin / max(base_y_lin, 1e-5), 1e-4, 1.0))

    # Preserve bright self-luminous sources (monitors / car headlights > 0.88 in GT) during darkening
    gt_y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    emissive = np.clip((gt_y - 0.86) / 0.13, 0.0, 1.0)[..., None] if rng.random() < 0.55 else 0.0
    signal = np.clip(base_lin * lin_gain * (1.0 - emissive) + lin * emissive * float(rng.uniform(0.75, 1.0)), 0.0, 1.0)
    srgb = linear_to_srgb(signal) * 255.0

    # Apply measured domain dark AWB color cast (Lijing dark magenta OR Vehicle AVM dark green)
    y_px = 0.299 * srgb[..., 0] + 0.587 * srgb[..., 1] + 0.114 * srgb[..., 2]
    rg_c = np.interp(y_px, cal["y_knots"], cal["awb_RG"]).astype(np.float32)
    bg_c = np.interp(y_px, cal["y_knots"], cal["awb_BG"]).astype(np.float32)
    c_str = float(rng.uniform(0.60, 1.15))
    rg_eff = 1.0 + (rg_c - 1.0) * c_str * float(rng.uniform(0.90, 1.10))
    bg_eff = 1.0 + (bg_c - 1.0) * c_str * float(rng.uniform(0.90, 1.10))
    if domain == "lijing":
        r_s = srgb[..., 0] * np.clip(rg_eff, 0.85, 1.85)
        g_s = srgb[..., 1]
        b_s = srgb[..., 2] * np.clip(bg_eff, 0.85, 1.90)
        y_after = 0.299 * r_s + 0.587 * g_s + 0.114 * b_s
        y_sc = np.clip(y_px / np.maximum(y_after, 1e-3), 0.65, 1.25)
        srgb = np.clip(np.stack([r_s * y_sc, g_s * y_sc, b_s * y_sc], axis=-1), 0.0, 255.0)
    else:
        srgb[..., 0] = np.clip(srgb[..., 0] * np.clip(rg_eff, 0.35, 1.06), 0.0, 255.0)
        srgb[..., 2] = np.clip(srgb[..., 2] * np.clip(bg_eff, 0.30, 1.06), 0.0, 255.0)

    y_clean = 0.299 * srgb[..., 0] + 0.587 * srgb[..., 1] + 0.114 * srgb[..., 2]
    sig_y = np.interp(y_clean, cal["y_knots"], cal["sig_Y"]).astype(np.float32)
    sig_cb = np.interp(y_clean, cal["y_knots"], cal["sig_Cb"]).astype(np.float32)
    sig_cr = np.interp(y_clean, cal["y_knots"], cal["sig_Cr"]).astype(np.float32)

    if stage4_2dnr:
        noisy_srgb = apply_onchip_2dnr_smear(srgb, sig_y, sig_cb, sig_cr, cal, y_target, rng, use_real_bank=True)
    else:
        # Ablation control: naive pixel-wise i.i.d. Gaussian noise without 2DNR smear or clump noise
        ny = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32) * sig_y
        ncb = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32) * sig_cb
        ncr = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32) * sig_cr
        nr = ny + 1.402 * ncr
        ng = ny - 0.344136 * ncb - 0.714136 * ncr
        nb = ny + 1.772 * ncb
        noisy_srgb = np.clip(srgb + np.stack([nr, ng, nb], axis=-1), 0.0, 255.0)

    if domain == "lijing":
        return yuv422_quantize(noisy_srgb)
    u8 = nv12_quantize(noisy_srgb)
    if domain != "lijing" and y_target > 28.0 and rng.random() < 0.35:
        buf = io.BytesIO()
        Image.fromarray(u8).save(buf, format="JPEG", quality=int(rng.integers(72, 93)), subsampling=2)
        u8 = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    return u8


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    dummy = rng.integers(30, 220, size=(384, 384, 3), dtype=np.uint8)
    out_lijing = synthesize_post_isp_lowlight(dummy, rng, domain="lijing", stage4_2dnr=True)
    out_avm = synthesize_post_isp_lowlight(dummy, rng, domain="avm_sa8255", stage4_2dnr=True)
    print("Stage-4 sanity check OK:", out_lijing.shape, out_lijing.dtype, out_avm.shape, out_avm.dtype)
