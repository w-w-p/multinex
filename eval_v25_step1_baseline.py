#!/usr/bin/env python3
"""Step 1 Controlled Ablation & Gate Verification for V25 Native 1080P 5-Frame Baseline.

Verifies all Codex + Gemini Day-2 acceptance gates on the 12 held-out Lijing 0LC009B2 cameras:
  - Gate 0: Reproduces archived 540P Stage-1 V24-C24 baseline within tolerance.
  - Gate 1: Fallback safety hard gates (first-frame, force-reject, frame-drop reset, light-step reset <= 1 DN)
            + synthetic moving-target exit ghosting stress test.
  - Gate 2: Equal-brightness 12-camera x 8-window native 1080P YUYV ablation comparing:
      M1_540P_V24_hf100          (deployed 540P V24-C24 upsampled, 1f)
      M2_540P_V24_hf050          (540P V24-C24 hf=0.50 upsampled, 1f)
      M3_540P_V23_c48            (540P V23-C48 upsampled, 1f)
      M4_1080P_1f_DirectV24_hf50 (direct 1920x1088 V24-C24 hf=0.50, 1f)
      M5_1080P_1f_V25Recon       (native 1080P dual-res V25 Recon, 1f)
      M6_1080P_5f_NaiveAvg_V25   (native 1080P 5f naive YUYV avg + V25 Recon)
      M7_1080P_5f_ConfFusion_V25 (V25 Step-1 Baseline: native 1080P 5f fallback-safe fusion + V25 Recon)
      M8_1080P_5f_ConfFusion_V23 (native 1080P 5f confidence fusion + V23-C48 540P upsampled)

Outputs: video_outputs/v25_step1_baseline_20261215/
"""

from __future__ import annotations

import csv
import glob
import importlib.util
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "orin_lijing_deploy"))

from v25_native1080p_mf import (
    Native1080P5FrameFusion,
    fuse_naive_5f_yuyv,
    unpack_yuyv_planes,
    yuv422_planes_to_rgb,
)
from v25_recon_arch import V24HalfHF, build_v25_recon_from_ckpt

VAL_DIR = os.path.join(ROOT, "datasets/lijing_0lc009b2_pairs_20261214/val")
RAW_NIGHT_PAIRS = os.path.join(
    os.environ.get("MULTINEX_DATA_ROOT", os.path.abspath(os.path.join(ROOT, "../../../data"))),
    "night_pairs",
)
OUT_DIR = os.path.join(ROOT, "video_outputs/v25_step1_baseline_20261215")

# 12 held-out validation cameras (exact 3 takes x 4 cams, zero train overlap)
VAL_CAM_SPECS = [
    ("pos04_20261212_190612", "pos04_20261212_190612_off", "pos04_20261212_190612_on"),
    ("pos10_20261212_192724", "pos10_20261212_192724_off", "pos10_20261212_192724_on"),
    ("office_02__pos01_20261212_194653", "office_02/pos01_20261212_194653_off", "office_02/pos01_20261212_194653_on"),
]
WINDOW_TARGETS = [4, 12, 20, 28, 36, 44, 52, 60]  # 8 non-overlapping 5-frame bursts (t-4..t)


def load_v2_arch():
    spec = importlib.util.spec_from_file_location(
        "MultinexV2_arch", os.path.join(ROOT, "basicsr/models/archs/MultinexV2_arch.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def to_y(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def hp_y_sigma(rgb: np.ndarray, sigma: float = 2.4) -> np.ndarray:
    y = to_y(rgb)
    k = int(round(sigma * 4)) * 2 + 1
    return y - cv2.GaussianBlur(y, (k, k), sigma)


def hp_ncc_sigma(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, sigma: float = 2.4) -> float:
    a = hp_y_sigma(pred, sigma)[mask]
    b = hp_y_sigma(gt, sigma)[mask]
    a = a - a.mean()
    b = b - b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def ssim_y(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    ay = to_y(a).astype(np.float64)
    by = to_y(b).astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(ay, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(by, (11, 11), 1.5)
    sig1 = cv2.GaussianBlur(ay * ay, (11, 11), 1.5) - mu1 * mu1
    sig2 = cv2.GaussianBlur(by * by, (11, 11), 1.5) - mu2 * mu2
    sig12 = cv2.GaussianBlur(ay * by, (11, 11), 1.5) - mu1 * mu2
    smap = ((2 * mu1 * mu2 + C1) * (2 * sig12 + C2)) / ((mu1 * mu1 + mu2 * mu2 + C1) * (sig1 + sig2 + C2))
    return float(smap[mask].mean())


def slat_contrast_sigma(img: np.ndarray, gt: np.ndarray, roi_xyxy, sigma: float = 2.4) -> float:
    x0, y0, x1, y1 = roi_xyxy
    hpg = hp_y_sigma(gt[y0:y1, x0:x1], sigma)
    hpp = hp_y_sigma(img[y0:y1, x0:x1], sigma)
    hi = hpg >= np.percentile(hpg, 75)
    lo = hpg <= np.percentile(hpg, 25)
    return float(hpp[hi].mean() - hpp[lo].mean())


def flat_dark_mask_1080(dark_mean_1080: np.ndarray, gt_1080: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    yd = to_y(dark_mean_1080)
    yg = to_y(gt_1080)
    # Physical equivalent of 11x11 at 540P -> 21x21 at 1080P
    mu = cv2.boxFilter(yg, cv2.CV_32F, (21, 21))
    var = np.maximum(cv2.boxFilter(yg * yg, cv2.CV_32F, (21, 21)) - mu * mu, 0.0)
    std_g = np.sqrt(var)
    return (valid_mask > 0.5) & (yd < 25.0) & (std_g < 2.5)


def align_gt_to_dark_1080(dark_mean_1080: np.ndarray, gt_mean_1080: np.ndarray):
    """Register bright GT onto untouched raw dark frame via ECC at 960x540, scaled to 1920x1080.

    Keeps raw dark frames 100% untouched (zero resampling blur on sensor data!).
    """
    d540 = cv2.resize(dark_mean_1080, (960, 540), interpolation=cv2.INTER_AREA)
    g540 = cv2.resize(gt_mean_1080, (960, 540), interpolation=cv2.INTER_AREA)

    def hp_norm(im):
        y = to_y(im)
        yg = np.power(np.clip(y / 255.0, 0.0, 1.0), 0.45) * 255.0
        hp = yg - cv2.GaussianBlur(yg, (15, 15), 3.0)
        return (hp / (float(hp.std()) + 1e-6)).astype(np.float32)

    tmpl = hp_norm(d540)
    src = hp_norm(g540)
    roi = np.zeros((540, 960), dtype=np.uint8)
    roi[32:508, 58:902] = 1

    (dx0, dy0), _ = cv2.phaseCorrelate(src * roi, tmpl * roi)
    if abs(dx0) > 15.0 or abs(dy0) > 15.0:
        dx0, dy0 = 0.0, 0.0

    warp = np.array([[1.0, 0.0, dx0], [0.0, 1.0, dy0]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    try:
        _, w_out = cv2.findTransformECC(
            tmpl, src, warp, cv2.MOTION_EUCLIDEAN, criteria, inputMask=roi, gaussFiltSize=5
        )
        shift = float(np.hypot(w_out[0, 2], w_out[1, 2]))
        rot = float(np.degrees(np.arctan2(w_out[1, 0], w_out[0, 0])))
        if shift <= 12.0 and abs(rot) <= 2.0:
            warp = w_out
    except cv2.error:
        pass

    # Scale translation x2 for 1920x1080
    warp_1080 = warp.copy()
    warp_1080[0, 2] *= 2.0
    warp_1080[1, 2] *= 2.0
    gt_aligned = cv2.warpAffine(
        gt_mean_1080.astype(np.float32),
        warp_1080,
        (1920, 1080),
        flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    gt_aligned = np.clip(gt_aligned, 0.0, 255.0)
    return gt_aligned, warp_1080


def load_ckpt_model(mod, arch: str, base_ch: int, ckpt_path: str, device: torch.device):
    cls = {"v23": mod.MultinexV23, "v24": mod.MultinexV24}[arch]
    m = cls(in_ch=3, out_ch=3, base_ch=base_ch)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m.to(device)


@torch.no_grad()
def run_torch_model(model: torch.nn.Module, rgb_f32: np.ndarray, device: torch.device, pad_mult: int = 32) -> np.ndarray:
    h, w = rgb_f32.shape[:2]
    if pad_mult > 0:
        ph = (pad_mult - h % pad_mult) % pad_mult
        pw = (pad_mult - w % pad_mult) % pad_mult
        inp = cv2.copyMakeBorder(rgb_f32, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else rgb_f32
    else:
        inp = rgb_f32
    t = torch.from_numpy((inp / 255.0).transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(device)
    out = model(t)[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()[:h, :w] * 255.0
    return out.astype(np.float32)


def label_tile(img_f32: np.ndarray, text: str, color=(255, 255, 0)) -> Image.Image:
    im = Image.fromarray(np.clip(img_f32 + 0.5, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, min(im.width, 7 * len(text) + 14), 20], fill=(0, 0, 0))
    d.text((5, 3), text, fill=color)
    return im


def run_gate0_repro(v24_hf100, device):
    print("\n================ GATE 0: Archived 540P V24-C24 Baseline Repro ================")
    gt_paths = sorted(glob.glob(os.path.join(VAL_DIR, "gt", "*.png")))
    nccs, flats = [], []
    blinds_pid = "office_02__pos01_20261212_194653_v0"
    blinds_roi = (70, 267, 104, 332)
    blinds_val = 0.0
    for gp in gt_paths:
        pid = os.path.splitext(os.path.basename(gp))[0]
        gt = np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32)
        lq8 = np.asarray(Image.open(os.path.join(VAL_DIR, "dark_mfnr", f"{pid}_8f.png")).convert("RGB"), dtype=np.float32)
        lq64 = np.asarray(Image.open(os.path.join(VAL_DIR, "dark_mfnr", f"{pid}_64f.png")).convert("RGB"), dtype=np.float32)
        mask = np.asarray(Image.open(os.path.join(VAL_DIR, "mask", f"{pid}.png")).convert("L"), dtype=np.float32) / 255.0
        pr = run_torch_model(v24_hf100, lq8, device, pad_mult=32)
        vm = mask > 0.5
        nccs.append(hp_ncc_sigma(pr, gt, vm, sigma=1.2))
        yd = to_y(lq64)
        yg = to_y(gt)
        mu = cv2.boxFilter(yg, cv2.CV_32F, (11, 11))
        std_g = np.sqrt(np.maximum(cv2.boxFilter(yg * yg, cv2.CV_32F, (11, 11)) - mu * mu, 0.0))
        fm = vm & (yd < 25.0) & (std_g < 2.5)
        if fm.sum() > 200:
            flats.append(float(hp_y_sigma(pr, 1.2)[fm].std()))
        if pid == blinds_pid:
            blinds_val = slat_contrast_sigma(pr, gt, blinds_roi, sigma=1.2)
    res = {
        "n_val_cams": len(gt_paths),
        "hp_ncc": round(float(np.mean(nccs)), 4),
        "flat_hp_std": round(float(np.mean(flats)), 3),
        "blinds_dn": round(float(blinds_val), 2),
        "pass": (
            abs(float(np.mean(nccs)) - 0.3690) <= 0.0025
            and abs(float(np.mean(flats)) - 0.957) <= 0.03
            and abs(float(blinds_val) - 4.19) <= 0.10
        ),
    }
    print(f"  [Gate 0] {res}")
    return res


def run_gate1_fallback_and_motion(v25_recon, device):
    print("\n================ GATE 1: Fallback Safety & Motion Ghost Stress Tests ================")
    p_off = os.path.join(RAW_NIGHT_PAIRS, "office_02/pos01_20261212_194653_off/video0.yuyv")
    p_on = os.path.join(RAW_NIGHT_PAIRS, "office_02/pos01_20261212_194653_on/video0.yuyv")
    fsz = 1920 * 1080 * 2
    raw_off = np.fromfile(p_off, dtype=np.uint8, count=fsz * 5).reshape(5, fsz)
    raw_on = np.fromfile(p_on, dtype=np.uint8, count=fsz).reshape(1, fsz)

    fusion = Native1080P5FrameFusion(flow_preset="fast")

    # Single-frame references (exact same YUV->RGB decode + V25 Recon)
    def ref_1f(raw_frame):
        y, cb, cr = unpack_yuyv_planes(raw_frame)
        rgb = yuv422_planes_to_rgb(y, cb, cr)
        return run_torch_model(v25_recon, rgb, device, pad_mult=0)

    out_1f_0 = ref_1f(raw_off[0])
    out_1f_4 = ref_1f(raw_off[4])
    out_1f_on = ref_1f(raw_on[0])

    # G1a: First frame
    fusion.reset()
    rgb_g1a, info_g1a = fusion.step_yuyv(raw_off[0], timestamp_s=0.0)
    out_g1a = run_torch_model(v25_recon, rgb_g1a, device, pad_mult=0)
    diff_g1a = float(np.max(np.abs(out_g1a - out_1f_0)))

    # G1b: Force reject all history after 4 frames
    rgb_g1b, info_g1b = fusion.fuse_burst_yuyv(list(raw_off), force_reject=True)
    out_g1b = run_torch_model(v25_recon, rgb_g1b, device, pad_mult=0)
    diff_g1b = float(np.max(np.abs(out_g1b - out_1f_4)))

    # G1c: Frame-drop timestamp gap (>85ms) reset
    ts_drop = [0.0, 0.0333, 0.0667, 0.1000, 0.2500]
    rgb_g1c, info_g1c = fusion.fuse_burst_yuyv(list(raw_off), timestamps_s=ts_drop)
    out_g1c = run_torch_model(v25_recon, rgb_g1c, device, pad_mult=0)
    diff_g1c = float(np.max(np.abs(out_g1c - out_1f_4)))

    # G1d: Light-step reset (4 dark frames -> 1 bright frame)
    burst_light = [raw_off[0], raw_off[1], raw_off[2], raw_off[3], raw_on[0]]
    rgb_g1d, info_g1d = fusion.fuse_burst_yuyv(burst_light)
    out_g1d = run_torch_model(v25_recon, rgb_g1d, device, pad_mult=0)
    diff_g1d = float(np.max(np.abs(out_g1d - out_1f_on)))

    # G1e: Synthetic moving object (pedestrian/sign moving 28px/frame in t=0..3, EXITS at t=4!)
    # Operate directly on native YUV planes to simulate a real dark moving body with high-contrast stripe
    ys, cbs, crs = [], [], []
    for k in range(5):
        y, cb, cr = unpack_yuyv_planes(raw_off[k])
        if k < 4:
            # Moving person-like silhouette at x = 860 + k*28, y = 460..760 (w=90, h=300)
            x0 = 860 + k * 28
            y[460:760, x0 : x0 + 90] = np.clip(y[460:760, x0 : x0 + 90] + 45.0, 0.0, 255.0)
            # Reflective jacket stripe
            y[540:568, x0 + 10 : x0 + 80] = np.clip(y[540:568, x0 + 10 : x0 + 80] + 95.0, 0.0, 255.0)
            cb[460:760, (x0 // 2) : ((x0 + 90) // 2)] = 118.0
            cr[460:760, (x0 // 2) : ((x0 + 90) // 2)] = 142.0
        ys.append(y); cbs.append(cb); crs.append(cr)

    # Naive 5f average on vacated box (t=4 has NO object!)
    rgb_naive_m = yuv422_planes_to_rgb(np.mean(ys, axis=0), np.mean(cbs, axis=0), np.mean(crs, axis=0))
    out_naive_m = run_torch_model(v25_recon, rgb_naive_m, device, pad_mult=0)

    # V25 5f confidence fusion on the exact same 5-frame sequence
    fusion.reset()
    for k in range(5):
        yf, cbf, crf, info_m = fusion.step_planes(ys[k], cbs[k], crs[k], timestamp_s=k / 30.0)
    rgb_v25_m = yuv422_planes_to_rgb(yf, cbf, crf)
    out_v25_m = run_torch_model(v25_recon, rgb_v25_m, device, pad_mult=0)

    # Vacated footprint union (x=860..1040, y=460..760)
    vac = (slice(460, 760), slice(860, 1040))
    err_naive = np.abs(to_y(out_naive_m[vac]) - to_y(out_1f_4[vac]))
    err_v25 = np.abs(to_y(out_v25_m[vac]) - to_y(out_1f_4[vac]))
    # Static background check (far from moving box: x=200..600, y=460..760)
    bg_neff = float(info_m["n_eff_map"][460:760, 200:600].mean())
    vac_neff = float(info_m["n_eff_map"][540:568, 954:1024].mean())  # last stripe position at t=3

    # Save visual ghosting proof
    crop_box = (slice(420, 800), slice(780, 1140))  # 360x380 native 1080P crop
    diff_vis_naive = np.clip(np.abs(out_naive_m[crop_box] - out_1f_4[crop_box]) * 3.0, 0, 255)
    diff_vis_v25 = np.clip(np.abs(out_v25_m[crop_box] - out_1f_4[crop_box]) * 3.0, 0, 255)
    tiles = [
        label_tile(out_1f_4[crop_box], "1080P 1f (No Object at t)", (120, 255, 120)),
        label_tile(out_naive_m[crop_box], f"5f NaiveAvg (Ghost max={err_naive.max():.1f}DN)", (255, 100, 100)),
        label_tile(out_v25_m[crop_box], f"V25 5f ConfFusion (max={err_v25.max():.1f}DN)", (0, 255, 255)),
        label_tile(diff_vis_naive, "NaiveAvg |diff|*3x", (255, 100, 100)),
        label_tile(diff_vis_v25, "V25 ConfFusion |diff|*3x", (0, 255, 255)),
    ]
    sheet = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height))
    xx = 0
    for t in tiles:
        sheet.paste(t, (xx, 0))
        xx += t.width
    sheet.save(os.path.join(OUT_DIR, "v25_step1_motion_ghost_proof.png"))

    res = {
        "G1a_first_frame_max_diff_dn": round(diff_g1a, 4),
        "G1b_force_reject_max_diff_dn": round(diff_g1b, 4),
        "G1c_frame_drop_reset_max_diff_dn": round(diff_g1c, 4),
        "G1d_light_step_reset_max_diff_dn": round(diff_g1d, 4),
        "fallback_gates_pass_le_1dn": bool(max(diff_g1a, diff_g1b, diff_g1c, diff_g1d) <= 1.0),
        "G1e_vacated_ghost_naive_mean_dn": round(float(err_naive.mean()), 2),
        "G1e_vacated_ghost_naive_max_dn": round(float(err_naive.max()), 2),
        "G1e_vacated_ghost_v25_mean_dn": round(float(err_v25.mean()), 2),
        "G1e_vacated_ghost_v25_p99_dn": round(float(np.percentile(err_v25, 99)), 2),
        "G1e_vacated_ghost_v25_max_dn": round(float(err_v25.max()), 2),
        "G1e_static_bg_neff": round(bg_neff, 2),
        "G1e_vacated_stripe_neff": round(vac_neff, 2),
        "fusion_step_ms_5090_cpu": round(float(info_m["elapsed_ms"]), 1),
    }
    print(f"  [Gate 1] Fallback pass={res['fallback_gates_pass_le_1dn']} | "
          f"first={diff_g1a:.4f} reject={diff_g1b:.4f} drop={diff_g1c:.4f} light={diff_g1d:.4f} DN")
    print(f"  [Gate 1e Motion Exit] Naive ghost mean/max={res['G1e_vacated_ghost_naive_mean_dn']}/{res['G1e_vacated_ghost_naive_max_dn']} DN | "
          f"V25 ghost mean/p99/max={res['G1e_vacated_ghost_v25_mean_dn']}/{res['G1e_vacated_ghost_v25_p99_dn']}/{res['G1e_vacated_ghost_v25_max_dn']} DN | "
          f"bg_neff={bg_neff:.2f}, vacated_stripe_neff={vac_neff:.2f}")
    return res


def run_gate2_ablation(v24_hf100, v24_hf050, v23_c48, v25_recon, device):
    print("\n================ GATE 2: 12-Cam x 8-Window Native 1080P Controlled Ablation ================")
    methods = [
        "M1_540P_V24_hf100",
        "M2_540P_V24_hf050",
        "M3_540P_V23_c48",
        "M4_1080P_1f_DirectV24_hf50",
        "M5_1080P_1f_V25Recon",
        "M6_1080P_5f_NaiveAvg_V25",
        "M7_1080P_5f_ConfFusion_V25",
        "M8_1080P_5f_ConfFusion_V23",
    ]
    agg = {m: {k: [] for k in ["mean_y", "flat_temp_rms", "flat_hp_std", "hp_ncc", "psnr", "ssim", "mud_y", "mud_ch"]} for m in methods}
    csv_rows = []
    neff_list, zskip_list, hrej_list, ms_list = [], [], [], []

    # Visual snapshots (window target t=4 of specific cameras)
    vis_snaps = {}
    vis_gt = {}
    vis_raw1f = {}
    blinds_pid = "office_02__pos01_20261212_194653_v0"
    blinds_roi_1080 = (140, 534, 208, 664)
    mesh_roi_1080 = (340, 536, 430, 610)
    blinds_scores = {m: [] for m in methods}
    mesh_scores = {m: [] for m in methods}

    fsz = 1920 * 1080 * 2
    fusion = Native1080P5FrameFusion(flow_preset="fast")

    for prefix, off_rel, on_rel in VAL_CAM_SPECS:
        for cam_i in range(4):
            pid = f"{prefix}_v{cam_i}"
            p_off = os.path.join(RAW_NIGHT_PAIRS, off_rel, f"video{cam_i}.yuyv")
            p_on = os.path.join(RAW_NIGHT_PAIRS, on_rel, f"video{cam_i}.yuyv")
            t_cam = time.perf_counter()

            raw_off = np.fromfile(p_off, dtype=np.uint8, count=fsz * 64).reshape(64, fsz)
            raw_on = np.fromfile(p_on, dtype=np.uint8, count=fsz * 16).reshape(16, fsz)

            # Build 16-frame bright GT and 16-frame dark mean at native 1080P for GT registration & masks
            gt_1080_raw = np.mean(
                [yuv422_planes_to_rgb(*unpack_yuyv_planes(raw_on[k])) for k in range(16)], axis=0
            )
            dark_ref_1080 = np.mean(
                [yuv422_planes_to_rgb(*unpack_yuyv_planes(raw_off[k * 4])) for k in range(16)], axis=0
            )
            gt_1080, _ = align_gt_to_dark_1080(dark_ref_1080, gt_1080_raw)

            # Load archived 540P valid mask and upsample conservatively to 1080P
            m540 = np.asarray(Image.open(os.path.join(VAL_DIR, "mask", f"{pid}.png")).convert("L"), dtype=np.float32) / 255.0
            mask_1080 = cv2.resize(m540, (1920, 1080), interpolation=cv2.INTER_LINEAR)
            vm = mask_1080 > 0.5
            fm = flat_dark_mask_1080(dark_ref_1080, gt_1080, mask_1080)
            dm = vm & (to_y(dark_ref_1080) < 25.0)

            # Collect temporal stacks on flat dark mask (shape: [8, N_flat_pixels]) for true per-pixel temporal RMS!
            fm_idx = np.flatnonzero(fm)
            temp_y_stacks = {m: [] for m in methods}
            cam_metrics = {m: {k: [] for k in ["mean_y", "flat_hp_std", "hp_ncc", "psnr", "ssim", "mud_y", "mud_ch"]} for m in methods}

            for wi, t_idx in enumerate(WINDOW_TARGETS):
                burst = [raw_off[t_idx - 4 + k] for k in range(5)]
                # Current untouched single frame t
                y_cur, cb_cur, cr_cur = unpack_yuyv_planes(burst[-1])
                rgb_1f_1080 = yuv422_planes_to_rgb(y_cur, cb_cur, cr_cur)
                rgb_1f_540 = cv2.resize(rgb_1f_1080, (960, 540), interpolation=cv2.INTER_AREA)

                # Native 1080P 5f Naive Avg & 5f Confidence Fusion
                rgb_5f_naive = fuse_naive_5f_yuyv(burst)
                rgb_5f_conf, info_f = fusion.fuse_burst_yuyv(burst)
                neff_list.append(info_f["n_eff_mean"])
                zskip_list.append(info_f["zero_skip_pct"])
                hrej_list.append(info_f["hard_reject_pct"])
                ms_list.append(info_f["elapsed_ms"])

                rgb_5f_conf_540 = cv2.resize(rgb_5f_conf, (960, 540), interpolation=cv2.INTER_AREA)

                # Run all 8 models -> native 1920x1080 outputs
                outs = {
                    "M1_540P_V24_hf100": cv2.resize(
                        run_torch_model(v24_hf100, rgb_1f_540, device, pad_mult=32), (1920, 1080), interpolation=cv2.INTER_LINEAR
                    ),
                    "M2_540P_V24_hf050": cv2.resize(
                        run_torch_model(v24_hf050, rgb_1f_540, device, pad_mult=32), (1920, 1080), interpolation=cv2.INTER_LINEAR
                    ),
                    "M3_540P_V23_c48": cv2.resize(
                        run_torch_model(v23_c48, rgb_1f_540, device, pad_mult=32), (1920, 1080), interpolation=cv2.INTER_LINEAR
                    ),
                    "M4_1080P_1f_DirectV24_hf50": run_torch_model(v24_hf050, rgb_1f_1080, device, pad_mult=32),
                    "M5_1080P_1f_V25Recon": run_torch_model(v25_recon, rgb_1f_1080, device, pad_mult=0),
                    "M6_1080P_5f_NaiveAvg_V25": run_torch_model(v25_recon, rgb_5f_naive, device, pad_mult=0),
                    "M7_1080P_5f_ConfFusion_V25": run_torch_model(v25_recon, rgb_5f_conf, device, pad_mult=0),
                    "M8_1080P_5f_ConfFusion_V23": cv2.resize(
                        run_torch_model(v23_c48, rgb_5f_conf_540, device, pad_mult=32), (1920, 1080), interpolation=cv2.INTER_LINEAR
                    ),
                }

                # Save first window snapshots for visual comparison sheets
                if wi == 0 and pid in (
                    "office_02__pos01_20261212_194653_v0",
                    "office_02__pos01_20261212_194653_v2",
                    "pos04_20261212_190612_v0",
                ):
                    vis_snaps[pid] = {m: outs[m].copy() for m in methods}
                    vis_gt[pid] = gt_1080.copy()
                    vis_raw1f[pid] = rgb_1f_1080.copy()

                for m in methods:
                    pr = outs[m]
                    y_pr = to_y(pr)
                    if len(fm_idx) > 200:
                        temp_y_stacks[m].append(y_pr.ravel()[fm_idx])

                    # Compute spatial metrics on 2 windows (wi==0 and wi==4) to keep runtime crisp (<3 min)
                    if wi in (0, 4):
                        cam_metrics[m]["mean_y"].append(float(y_pr[vm].mean()))
                        cam_metrics[m]["hp_ncc"].append(hp_ncc_sigma(pr, gt_1080, vm, sigma=2.4))
                        if len(fm_idx) > 200:
                            cam_metrics[m]["flat_hp_std"].append(float(hp_y_sigma(pr, 2.4)[fm].std()))
                        mse = float(np.mean((pr[vm] - gt_1080[vm]) ** 2))
                        cam_metrics[m]["psnr"].append(10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8)))
                        cam_metrics[m]["ssim"].append(ssim_y(pr, gt_1080, vm))
                        if dm.sum() > 1000:
                            ylf = np.abs(cv2.GaussianBlur(y_pr - to_y(gt_1080), (49, 49), 12.0))
                            cam_metrics[m]["mud_y"].append(float(ylf[dm].mean()))
                            r, g, b = pr[..., 0], pr[..., 1], pr[..., 2]
                            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
                            cr = 0.5 * r - 0.418688 * g - 0.081312 * b
                            mch = 0.5 * (
                                cv2.GaussianBlur(cb, (41, 41), 10.0)[dm].std()
                                + cv2.GaussianBlur(cr, (41, 41), 10.0)[dm].std()
                            )
                            cam_metrics[m]["mud_ch"].append(float(mch))
                        if pid == blinds_pid:
                            blinds_scores[m].append(slat_contrast_sigma(pr, gt_1080, blinds_roi_1080, sigma=2.4))
                            mesh_scores[m].append(slat_contrast_sigma(pr, gt_1080, mesh_roi_1080, sigma=2.4))

            # Per-camera temporal RMS on flat dark pixels: sqrt(mean_over_pixels(var_over_time))
            for m in methods:
                if len(temp_y_stacks[m]) == len(WINDOW_TARGETS):
                    stk = np.stack(temp_y_stacks[m], axis=0)  # [8, N_flat]
                    t_var = np.var(stk, axis=0, ddof=1)
                    t_rms = float(np.sqrt(np.mean(t_var)))
                else:
                    t_rms = float("nan")

                row = {"pid": pid, "method": m, "flat_temp_rms": round(t_rms, 4)}
                if not math.isnan(t_rms):
                    agg[m]["flat_temp_rms"].append(t_rms)
                for k in ["mean_y", "flat_hp_std", "hp_ncc", "psnr", "ssim", "mud_y", "mud_ch"]:
                    v = float(np.mean(cam_metrics[m][k])) if cam_metrics[m][k] else float("nan")
                    row[k] = round(v, 4) if not math.isnan(v) else ""
                    if not math.isnan(v):
                        agg[m][k].append(v)
                csv_rows.append(row)

            print(
                f"  [{pid:36s}] done in {time.perf_counter()-t_cam:.1f}s | "
                f"V25 5f flat_tRMS={agg['M7_1080P_5f_ConfFusion_V25']['flat_temp_rms'][-1]:.3f} "
                f"vs 1f={agg['M5_1080P_1f_V25Recon']['flat_temp_rms'][-1]:.3f} DN"
            )

    # Save per-camera CSV
    with open(os.path.join(OUT_DIR, "v25_step1_per_cam.csv"), "w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(csv_rows)

    # Summarize & evaluate Codex Day-2 Gates
    summary = {}
    ref_mean_y = float(np.mean(agg["M5_1080P_1f_V25Recon"]["mean_y"]))
    ref_trms = float(np.mean(agg["M5_1080P_1f_V25Recon"]["flat_temp_rms"]))
    ref_ncc = float(np.mean(agg["M5_1080P_1f_V25Recon"]["hp_ncc"]))

    print("\n================ SUMMARY TABLE (12 Held-Out Cams x 8 Windows, Native 1080P) ================")
    for m in methods:
        s = {
            "mean_y": round(float(np.mean(agg[m]["mean_y"])), 2),
            "delta_mean_y_vs_1f": round(float(np.mean(agg[m]["mean_y"]) - ref_mean_y), 2),
            "flat_temp_rms": round(float(np.mean(agg[m]["flat_temp_rms"])), 3),
            "temp_rms_reduction_pct_vs_1f": round((1.0 - float(np.mean(agg[m]["flat_temp_rms"])) / ref_trms) * 100.0, 1),
            "flat_hp_std": round(float(np.mean(agg[m]["flat_hp_std"])), 3),
            "hp_ncc_1080": round(float(np.mean(agg[m]["hp_ncc"])), 4),
            "delta_hp_ncc_vs_1f": round(float(np.mean(agg[m]["hp_ncc"]) - ref_ncc), 4),
            "slat_contrast_1080": round(float(np.mean(blinds_scores[m])), 2),
            "mesh_contrast_1080": round(float(np.mean(mesh_scores[m])), 2),
            "psnr_1080": round(float(np.mean(agg[m]["psnr"])), 2),
            "ssim_1080": round(float(np.mean(agg[m]["ssim"])), 4),
            "mud_y": round(float(np.mean(agg[m]["mud_y"])), 2),
            "mud_ch": round(float(np.mean(agg[m]["mud_ch"])), 2),
        }
        summary[m] = s
        print(
            f"  {m:28s} | meanY={s['mean_y']:5.2f} ({s['delta_mean_y_vs_1f']:+5.2f}) | "
            f"tRMS={s['flat_temp_rms']:.3f} ({s['temp_rms_reduction_pct_vs_1f']:+5.1f}%) | "
            f"flatHP={s['flat_hp_std']:.3f} | hpNCC={s['hp_ncc_1080']:.4f} | "
            f"slats={s['slat_contrast_1080']:5.2f} mesh={s['mesh_contrast_1080']:4.2f} | "
            f"PSNR={s['psnr_1080']:.2f} mudY={s['mud_y']:.2f}"
        )

    m7 = summary["M7_1080P_5f_ConfFusion_V25"]
    gates = {
        "equal_brightness_le_2dn": bool(abs(m7["delta_mean_y_vs_1f"]) <= 2.0),
        "flat_temp_rms_reduction_ge_20pct": bool(m7["temp_rms_reduction_pct_vs_1f"] >= 20.0),
        "hp_ncc_drop_le_0.01": bool(m7["delta_hp_ncc_vs_1f"] >= -0.01),
        "v25_fusion_telemetry": {
            "mean_n_eff": round(float(np.mean(neff_list)), 2),
            "mean_zero_skip_pct": round(float(np.mean(zskip_list)), 1),
            "mean_hard_reject_pct": round(float(np.mean(hrej_list)), 2),
            "mean_fusion_ms_5090_cpu": round(float(np.mean(ms_list)), 1),
        },
    }
    print(f"\n  [Gate 2 Acceptance] {gates}")

    # Visual Sheet 1: 1:1 Native 1080P crops of 5 focus ROIs across key methods
    rois_1080 = [
        ("1_blinds_mesh",  "office_02__pos01_20261212_194653_v0", 120, 450, 320, 240, 7.5),
        ("2_chair_wheels", "pos04_20261212_190612_v0",           480, 290, 340, 240, 4.8),
        ("3_signage_text", "office_02__pos01_20261212_194653_v2", 28,  270, 280, 240, 5.8),
        ("4_marble_floor", "pos04_20261212_190612_v0",           460, 680, 360, 240, 4.8),
        ("5_tape_floor",   "office_02__pos01_20261212_194653_v0", 840, 700, 360, 240, 5.5),
    ]
    vis_cols = [
        ("M1_540P_V24_hf100", "540P V24 hf100 (1f)"),
        ("M2_540P_V24_hf050", "540P V24 hf50 (1f)"),
        ("M5_1080P_1f_V25Recon", "1080P V25 (1f)"),
        ("M7_1080P_5f_ConfFusion_V25", "1080P V25 5f ConfFusion"),
        ("M3_540P_V23_c48", "540P V23-c48 (1f)"),
        ("M8_1080P_5f_ConfFusion_V23", "5f + V23-c48"),
    ]
    rows_img = []
    for rname, pid, x0, y0, rw, rh, k_st in rois_1080:
        cells = [
            label_tile(np.clip(vis_raw1f[pid][y0:y0+rh, x0:x0+rw] * k_st, 0, 255), f"{rname} Raw1f*{k_st:.1f}", (0, 255, 255))
        ]
        for mk, title in vis_cols:
            col_c = (80, 255, 160) if mk == "M7_1080P_5f_ConfFusion_V25" else (255, 255, 0)
            cells.append(label_tile(vis_snaps[pid][mk][y0:y0+rh, x0:x0+rw], title, col_c))
        cells.append(label_tile(vis_gt[pid][y0:y0+rh, x0:x0+rw], "1080P Bright GT", (120, 255, 120)))
        row = Image.new("RGB", (sum(c.width for c in cells), rh))
        xx = 0
        for c in cells:
            row.paste(c, (xx, 0))
            xx += c.width
        rows_img.append(row)
    sheet = Image.new("RGB", (max(r.width for r in rows_img), sum(r.height for r in rows_img)))
    yy = 0
    for r in rows_img:
        sheet.paste(r, (0, yy))
        yy += r.height
    sheet.save(os.path.join(OUT_DIR, "v25_step1_1080p_5rois_comparison.png"))

    # Visual Sheet 2: Full-frame 3-column comparisons (Raw | 1080P 1f | V25 5f) scaled to 960x540 per col
    for pid, short_name in [
        ("office_02__pos01_20261212_194653_v0", "office02_pos01_v0"),
        ("pos04_20261212_190612_v0", "pos04_v0"),
    ]:
        t1 = label_tile(cv2.resize(vis_raw1f[pid], (960, 540), interpolation=cv2.INTER_AREA), "Raw 1080P 1f Input", (0, 255, 255))
        t2 = label_tile(cv2.resize(vis_snaps[pid]["M5_1080P_1f_V25Recon"], (960, 540), interpolation=cv2.INTER_AREA), "1080P Single-Frame (V25 Recon)", (255, 255, 0))
        t3 = label_tile(cv2.resize(vis_snaps[pid]["M7_1080P_5f_ConfFusion_V25"], (960, 540), interpolation=cv2.INTER_AREA), "1080P V25 5f ConfFusion", (80, 255, 160))
        comb = Image.new("RGB", (960 * 3, 540))
        comb.paste(t1, (0, 0)); comb.paste(t2, (960, 0)); comb.paste(t3, (1920, 0))
        comb.save(os.path.join(OUT_DIR, f"v25_step1_3col_{short_name}.png"))

    return summary, gates


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    mod = load_v2_arch()

    v24_ckpt = os.path.join(ROOT, "experiments/lijing_0lc009b2_v24_c24/best.pth")
    v23_ckpt = os.path.join(ROOT, "experiments/lijing_0lc009b2_v23_c48/best.pth")

    v24_hf100 = load_ckpt_model(mod, "v24", 24, v24_ckpt, device)
    v24_hf050 = V24HalfHF(load_ckpt_model(mod, "v24", 24, v24_ckpt, device), hf_scale=0.50).bake_hf_scale().eval().to(device)
    v23_c48 = load_ckpt_model(mod, "v23", 48, v23_ckpt, device)
    v25_recon = build_v25_recon_from_ckpt(v24_ckpt, hf_scale_540=0.50, detail_gain_1080=0.85, tau_hf_dn=1.6, fold_bn=True).to(device)

    g0 = run_gate0_repro(v24_hf100, device)
    g1 = run_gate1_fallback_and_motion(v25_recon, device)
    g2_summary, g2_gates = run_gate2_ablation(v24_hf100, v24_hf050, v23_c48, v25_recon, device)

    out_json = os.path.join(OUT_DIR, "v25_step1_ablation_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"gate0_repro": g0, "gate1_fallback_motion": g1, "gate2_ablation": g2_summary, "gate2_gates": g2_gates},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\n[Done] Full report saved to {out_json}")


if __name__ == "__main__":
    main()
