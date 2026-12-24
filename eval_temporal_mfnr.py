#!/usr/bin/env python3
"""Comprehensive benchmark for Multi-Frame Temporal Denoising (MFNR / MC-IIR) + Multinex KD_v2.

Evaluates 3 real AVM multi-frame scenarios:
  1. pos05: Lossless 8-frame dark NV12 + 15-frame bright GT (4 cameras, quantitative PSNR/SSIM/Edge/Noise)
  2. captured_avm_data_261130: Pitch-black underground garage (Y=4.5..9.4, 4 cameras, 16-frame burst)
  3. captured_avm_data/front (#550..#570): Moving night driving (10fps, flow P90~10px, ghosting & flicker test)

Outputs all inference images, zoomed ROI comparison sheets, and metrics JSON/summary to:
  video_outputs/temporal_mfnr_eval_20261210/
"""

from __future__ import annotations

import glob
import importlib.util
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from temporal_mfnr import (
    TemporalMCIIR,
    compute_flow_dis,
    fuse_burst_mfnr,
    make_flow_guide,
    rgb_to_y,
    warp_frame_bicubic,
)

# Load MultinexV2 without importing basicsr.models.__init__ (avoids pytorch_msssim dependency)
_spec = importlib.util.spec_from_file_location(
    "MultinexV2_arch", os.path.join(ROOT, "basicsr/models/archs/MultinexV2_arch.py")
)
_v2_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v2_mod)
MultinexV2 = _v2_mod.MultinexV2

DS_POS05 = os.path.join(ROOT, "datasets/avm_real_nv12_paired_20261203")
DIR_261130 = "/wwp/5090_remote/data/wwp/data/captured_avm_data_261130"
DIR_MOVING = "/wwp/5090_remote/data/wwp/data/captured_avm_data/front"
CKPT_KD_V2 = os.path.join(ROOT, "experiments/v22b_c16_kd_qat_g1flat_v2/best_kd.pth")
OUT_DIR = os.path.join(ROOT, "video_outputs/temporal_mfnr_eval_20261210")

FLAT_FLOORS = [
    ("cam0_floor_dark", 0, (460, 390, 140, 100)),
    ("cam0_floor_left", 0, (190, 390, 120, 90)),
    ("cam2_floor_flat", 2, (250, 410, 130, 100)),
    ("cam3_floor_flat", 3, (560, 430, 110, 100)),
]

EDGE_ROIS = [
    ("cam0_thin_cables",   0, (110, 260, 130, 120)),
    ("cam0_dark_robot",    0, (740, 290, 130, 120)),
    ("cam2_text_zuoshi",   2, (400, 465, 110, 80)),
    ("cam3_shutter_slats", 3, (400, 165, 130, 110)),
]


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            x = torch.zeros(1, 3, 16, 16, device="cuda")
            _ = torch.nn.functional.pixel_unshuffle(x, 2)
            return torch.device("cuda")
        except Exception as e:
            print(f"[Info] CUDA kernel probe failed ({e}); falling back to CPU.")
    torch.set_num_threads(min(20, os.cpu_count() or 8))
    return torch.device("cpu")


def load_kd_v2(device: torch.device) -> torch.nn.Module:
    model = MultinexV2(base_ch=16).to(device)
    ckpt = torch.load(CKPT_KD_V2, map_location="cpu", weights_only=False)
    sd = ckpt.get("params", ckpt.get("student", ckpt.get("model", ckpt.get("state_dict", ckpt))))
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


@torch.no_grad()
def run_multinex_f32(model: torch.nn.Module, rgb_f32: np.ndarray, device: torch.device) -> Tuple[np.ndarray, float]:
    """Run Multinex on float32 RGB in [0, 255] without intermediate uint8 quantization."""
    t0 = time.perf_counter()
    inp = np.clip(rgb_f32, 0.0, 255.0).astype(np.float32) / 255.0
    t = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(device)
    out = model(t)[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return out.astype(np.float32), dt_ms


def read_nv12_frames(path: str, w: int = 1920, h: int = 1536) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    frame_sz = w * h * 3 // 2
    n = len(raw) // frame_sz
    return raw[: n * frame_sz].reshape(n, h * 3 // 2, w)


def nv12_to_rgb_bt601_full(nv12: np.ndarray, w: int = 1920, h: int = 1536) -> np.ndarray:
    Y = nv12[:h, :].astype(np.float32)
    uv = nv12[h:, :].reshape(h // 2, w // 2, 2).astype(np.float32)
    U = np.repeat(np.repeat(uv[..., 0], 2, axis=0), 2, axis=1) - 128.0
    V = np.repeat(np.repeat(uv[..., 1], 2, axis=0), 2, axis=1) - 128.0
    R = Y + 1.402 * V
    G = Y - 0.344136 * U - 0.714136 * V
    B = Y + 1.772 * U
    return np.clip(np.stack([R, G, B], axis=-1), 0.0, 255.0)


# ---------------- Metrics ----------------
def sobel_mag(y: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(y.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def highpass_y(rgb: np.ndarray) -> np.ndarray:
    y = rgb_to_y(rgb)
    return y - cv2.GaussianBlur(y, (5, 5), 1.2)


def edge_ncc_hp(pred_rgb: np.ndarray, ref_rgb: np.ndarray) -> float:
    a = highpass_y(pred_rgb).astype(np.float64).ravel()
    b = highpass_y(ref_rgb).astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / den) if den > 1e-12 else 0.0


def chroma_hf(rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    r, g, b = rgb[..., 0].astype(np.float32), rgb[..., 1].astype(np.float32), rgb[..., 2].astype(np.float32)
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    cb_hf = cb - cv2.GaussianBlur(cb, (5, 5), 1.2)
    cr_hf = cr - cv2.GaussianBlur(cr, (5, 5), 1.2)
    if mask is not None:
        if mask.sum() < 100:
            return float("nan")
        return float(0.5 * (cb_hf[mask].std() + cr_hf[mask].std()))
    return float(0.5 * (cb_hf.std() + cr_hf.std()))


def dark_lf_mud(rgb: np.ndarray, mask: np.ndarray) -> float:
    """Low-frequency dark chroma cloud std (mud-blob indicator)."""
    if mask.sum() < 500:
        return float("nan")
    r, g, b = rgb[..., 0].astype(np.float32), rgb[..., 1].astype(np.float32), rgb[..., 2].astype(np.float32)
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    cb_lf = cv2.GaussianBlur(cb, (21, 21), 5.0)
    cr_lf = cv2.GaussianBlur(cr, (21, 21), 5.0)
    return float(0.5 * (cb_lf[mask].std() + cr_lf[mask].std()))


def green_exc(rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    r, g, b = rgb[..., 0].astype(np.float32), rgb[..., 1].astype(np.float32), rgb[..., 2].astype(np.float32)
    if mask is not None:
        if mask.sum() < 100:
            return float("nan")
        return float(g[mask].mean() - 0.5 * (r[mask].mean() + b[mask].mean()))
    return float(g.mean() - 0.5 * (r.mean() + b.mean()))


def psnr_f32(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-12))


def ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    ay = rgb_to_y(a).astype(np.float64)
    by = rgb_to_y(b).astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(ay, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(by, (11, 11), 1.5)
    sig1 = cv2.GaussianBlur(ay * ay, (11, 11), 1.5) - mu1 * mu1
    sig2 = cv2.GaussianBlur(by * by, (11, 11), 1.5) - mu2 * mu2
    sig12 = cv2.GaussianBlur(ay * by, (11, 11), 1.5) - mu1 * mu2
    return float((((2 * mu1 * mu2 + C1) * (2 * sig12 + C2)) / ((mu1 * mu1 + mu2 * mu2 + C1) * (sig1 + sig2 + C2))).mean())


def label_pil(img_f32: np.ndarray, text: str, color=(255, 255, 0)) -> Image.Image:
    im = Image.fromarray(np.clip(img_f32 + 0.5, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    box_w = min(im.width, 7 * len(text) + 12)
    d.rectangle([0, 0, box_w, 18], fill=(0, 0, 0))
    d.text((4, 3), text, fill=color)
    return im


def save_rgb(path: str, img_f32: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    u8 = np.clip(img_f32 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(u8).save(path, quality=95)


# ==============================================================================
# Experiment 1: pos05 8-frame Lossless NV12 + Paired Bright GT
# ==============================================================================
def run_exp1_pos05(model, device) -> dict:
    print("\n================ EXP 1: pos05 Lossless 8-Frame NV12 ================")
    out_sub = os.path.join(OUT_DIR, "exp1_pos05")
    os.makedirs(out_sub, exist_ok=True)

    # Load all 8 dark frames + 15-frame bright GT for all 4 cams at 960x768 (INTER_AREA)
    cams = {}
    for c in range(4):
        d_raw = read_nv12_frames(os.path.join(DS_POS05, f"pos05/dark/cam{c}_1920x1536_8f.nv12"))
        d_frames = [
            cv2.resize(nv12_to_rgb_bt601_full(f), (960, 768), interpolation=cv2.INTER_AREA).astype(np.float32)
            for f in d_raw
        ]
        b_raw = read_nv12_frames(os.path.join(DS_POS05, f"pos05/bright/cam{c}_1920x1536_15f.nv12"))
        b_avg = np.mean([nv12_to_rgb_bt601_full(f) for f in b_raw], axis=0)
        b_960 = cv2.resize(b_avg, (960, 768), interpolation=cv2.INTER_AREA).astype(np.float32)
        d_8f_avg = np.mean(d_frames, axis=0).astype(np.float32)
        cams[c] = {"frames": d_frames, "d_8f": d_8f_avg, "gt": b_960}

    methods = [
        "Single_1f",
        "Pre_MFNR_3f_f32",
        "Pre_MFNR_5f_f32",
        "Pre_MFNR_8f_f32",
        "Pre_MFNR_8f_u8",
        "Pre_MCIIR_8f_f32",
        "Post_MCIIR_8f",
    ]
    preds: Dict[str, Dict[int, np.ndarray]] = {m: {} for m in methods}
    timings: Dict[str, List[float]] = {m: [] for m in methods}
    neffs: Dict[str, List[float]] = {m: [] for m in methods}

    for c in range(4):
        frs = cams[c]["frames"]
        # 1. Single_1f (frame 7)
        p, dt = run_multinex_f32(model, frs[7], device)
        preds["Single_1f"][c] = p
        timings["Single_1f"].append(dt)
        neffs["Single_1f"].append(1.0)

        # 2-4. Pre_MFNR_3f / 5f / 8f (float32)
        for k, name in [(3, "Pre_MFNR_3f_f32"), (5, "Pre_MFNR_5f_f32"), (8, "Pre_MFNR_8f_f32")]:
            res = fuse_burst_mfnr(frs[8 - k :], ref_idx=-1, align=True, flow_scale=0.5, fb_check=True)
            p, dt_m = run_multinex_f32(model, res.fused_f32, device)
            preds[name][c] = p
            timings[name].append(res.elapsed_ms + dt_m)
            neffs[name].append(res.n_eff_mean)
            if k == 8:
                # 5. Pre_MFNR_8f_u8 ablation (quantized to uint8 before Multinex)
                u8_in = np.clip(res.fused_f32 + 0.5, 0, 255).astype(np.uint8).astype(np.float32)
                p_u8, dt_u8 = run_multinex_f32(model, u8_in, device)
                preds["Pre_MFNR_8f_u8"][c] = p_u8
                timings["Pre_MFNR_8f_u8"].append(res.elapsed_ms + dt_u8)
                neffs["Pre_MFNR_8f_u8"].append(res.n_eff_mean)

        # 6. Pre_MCIIR_8f_f32 (causal 1-buffer streaming)
        iir = TemporalMCIIR(alpha_min=0.125, flow_scale=0.5, fb_check=True)
        last_fused, last_info = None, {}
        for f in frs:
            last_fused, last_info = iir.step(f)
        p, dt_m = run_multinex_f32(model, last_fused, device)
        preds["Pre_MCIIR_8f_f32"][c] = p
        timings["Pre_MCIIR_8f_f32"].append(last_info["elapsed_ms"] + dt_m)  # steady-state per-frame time!
        neffs["Pre_MCIIR_8f_f32"].append(last_info["n_eff_mean"])

        # 7. Post_MCIIR_8f (Multinex per frame -> TemporalMCIIR)
        iir_post = TemporalMCIIR(alpha_min=0.125, flow_scale=0.5, fb_check=True)
        last_post, last_pinfo, last_dt_m = None, {}, 0.0
        for f in frs:
            pf, last_dt_m = run_multinex_f32(model, f, device)
            last_post, last_pinfo = iir_post.step(pf)
        preds["Post_MCIIR_8f"][c] = last_post
        timings["Post_MCIIR_8f"].append(last_pinfo["elapsed_ms"] + last_dt_m)
        neffs["Post_MCIIR_8f"].append(last_pinfo["n_eff_mean"])

    # Compute metrics
    metrics = {}
    ref_single = preds["Single_1f"]
    for m in methods:
        psnrs = [psnr_f32(preds[m][c], cams[c]["gt"]) for c in range(4)]
        ssims = [ssim_gray(preds[m][c], cams[c]["gt"]) for c in range(4)]
        full_chs = [chroma_hf(preds[m][c]) for c in range(4)]
        dark30_chs = []
        dark_muds = []
        for c in range(4):
            mask30 = rgb_to_y(cams[c]["frames"][7]) < 30.0
            if mask30.sum() > 1000:
                dark30_chs.append(chroma_hf(preds[m][c], mask=mask30))
                dark_muds.append(dark_lf_mud(preds[m][c], mask=mask30))
        fl_chs = [chroma_hf(preds[m][cid][y0:y0 + h, x0:x0 + w]) for _, cid, (x0, y0, w, h) in FLAT_FLOORS]
        fl_luma_hf = [
            float(highpass_y(preds[m][cid][y0:y0 + h, x0:x0 + w]).std())
            for _, cid, (x0, y0, w, h) in FLAT_FLOORS
        ]
        fl_gex = [green_exc(preds[m][cid][y0:y0 + h, x0:x0 + w]) for _, cid, (x0, y0, w, h) in FLAT_FLOORS]

        edges = {}
        for ename, cid, (x0, y0, w, h) in EDGE_ROIS:
            c_f7 = cams[cid]["frames"][7][y0:y0 + h, x0:x0 + w]
            c_8f = cams[cid]["d_8f"][y0:y0 + h, x0:x0 + w]
            c_ref = ref_single[cid][y0:y0 + h, x0:x0 + w]
            gain = float(rgb_to_y(c_ref).mean()) / max(float(rgb_to_y(c_f7).mean()), 1.0)
            c_8f_g = np.clip(c_8f * gain, 0, 255)
            s8 = float(np.percentile(sobel_mag(rgb_to_y(c_8f_g)), 95))
            cm = preds[m][cid][y0:y0 + h, x0:x0 + w]
            sm = float(np.percentile(sobel_mag(rgb_to_y(cm)), 95))
            edges[ename] = {
                "sobel_pct": sm / max(s8, 1e-6) * 100.0,
                "edge_ncc": edge_ncc_hp(cm, c_8f_g),
            }

        mean_sobel_pct = float(np.mean([v["sobel_pct"] for v in edges.values()]))
        mean_edge_ncc = float(np.mean([v["edge_ncc"] for v in edges.values()]))
        metrics[m] = {
            "psnr": float(np.mean(psnrs)),
            "ssim": float(np.mean(ssims)),
            "full_chroma_hf": float(np.mean(full_chs)),
            "dark30_chroma_hf": float(np.mean(dark30_chs)),
            "dark_lf_mud": float(np.mean(dark_muds)),
            "flat_chroma_hf": float(np.mean(fl_chs)),
            "flat_luma_hf": float(np.mean(fl_luma_hf)),
            "flat_green_exc": float(np.mean(fl_gex)),
            "edge_sobel_pct": mean_sobel_pct,
            "edge_ncc": mean_edge_ncc,
            "edges": edges,
            "n_eff_mean": float(np.mean(neffs[m])),
            "ms_per_frame": float(np.mean(timings[m])),
        }
        print(
            f"  {m:18s} | PSNR={metrics[m]['psnr']:.2f} SSIM={metrics[m]['ssim']:.4f} | "
            f"dark30_ch={metrics[m]['dark30_chroma_hf']:.3f} flat_ch={metrics[m]['flat_chroma_hf']:.3f} "
            f"flat_Yhf={metrics[m]['flat_luma_hf']:.2f} mud={metrics[m]['dark_lf_mud']:.2f} | "
            f"Sobel%={mean_sobel_pct:.1f}% NCC={mean_edge_ncc:.3f} | Neff={metrics[m]['n_eff_mean']:.2f} {metrics[m]['ms_per_frame']:.0f}ms"
        )

    # Save full images for cam0 & cam2
    for m in ["Single_1f", "Pre_MFNR_5f_f32", "Pre_MFNR_8f_f32", "Pre_MCIIR_8f_f32", "Post_MCIIR_8f"]:
        for c in [0, 2]:
            save_rgb(os.path.join(out_sub, f"pos05_cam{c}_{m}.jpg"), preds[m][c])

    # Build 3x zoom sheets (Edges + Flat Floors)
    show_m = ["Single_1f", "Pre_MFNR_3f_f32", "Pre_MFNR_8f_f32", "Pre_MCIIR_8f_f32", "Post_MCIIR_8f"]
    scale = 3
    rows_e = []
    for ename, cid, (x0, y0, w, h) in EDGE_ROIS:
        c_f7 = cams[cid]["frames"][7][y0:y0 + h, x0:x0 + w]
        c_8f = cams[cid]["d_8f"][y0:y0 + h, x0:x0 + w]
        c_ref = ref_single[cid][y0:y0 + h, x0:x0 + w]
        gain = float(rgb_to_y(c_ref).mean()) / max(float(rgb_to_y(c_f7).mean()), 1.0)
        cells = [label_pil(np.clip(c_8f * gain, 0, 255), f"{ename} 8f*gain", (0, 255, 255))]
        for m in show_m:
            cm = preds[m][cid][y0:y0 + h, x0:x0 + w]
            e = metrics[m]["edges"][ename]
            cells.append(label_pil(cm, f"{m} {e['sobel_pct']:.0f}% {e['edge_ncc']:.3f}"))
        cells.append(label_pil(cams[cid]["gt"][y0:y0 + h, x0:x0 + w], "Bright GT 15f", (120, 255, 120)))
        row = Image.new("RGB", (sum(x.width for x in cells), max(x.height for x in cells)))
        xx = 0
        for x in cells:
            row.paste(x, (xx, 0))
            xx += x.width
        rows_e.append(row.resize((row.width * scale, row.height * scale), Image.Resampling.LANCZOS))
    sheet_e = Image.new("RGB", (max(r.width for r in rows_e), sum(r.height for r in rows_e)))
    yy = 0
    for r in rows_e:
        sheet_e.paste(r, (0, yy))
        yy += r.height
    sheet_e.save(os.path.join(OUT_DIR, "exp1_pos05_edges_3x.jpg"), quality=95)

    rows_f = []
    for fname, cid, (x0, y0, w, h) in FLAT_FLOORS:
        cells = []
        for m in show_m:
            cm = preds[m][cid][y0:y0 + h, x0:x0 + w]
            ch = chroma_hf(cm)
            yhf = float(highpass_y(cm).std())
            cells.append(label_pil(cm, f"{m} ch={ch:.2f} Y={yhf:.1f}"))
        cells.append(label_pil(cams[cid]["gt"][y0:y0 + h, x0:x0 + w], f"{fname} GT", (120, 255, 120)))
        row = Image.new("RGB", (sum(x.width for x in cells), max(x.height for x in cells)))
        xx = 0
        for x in cells:
            row.paste(x, (xx, 0))
            xx += x.width
        rows_f.append(row.resize((row.width * scale, row.height * scale), Image.Resampling.LANCZOS))
    sheet_f = Image.new("RGB", (max(r.width for r in rows_f), sum(r.height for r in rows_f)))
    yy = 0
    for r in rows_f:
        sheet_f.paste(r, (0, yy))
        yy += r.height
    sheet_f.save(os.path.join(OUT_DIR, "exp1_pos05_floors_3x.jpg"), quality=95)
    return metrics


# ==============================================================================
# Experiment 2: captured_avm_data_261130 Pitch-Black Underground Garage
# ==============================================================================
def run_exp2_garage(model, device) -> dict:
    print("\n================ EXP 2: 261130 Pitch-Black Garage (Y=4.5..9.4) ================")
    out_sub = os.path.join(OUT_DIR, "exp2_garage_261130")
    os.makedirs(out_sub, exist_ok=True)

    cam_names = ["front", "left", "right", "back"]
    methods = [
        "Single_1f",
        "Pre_MFNR_5f_f32",
        "Pre_MFNR_8f_f32",
        "Pre_MFNR_16f_f32",
        "Pre_MCIIR_f32",
        "Post_MCIIR",
    ]
    all_stats = {m: [] for m in methods}
    vis_last = {cam: {} for cam in cam_names}
    inputs_last = {}

    for cam in cam_names:
        fs = sorted(glob.glob(os.path.join(DIR_261130, cam, "*.jpg")))[:20]
        frames = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) for p in fs]
        inputs_last[cam] = frames[19]

        # Run streaming over frames 0..19 and evaluate flicker on frames 15..19
        seq_out = {m: [] for m in methods}
        iir_pre = TemporalMCIIR(alpha_min=0.125, flow_scale=0.5, fb_check=True)
        iir_post = TemporalMCIIR(alpha_min=0.125, flow_scale=0.5, fb_check=True)

        m_times = {m: [] for m in methods}
        m_neffs = {m: [] for m in methods}

        # Warm up IIR on frames 0..14
        for idx in range(15):
            f_pre, _ = iir_pre.step(frames[idx])
            p_single, _ = run_multinex_f32(model, frames[idx], device)
            _, _ = iir_post.step(p_single)

        # Evaluate frames 15..19
        for idx in range(15, 20):
            # Single
            p_s, dt_s = run_multinex_f32(model, frames[idx], device)
            seq_out["Single_1f"].append(p_s)
            m_times["Single_1f"].append(dt_s)
            m_neffs["Single_1f"].append(1.0)

            # Burst 5f, 8f, 16f
            for k, name in [(5, "Pre_MFNR_5f_f32"), (8, "Pre_MFNR_8f_f32"), (16, "Pre_MFNR_16f_f32")]:
                res = fuse_burst_mfnr(frames[idx - k + 1 : idx + 1], ref_idx=-1, align=True, flow_scale=0.5, fb_check=True)
                p_b, dt_b = run_multinex_f32(model, res.fused_f32, device)
                seq_out[name].append(p_b)
                m_times[name].append(res.elapsed_ms + dt_b)
                m_neffs[name].append(res.n_eff_mean)

            # Pre MC-IIR
            f_pre, info_pre = iir_pre.step(frames[idx])
            p_pre, dt_pre = run_multinex_f32(model, f_pre, device)
            seq_out["Pre_MCIIR_f32"].append(p_pre)
            m_times["Pre_MCIIR_f32"].append(info_pre["elapsed_ms"] + dt_pre)
            m_neffs["Pre_MCIIR_f32"].append(info_pre["n_eff_mean"])

            # Post MC-IIR
            p_post, info_post = iir_post.step(p_s)
            seq_out["Post_MCIIR"].append(p_post)
            m_times["Post_MCIIR"].append(info_post["elapsed_ms"] + dt_s)
            m_neffs["Post_MCIIR"].append(info_post["n_eff_mean"])

        mask_dark = rgb_to_y(frames[19]) < 30.0
        for m in methods:
            last_img = seq_out[m][-1]
            vis_last[cam][m] = last_img
            save_rgb(os.path.join(out_sub, f"garage_{cam}_{m}.jpg"), last_img)
            flicker = float(np.mean([np.abs(seq_out[m][i] - seq_out[m][i - 1]).mean() for i in range(1, len(seq_out[m]))]))
            y_last = rgb_to_y(last_img)
            all_stats[m].append({
                "cam": cam,
                "y_mean": float(y_last.mean()),
                "full_chroma_hf": chroma_hf(last_img),
                "dark30_chroma_hf": chroma_hf(last_img, mask=mask_dark),
                "dark_lf_mud": dark_lf_mud(last_img, mask=mask_dark),
                "dark_green_exc": green_exc(last_img, mask=mask_dark),
                "sobel_p95": float(np.percentile(sobel_mag(y_last), 95)),
                "luma_hf_std": float(highpass_y(last_img).std()),
                "temporal_flicker_l1": flicker,
                "n_eff": float(np.mean(m_neffs[m])),
                "ms": float(np.mean(m_times[m])),
            })

    summary = {}
    for m in methods:
        st = all_stats[m]
        summary[m] = {
            k: float(np.mean([x[k] for x in st]))
            for k in ["y_mean", "full_chroma_hf", "dark30_chroma_hf", "dark_lf_mud", "dark_green_exc", "sobel_p95", "luma_hf_std", "temporal_flicker_l1", "n_eff", "ms"]
        }
        summary[m]["per_cam"] = st
        s = summary[m]
        print(
            f"  {m:18s} | Y={s['y_mean']:.1f} dark30_ch={s['dark30_chroma_hf']:.3f} mud={s['dark_lf_mud']:.2f} "
            f"G_exc={s['dark_green_exc']:+.2f} Sobel95={s['sobel_p95']:.1f} Flicker={s['temporal_flicker_l1']:.2f} | "
            f"Neff={s['n_eff']:.2f} {s['ms']:.0f}ms"
        )

    # Full comparison sheet (4 cams x [Inputx5, Single_1f, Pre_MFNR_8f, Pre_MCIIR, Post_MCIIR])
    cols_m = ["Single_1f", "Pre_MFNR_8f_f32", "Pre_MFNR_16f_f32", "Pre_MCIIR_f32", "Post_MCIIR"]
    tw, th = 480, 384
    rows = []
    for cam in cam_names:
        inp_vis = np.clip(inputs_last[cam] * 5.0, 0, 255)
        cells = [label_pil(cv2.resize(inp_vis, (tw, th)), f"{cam} Raw*5 (Y={rgb_to_y(inputs_last[cam]).mean():.1f})", (0, 255, 255))]
        for m in cols_m:
            im = vis_last[cam][m]
            ch = chroma_hf(im)
            cells.append(label_pil(cv2.resize(im, (tw, th)), f"{m} ch={ch:.2f}"))
        row = Image.new("RGB", (sum(c.width for c in cells), th))
        xx = 0
        for c in cells:
            row.paste(c, (xx, 0))
            xx += c.width
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    yy = 0
    for r in rows:
        sheet.paste(r, (0, yy))
        yy += r.height
    sheet.save(os.path.join(OUT_DIR, "exp2_garage_261130_compare.jpg"), quality=95)

    # 2.5x ROI zoom on dark floor/structure for front, left, back
    rois = [
        ("front_dark_floor", "front", (300, 340, 220, 160)),
        ("left_dark_wall", "left", (220, 260, 220, 160)),
        ("back_dark_ground", "back", (360, 320, 220, 160)),
    ]
    zrows = []
    for rname, cam, (x0, y0, rw, rh) in rois:
        cells = [label_pil(np.clip(inputs_last[cam][y0:y0+rh, x0:x0+rw] * 6.0, 0, 255), f"{rname} Raw*6", (0, 255, 255))]
        for m in cols_m:
            crop = vis_last[cam][m][y0:y0+rh, x0:x0+rw]
            cells.append(label_pil(crop, f"{m} ch={chroma_hf(crop):.2f} Yhf={highpass_y(crop).std():.1f}"))
        row = Image.new("RGB", (sum(c.width for c in cells), rh))
        xx = 0
        for c in cells:
            row.paste(c, (xx, 0))
            xx += c.width
        zrows.append(row.resize((int(row.width * 2.5), int(row.height * 2.5)), Image.Resampling.LANCZOS))
    zsheet = Image.new("RGB", (zrows[0].width, sum(r.height for r in zrows)))
    yy = 0
    for r in zrows:
        zsheet.paste(r, (0, yy))
        yy += r.height
    zsheet.save(os.path.join(OUT_DIR, "exp2_garage_261130_roi_2.5x.jpg"), quality=95)
    return summary


# ==============================================================================
# Experiment 3: captured_avm_data/front Moving Night Driving (Ghosting Acid Test)
# ==============================================================================
def run_exp3_moving(model, device) -> dict:
    print("\n================ EXP 3: Moving Night Driving (#550..#569, flow P90~10px) ================")
    out_sub = os.path.join(OUT_DIR, "exp3_moving_night")
    os.makedirs(out_sub, exist_ok=True)

    fs = sorted(glob.glob(os.path.join(DIR_MOVING, "*.jpg")))[550:570]
    frames = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) for p in fs]

    methods = [
        "Single_1f",
        "Naive_Avg_5f",
        "Pre_MFNR_5f_Aligned",
        "Pre_MCIIR_Aligned",
        "Post_MCIIR_Aligned",
    ]
    seq_out = {m: [] for m in methods}
    m_times = {m: [] for m in methods}
    m_neffs = {m: [] for m in methods}

    iir_pre = TemporalMCIIR(alpha_min=0.25, flow_scale=0.5, fb_check=True)
    iir_post = TemporalMCIIR(alpha_min=0.25, flow_scale=0.5, fb_check=True)

    # Warm up IIR on indices 0..9 (frames #550..#559)
    for idx in range(10):
        _, _ = iir_pre.step(frames[idx])
        p_s, _ = run_multinex_f32(model, frames[idx], device)
        _, _ = iir_post.step(p_s)

    last_neff_map = None
    last_flow_mag = None
    eval_indices = list(range(10, 20))  # frames #560..#569
    for idx in eval_indices:
        # 1. Single
        p_s, dt_s = run_multinex_f32(model, frames[idx], device)
        seq_out["Single_1f"].append(p_s)
        m_times["Single_1f"].append(dt_s)
        m_neffs["Single_1f"].append(1.0)

        # 2. Naive unaligned 5f average -> Multinex
        t0 = time.perf_counter()
        naive_f = np.mean(frames[idx - 4 : idx + 1], axis=0).astype(np.float32)
        dt_na = (time.perf_counter() - t0) * 1000.0
        p_na, dt_nm = run_multinex_f32(model, naive_f, device)
        seq_out["Naive_Avg_5f"].append(p_na)
        m_times["Naive_Avg_5f"].append(dt_na + dt_nm)
        m_neffs["Naive_Avg_5f"].append(5.0)

        # 3. Aligned Pre-MFNR 5f -> Multinex
        res = fuse_burst_mfnr(frames[idx - 4 : idx + 1], ref_idx=-1, align=True, flow_scale=0.5, fb_check=True)
        p_al, dt_am = run_multinex_f32(model, res.fused_f32, device)
        seq_out["Pre_MFNR_5f_Aligned"].append(p_al)
        m_times["Pre_MFNR_5f_Aligned"].append(res.elapsed_ms + dt_am)
        m_neffs["Pre_MFNR_5f_Aligned"].append(res.n_eff_mean)
        if idx == 15:
            last_neff_map = res.n_eff_map.copy()
            flow_15, _ = compute_flow_dis(make_flow_guide(frames[15]), make_flow_guide(frames[14]), flow_scale=0.5, fb_check=False)
            last_flow_mag = np.hypot(flow_15[..., 0], flow_15[..., 1])

        # 4. Pre MC-IIR -> Multinex
        f_pre, info_pre = iir_pre.step(frames[idx])
        p_pre, dt_pm = run_multinex_f32(model, f_pre, device)
        seq_out["Pre_MCIIR_Aligned"].append(p_pre)
        m_times["Pre_MCIIR_Aligned"].append(info_pre["elapsed_ms"] + dt_pm)
        m_neffs["Pre_MCIIR_Aligned"].append(info_pre["n_eff_mean"])

        # 5. Multinex -> Post MC-IIR
        p_post, info_post = iir_post.step(p_s)
        seq_out["Post_MCIIR_Aligned"].append(p_post)
        m_times["Post_MCIIR_Aligned"].append(info_post["elapsed_ms"] + dt_s)
        m_neffs["Post_MCIIR_Aligned"].append(info_post["n_eff_mean"])

    # Compute motion-aware metrics on eval_indices (10 frames)
    # Precompute flows between consecutive eval frames using Single_1f (brightened, accurate flow!)
    consec_flows = []
    for i in range(1, len(eval_indices)):
        g_cur = make_flow_guide(seq_out["Single_1f"][i], gamma=1.0)
        g_prv = make_flow_guide(seq_out["Single_1f"][i - 1], gamma=1.0)
        fl, fb = compute_flow_dis(g_cur, g_prv, flow_scale=0.5, fb_check=True)
        consec_flows.append((fl, fb))

    summary = {}
    single_sobel = float(np.mean([np.percentile(sobel_mag(rgb_to_y(im)), 95) for im in seq_out["Single_1f"]]))
    for m in methods:
        dark_chs, dark_muds, sobels, ghost_l1s, warp_flickers, edge_nccs = [], [], [], [], [], []
        for i, idx in enumerate(eval_indices):
            im = seq_out[m][i]
            ref_s = seq_out["Single_1f"][i]
            mask30 = rgb_to_y(frames[idx]) < 30.0
            dark_chs.append(chroma_hf(im, mask=mask30))
            dark_muds.append(dark_lf_mud(im, mask=mask30))
            sobels.append(float(np.percentile(sobel_mag(rgb_to_y(im)), 95)))
            edge_nccs.append(edge_ncc_hp(im, ref_s))
            if i > 0:
                fl, fb = consec_flows[i - 1]
                mag = np.hypot(fl[..., 0], fl[..., 1])
                # High-motion region ghosting check (where flow > 4px)
                fast_mask = mag > 4.0
                if fast_mask.sum() > 200:
                    ghost_l1s.append(float(np.abs(im[fast_mask] - ref_s[fast_mask]).mean()))
                # Warped temporal consistency (flicker on valid non-occluded pixels)
                w_prev, valid = warp_frame_bicubic(seq_out[m][i - 1], fl, anti_ringing=False)
                good = (valid > 0.5) & (fb < 1.5)
                if good.sum() > 1000:
                    warp_flickers.append(float(np.abs(im[good] - w_prev[good]).mean()))

        sobel_mean = float(np.mean(sobels))
        summary[m] = {
            "dark30_chroma_hf": float(np.mean(dark_chs)),
            "dark_lf_mud": float(np.mean(dark_muds)),
            "sobel_p95": sobel_mean,
            "sobel_retention_pct": sobel_mean / max(single_sobel, 1e-6) * 100.0,
            "edge_ncc_vs_single": float(np.mean(edge_nccs)),
            "fast_motion_ghost_l1": float(np.mean(ghost_l1s)) if ghost_l1s else 0.0,
            "warped_temporal_flicker": float(np.mean(warp_flickers)) if warp_flickers else 0.0,
            "n_eff": float(np.mean(m_neffs[m])),
            "ms": float(np.mean(m_times[m])),
        }
        s = summary[m]
        print(
            f"  {m:22s} | dark30_ch={s['dark30_chroma_hf']:.3f} mud={s['dark_lf_mud']:.2f} | "
            f"SobelRet={s['sobel_retention_pct']:.1f}% NCC={s['edge_ncc_vs_single']:.3f} "
            f"GhostL1={s['fast_motion_ghost_l1']:.2f} WarpFlicker={s['warped_temporal_flicker']:.2f} | "
            f"Neff={s['n_eff']:.2f} {s['ms']:.0f}ms"
        )

    # Save frame #565 (i=5) full images + comparison grid + 2.5x zoom on fast-moving & dark ROIs
    i_vis = 5  # frame #565
    for m in methods:
        save_rgb(os.path.join(out_sub, f"moving_f565_{m}.jpg"), seq_out[m][i_vis])

    # Heatmap of effective frame count N_eff (shows where alignment accumulated vs ghost-rejected!)
    neff_norm = np.clip((last_neff_map - 1.0) / 4.0 * 255.0, 0, 255).astype(np.uint8)
    neff_color = cv2.cvtColor(cv2.applyColorMap(neff_norm, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB).astype(np.float32)
    save_rgb(os.path.join(out_sub, "moving_f565_neff_heatmap.jpg"), neff_color)

    # Comparison sheet (2 rows x 3 cols: Raw, Single, Naive_Avg_5f / Pre_MFNR_5f, Pre_MCIIR, N_eff heatmap)
    tw, th = 480, 384
    c1 = [
        label_pil(cv2.resize(frames[15], (tw, th)), "Input #565 (Moving 10fps)", (0, 255, 255)),
        label_pil(cv2.resize(seq_out["Single_1f"][i_vis], (tw, th)), f"Single_1f (Ghost=0, Flicker={summary['Single_1f']['warped_temporal_flicker']:.2f})"),
        label_pil(cv2.resize(seq_out["Naive_Avg_5f"][i_vis], (tw, th)), f"Naive_Avg_5f (Ghost={summary['Naive_Avg_5f']['fast_motion_ghost_l1']:.1f}, BLUR!)", (255, 100, 100)),
    ]
    c2 = [
        label_pil(cv2.resize(seq_out["Pre_MFNR_5f_Aligned"][i_vis], (tw, th)), f"Pre_MFNR_5f (Sobel={summary['Pre_MFNR_5f_Aligned']['sobel_retention_pct']:.0f}%, Ghost={summary['Pre_MFNR_5f_Aligned']['fast_motion_ghost_l1']:.1f})"),
        label_pil(cv2.resize(seq_out["Pre_MCIIR_Aligned"][i_vis], (tw, th)), f"Pre_MCIIR (1-buf, Flicker={summary['Pre_MCIIR_Aligned']['warped_temporal_flicker']:.2f})"),
        label_pil(cv2.resize(neff_color, (tw, th)), f"N_eff Map (Blue=1f GhostRej, Red=5f Fused)", (120, 255, 120)),
    ]
    grid = Image.new("RGB", (tw * 3, th * 2))
    for j, im in enumerate(c1):
        grid.paste(im, (j * tw, 0))
    for j, im in enumerate(c2):
        grid.paste(im, (j * tw, th))
    grid.save(os.path.join(OUT_DIR, "exp3_moving_night_compare.jpg"), quality=95)

    # Pick high-motion crop (where flow_mag is large) + dark road crop
    # Find 220x160 window with high motion (top 10% flow)
    h, w = frames[15].shape[:2]
    best_xy = (100, 380)
    best_score = -1.0
    for y0 in range(180, h - 220, 40):
        for x0 in range(40, w - 260, 40):
            sc = float(last_flow_mag[y0:y0+160, x0:x0+220].mean())
            y_m = float(rgb_to_y(seq_out["Single_1f"][i_vis][y0:y0+160, x0:x0+220]).mean())
            if y_m > 35.0 and sc > best_score:
                best_score = sc
                best_xy = (x0, y0)
    rois = [
        (f"fast_motion_roi (flow={best_score:.1f}px)", (best_xy[0], best_xy[1], 220, 160)),
        ("center_road_detail", (370, 320, 220, 160)),
    ]
    zrows = []
    for rname, (x0, y0, rw, rh) in rois:
        cells = []
        for m in methods:
            crop = seq_out[m][i_vis][y0:y0+rh, x0:x0+rw]
            cells.append(label_pil(crop, f"{m} ch={chroma_hf(crop):.2f}"))
        row = Image.new("RGB", (sum(c.width for c in cells), rh))
        xx = 0
        for c in cells:
            row.paste(c, (xx, 0))
            xx += c.width
        zrows.append(row.resize((int(row.width * 2.5), int(row.height * 2.5)), Image.Resampling.LANCZOS))
    zsheet = Image.new("RGB", (zrows[0].width, sum(r.height for r in zrows)))
    yy = 0
    for r in zrows:
        zsheet.paste(r, (0, yy))
        yy += r.height
    zsheet.save(os.path.join(OUT_DIR, "exp3_moving_night_roi_2.5x.jpg"), quality=95)
    return summary


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = detect_device()
    print(f"[Device] {device}")
    model = load_kd_v2(device)

    results = {
        "exp1_pos05": run_exp1_pos05(model, device),
        "exp2_garage_261130": run_exp2_garage(model, device),
        "exp3_moving_night": run_exp3_moving(model, device),
    }
    out_json = os.path.join(OUT_DIR, "temporal_mfnr_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[Done] Metrics saved to {out_json}")


if __name__ == "__main__":
    main()
