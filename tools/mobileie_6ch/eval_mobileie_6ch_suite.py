#!/usr/bin/env python3
"""Comprehensive Evaluation & Visual Report Suite for MobileIE-6Ch (101.6K) + Stage-4 2DNR.

Evaluates the re-parameterized single-branch `MobileIE6ChSlim` (101,632 params, zero BN) against:
  1. Original MobileIE (ICCV 2025, LOLv2-Real slimmed 4.1K)
  2. MultinexV2-KD_v2 (169K, current SA8255P baseline/champion)
  3. MobileIE-6Ch w/o Stage-4 2DNR (101.6K controlled ablation)
  4. MobileIE-6Ch + Stage-4 2DNR (101.6K, 1f single-frame & 8f temporal average)
  5. Lijing MultinexV24-c32 (2.57M heavy Orin reference, 25x larger)

Benchmarks:
  A. Held-out 12-camera Lijing 0LC009B2 validation set (`lijing_0lc009b2_pairs_20261214/val`)
     + 3x zoomed ROI detail/anti-mud gallery + native 1920x1080 real night YUYV video frames.
  B. Real Vehicle SA8255P `pos05` 4-camera lossless NV12 6-criteria acceptance test
     + extreme-dark vehicle night capture (`38623077.jpg`) + oncoming headlight & daytime identity check.
  C. Reparameterization parity & RTX 5090 FP32/FP16 inference latency / FPS at 960x544, 960x768, 1920x1088.
"""
from __future__ import annotations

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
import torch.nn as nn

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MNX_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
SA_ROOT = os.path.abspath(os.path.join(MNX_ROOT, ".."))
DATA_ROOT = os.environ.get("MULTINEX_DATA_ROOT", os.path.abspath(os.path.join(MNX_ROOT, "../../../data")))
OUT_DIR = os.path.join(MNX_ROOT, "video_outputs/mobileie_6ch_eval_20261221")
EXP_ROOT = os.path.join(MNX_ROOT, "experiments/mobileie_6ch_20261221")

for p in (THIS_DIR, os.path.join(SA_ROOT, "MobileIE")):
    if p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

from arch_mobileie_6ch import MobileIE6Ch, MobileIE6ChSlim, count_params

_v2_spec = importlib.util.spec_from_file_location(
    "MultinexV2_arch", os.path.join(MNX_ROOT, "basicsr/models/archs/MultinexV2_arch.py")
)
_v2_mod = importlib.util.module_from_spec(_v2_spec)
_v2_spec.loader.exec_module(_v2_mod)


# ---------------------------------------------------------------------------
# Helpers & Metrics
# ---------------------------------------------------------------------------
def to_y(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def ssim_gray(a: np.ndarray, b: np.ndarray, mask=None) -> float:
    ay, by = to_y(a).astype(np.float64), to_y(b).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1, mu2 = cv2.GaussianBlur(ay, (11, 11), 1.5), cv2.GaussianBlur(by, (11, 11), 1.5)
    sig1 = cv2.GaussianBlur(ay * ay, (11, 11), 1.5) - mu1 * mu1
    sig2 = cv2.GaussianBlur(by * by, (11, 11), 1.5) - mu2 * mu2
    sig12 = cv2.GaussianBlur(ay * by, (11, 11), 1.5) - mu1 * mu2
    smap = ((2 * mu1 * mu2 + c1) * (2 * sig12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (sig1 + sig2 + c2))
    return float(smap[mask].mean()) if mask is not None else float(smap.mean())


def sobel_mag(y: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(y.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def chroma_hf(rgb: np.ndarray, mask=None) -> float:
    r, g, b = rgb[..., 0].astype(np.float32), rgb[..., 1].astype(np.float32), rgb[..., 2].astype(np.float32)
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    cb_hp = cb - cv2.GaussianBlur(cb, (5, 5), 1.2)
    cr_hp = cr - cv2.GaussianBlur(cr, (5, 5), 1.2)
    if mask is not None:
        if mask.sum() < 50:
            return 0.0
        return float(0.5 * (cb_hp[mask].std() + cr_hp[mask].std()))
    return float(0.5 * (cb_hp.std() + cr_hp.std()))


@torch.no_grad()
def infer_pad32(model: nn.Module, img_f32: np.ndarray, device: torch.device) -> np.ndarray:
    h, w = img_f32.shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    pad = cv2.copyMakeBorder(img_f32, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else img_f32
    t = torch.from_numpy((pad / 255.0).transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(device)
    out = model(t)[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0
    return out[:h, :w].astype(np.float32)


def draw_tag(img_f32: np.ndarray, text: str, color=(255, 255, 0), scale_wh=None) -> Image.Image:
    im = Image.fromarray(np.clip(img_f32 + 0.5, 0, 255).astype(np.uint8))
    if scale_wh is not None:
        im = im.resize(scale_wh, Image.Resampling.NEAREST if scale_wh[0] > im.width else Image.Resampling.BOX)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, min(im.width, 7 * len(text) + 14), 22], fill=(0, 0, 0))
    d.text((6, 4), text, fill=color)
    return im


def load_slim_6ch(ckpt_path: str, device: torch.device) -> MobileIE6ChSlim:
    m = MobileIE6ChSlim()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m.load_state_dict(ck["params"], strict=True)
    return m.to(device).eval()


def load_orig_mobileie(device: torch.device):
    try:
        from model.lle import MobileIELLENetS
        w_path = os.path.join(SA_ROOT, "MobileIE/pretrain/lolv2_real_best_slim.pkl")
        if os.path.isfile(w_path):
            m = MobileIELLENetS(channels=12)
            m.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=False), strict=True)
            return m.to(device).eval()
    except Exception as e:
        print(f"[Warn] Could not load original MobileIE: {e}")
    return None


def load_mnx(ckpt_candidates, arch: str, ch: int, device: torch.device):
    for p in ckpt_candidates:
        if os.path.isfile(p):
            cls = {"v2": _v2_mod.MultinexV2, "v23": _v2_mod.MultinexV23, "v24": _v2_mod.MultinexV24}[arch]
            m = cls(in_ch=3, out_ch=3, base_ch=ch)
            ck = torch.load(p, map_location="cpu", weights_only=True)
            sd = ck["params"] if isinstance(ck, dict) and "params" in ck else ck
            m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
            m.eval()
            _v2_mod.fold_bn_into_conv(m)
            return m.to(device)
    return None


# ---------------------------------------------------------------------------
# Part A: Held-Out 12-Camera Lijing 0LC009B2 Evaluation + 3x ROI + Native 1080P
# ---------------------------------------------------------------------------
def eval_lijing_benchmark(device: torch.device) -> dict:
    val_dir = os.path.join(MNX_ROOT, "datasets/lijing_0lc009b2_pairs_20261214/val")
    gt_paths = sorted(glob.glob(os.path.join(val_dir, "gt", "*.png")))
    pairs = {}
    for gp in gt_paths:
        pid = os.path.splitext(os.path.basename(gp))[0]
        pairs[pid] = {
            "gt": np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32),
            "lq_1f": np.asarray(Image.open(os.path.join(val_dir, "dark_1f", f"{pid}_f00.png")).convert("RGB"), dtype=np.float32),
            "lq_8f": np.asarray(Image.open(os.path.join(val_dir, "dark_mfnr", f"{pid}_8f.png")).convert("RGB"), dtype=np.float32),
            "mask": np.asarray(Image.open(os.path.join(val_dir, "mask", f"{pid}.png")).convert("L"), dtype=np.float32) / 255.0,
        }

    models = {}
    m_orig = load_orig_mobileie(device)
    if m_orig is not None:
        models["MobileIE_Orig_4K"] = (m_orig, "lq_1f")
    m_kd = load_mnx(
        [
            os.path.join(MNX_ROOT, "experiments/v22b_c16_kd_qat_g1flat_v2/best_kd.pth"),
            os.path.join(MNX_ROOT, "pretrained_weights/avm/KD_v2_c16.pth"),
        ],
        "v2",
        16,
        device,
    )
    if m_kd is not None:
        models["MultinexV2_KDv2_169K"] = (m_kd, "lq_1f")

    p_nos4 = os.path.join(EXP_ROOT, "lijing_nostage4/best_slim_101k.pth")
    if os.path.isfile(p_nos4):
        models["MobileIE6Ch_NoStage4_101K"] = (load_slim_6ch(p_nos4, device), "lq_1f")

    p_s4 = os.path.join(EXP_ROOT, "lijing_stage4/best_slim_101k.pth")
    m_s4 = load_slim_6ch(p_s4, device)
    models["MobileIE6Ch_Stage4_101K"] = (m_s4, "lq_1f")
    models["MobileIE6Ch_Stage4_101K_8f"] = (m_s4, "lq_8f")

    m_v24 = load_mnx(
        [
            os.path.join(MNX_ROOT, "experiments/lijing_0lc009b2_v24_c32/best.pth"),
            os.path.join(MNX_ROOT, "pretrained_weights/avm/v24_c32.pth"),
        ],
        "v24",
        32,
        device,
    )
    if m_v24 is not None:
        models["Lijing_V24_c32_2.57M"] = (m_v24, "lq_1f")

    metrics = {}
    preds = {k: {} for k in models}
    print("\n=== [Benchmark A] Held-Out 12-Camera Lijing 0LC009B2 (960x540 YUYV) ===")
    for name, (net, inp_key) in models.items():
        per = {}
        save_d = os.path.join(OUT_DIR, "lijing_12cam", name)
        os.makedirs(save_d, exist_ok=True)
        for pid, d in pairs.items():
            lq = d[inp_key]
            gt, mask = d["gt"], d["mask"]
            pr = infer_pad32(net, lq, device)
            preds[name][pid] = pr
            Image.fromarray(np.clip(pr + 0.5, 0, 255).astype(np.uint8)).save(os.path.join(save_d, f"{pid}.png"))

            vm = mask > 0.5
            mse = float(np.mean((pr[vm] - gt[vm]) ** 2))
            psnr = 10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8))
            ssim = ssim_gray(pr, gt, vm)
            y_in, y_pr, y_gt = to_y(lq), to_y(pr), to_y(gt)
            dm = vm & (y_in < 25.0)
            r, g, b = pr[..., 0], pr[..., 1], pr[..., 2]
            cb_lf = cv2.GaussianBlur(-0.168736 * r - 0.331264 * g + 0.5 * b, (21, 21), 5.0)
            cr_lf = cv2.GaussianBlur(0.5 * r - 0.418688 * g - 0.081312 * b, (21, 21), 5.0)
            y_lf_err = np.abs(cv2.GaussianBlur(y_pr - y_gt, (25, 25), 6.0))
            mud_ch = float(0.5 * (cb_lf[dm].std() + cr_lf[dm].std())) if dm.sum() > 500 else 0.0
            mud_y = float(y_lf_err[dm].mean()) if dm.sum() > 500 else 0.0
            g_exc = float(g[dm].mean() - 0.5 * (r[dm].mean() + b[dm].mean())) if dm.sum() > 500 else 0.0
            hp_p = (y_pr - cv2.GaussianBlur(y_pr, (5, 5), 1.2))[vm]
            hp_g = (y_gt - cv2.GaussianBlur(y_gt, (5, 5), 1.2))[vm]
            hp_p, hp_g = hp_p - hp_p.mean(), hp_g - hp_g.mean()
            hp_ncc = float(np.dot(hp_p, hp_g) / (np.linalg.norm(hp_p) * np.linalg.norm(hp_g) + 1e-8))
            per[pid] = dict(psnr=psnr, ssim=ssim, mud_chroma=mud_ch, mud_luma=mud_y, g_exc=g_exc, hp_ncc=hp_ncc)

        agg = {k: float(np.mean([v[k] for v in per.values()])) for k in next(iter(per.values()))}
        agg["params"] = count_params(net)
        agg["per_pair"] = per
        metrics[name] = agg
        print(
            f"  {name:28s} ({agg['params']/1e3:6.1f}K) | PSNR={agg['psnr']:.2f} SSIM={agg['ssim']:.4f} "
            f"| mud_ch={agg['mud_chroma']:.2f} mud_Y={agg['mud_luma']:.2f} g_exc={agg['g_exc']:+.2f} hpNCC={agg['hp_ncc']:.3f}",
            flush=True,
        )

    # 1. Full-frame 4-scene visual comparison sheet
    vis_pids = [
        "office_02__pos01_20261212_194653_v0",
        "office_02__pos01_20261212_194653_v1",
        "pos04_20261212_190612_v0",
        "pos10_20261212_192724_v1",
    ]
    show_cols = [
        c
        for c in [
            "MobileIE_Orig_4K",
            "MobileIE6Ch_NoStage4_101K",
            "MobileIE6Ch_Stage4_101K",
            "MobileIE6Ch_Stage4_101K_8f",
            "Lijing_V24_c32_2.57M",
        ]
        if c in preds
    ]
    tw, th = 420, 236
    rows_pil = []
    for pid in vis_pids:
        if pid not in pairs:
            continue
        d = pairs[pid]
        short = pid.split("_2026")[0] + "_" + pid.rsplit("_", 1)[-1]
        tiles = [draw_tag(np.clip(d["lq_1f"] * 3.0, 0, 255), f"Input(x3) {short}", (255, 220, 120), (tw, th))]
        for c in show_cols:
            m = metrics[c]["per_pair"][pid]
            lbl = c.replace("MobileIE6Ch_", "MIE6Ch_").replace("_101K", "")
            clr = (80, 255, 120) if "Stage4" in c and "No" not in c else (255, 255, 0)
            tiles.append(draw_tag(preds[c][pid], f"{lbl} P={m['psnr']:.1f} N={m['hp_ncc']:.2f}", clr, (tw, th)))
        tiles.append(draw_tag(d["gt"], "Lit Reference GT", (120, 230, 255), (tw, th)))
        row_im = Image.new("RGB", (tw * len(tiles), th))
        for i, t in enumerate(tiles):
            row_im.paste(t, (i * tw, 0))
        rows_pil.append(row_im)
    if rows_pil:
        full_sheet = Image.new("RGB", (rows_pil[0].width, th * len(rows_pil)))
        for i, r in enumerate(rows_pil):
            full_sheet.paste(r, (0, i * th))
        full_sheet.save(os.path.join(OUT_DIR, "lijing_full_comparison.png"))

    # 2. 3x Zoomed ROI Detail & Anti-Mud Gallery (blinds, black desk, marble floor, caution tape, cables)
    rois = [
        ("Blinds_Slats", "office_02__pos01_20261212_194653_v0", (5, 105, 145, 210)),
        ("BlackDesk_Monitor", "office_02__pos01_20261212_194653_v1", (290, 180, 430, 285)),
        ("MarbleFloor_AntiMud", "pos04_20261212_190612_v0", (310, 340, 450, 445)),
        ("Tape_ChairMesh", "office_02__pos01_20261212_194653_v0", (220, 320, 360, 425)),
        ("LabCables_Floor", "pos10_20261212_192724_v1", (360, 260, 500, 365)),
    ]
    zw, zh = 360, 270
    roi_rows = []
    for rname, pid, (x0, y0, x1, y1) in rois:
        if pid not in pairs:
            continue
        d = pairs[pid]
        tiles = [draw_tag(np.clip(d["lq_1f"][y0:y1, x0:x1] * 3.5, 0, 255), f"{rname} In(x3.5)", (255, 220, 120), (zw, zh))]
        for c in show_cols:
            lbl = c.replace("MobileIE6Ch_", "MIE6Ch_").replace("_101K", "")
            clr = (80, 255, 120) if "Stage4" in c and "No" not in c else (255, 255, 0)
            tiles.append(draw_tag(preds[c][pid][y0:y1, x0:x1], lbl, clr, (zw, zh)))
        tiles.append(draw_tag(d["gt"][y0:y1, x0:x1], "Lit GT (3x)", (120, 230, 255), (zw, zh)))
        rim = Image.new("RGB", (zw * len(tiles), zh))
        for i, t in enumerate(tiles):
            rim.paste(t, (i * zw, 0))
        roi_rows.append(rim)
    if roi_rows:
        roi_sheet = Image.new("RGB", (roi_rows[0].width, zh * len(roi_rows)))
        for i, r in enumerate(roi_rows):
            roi_sheet.paste(r, (0, i * zh))
        roi_sheet.save(os.path.join(OUT_DIR, "lijing_roi_zoom_3x.png"))

    # 3. Native 1920x1080 Independent Night YUYV Validation (`lijing_0lc009b2_validation_20261218`)
    v18_dir = os.path.join(MNX_ROOT, "datasets/lijing_0lc009b2_validation_20261218/val_20261218_000029_64f")
    if os.path.isdir(v18_dir):
        yuyvs = sorted(glob.glob(os.path.join(v18_dir, "video*.yuyv")))[:2]
        n1080_rows = []
        for yp in yuyvs:
            cname = os.path.splitext(os.path.basename(yp))[0]
            mm = np.memmap(yp, dtype=np.uint8, mode="r", shape=(64, 1080, 960, 4))
            f0 = mm[10].astype(np.float32)
            Y = np.empty((1080, 1920), dtype=np.float32)
            Y[:, 0::2], Y[:, 1::2] = f0[:, :, 0], f0[:, :, 2]
            U = np.repeat(f0[:, :, 1], 2, axis=1) - 128.0
            V = np.repeat(f0[:, :, 3], 2, axis=1) - 128.0
            rgb1080 = np.clip(np.stack([Y + 1.402 * V, Y - 0.344136 * U - 0.714136 * V, Y + 1.772 * U], axis=-1), 0, 255)
            # Test both direct 1080p inference and 2x2 area downscale -> 540p inference -> 1080p
            pr_1080 = infer_pad32(m_s4, rgb1080, device)
            rgb540 = cv2.resize(rgb1080, (960, 540), interpolation=cv2.INTER_AREA)
            pr_540 = cv2.resize(infer_pad32(m_s4, rgb540, device), (1920, 1080), interpolation=cv2.INTER_CUBIC)
            orig_1080 = infer_pad32(m_orig, rgb1080, device) if m_orig is not None else np.clip(rgb1080 * 4.0, 0, 255)
            tiles = [
                draw_tag(rgb1080, f"1080P Raw {cname} (Y={to_y(rgb1080).mean():.1f})", (255, 220, 120), (480, 270)),
                draw_tag(orig_1080, "Original MobileIE (4K LOLv2R)", (255, 180, 180), (480, 270)),
                draw_tag(pr_1080, "Ours MobileIE-6Ch+Stage4 (1080P Direct)", (80, 255, 120), (480, 270)),
                draw_tag(pr_540, "Ours MobileIE-6Ch+Stage4 (540P Fast)", (120, 255, 220), (480, 270)),
            ]
            rim = Image.new("RGB", (480 * 4, 270))
            for i, t in enumerate(tiles):
                rim.paste(t, (i * 480, 0))
            n1080_rows.append(rim)
        if n1080_rows:
            s1080 = Image.new("RGB", (480 * 4, 270 * len(n1080_rows)))
            for i, r in enumerate(n1080_rows):
                s1080.paste(r, (0, i * 270))
            s1080.save(os.path.join(OUT_DIR, "lijing_native1080p_night.png"))

    return metrics


# ---------------------------------------------------------------------------
# Part B: Real Vehicle SA8255P pos05 6-Criteria + Extreme-Dark Night + Headlight Safety
# ---------------------------------------------------------------------------
def eval_avm_benchmark(device: torch.device) -> dict:
    ds_dir = os.path.join(MNX_ROOT, "datasets/avm_real_nv12_paired_20261203")
    cams = {}
    for c in range(4):
        low = np.asarray(
            Image.open(os.path.join(ds_dir, f"paired_png/low/pos05_cam{c}.png")).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        gt = np.asarray(
            Image.open(os.path.join(ds_dir, f"paired_png/gt/pos05_cam{c}.png")).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        raw_nv = np.fromfile(os.path.join(ds_dir, f"pos05/dark/cam{c}_1920x1536_8f.nv12"), dtype=np.uint8)
        fsz = 1920 * 1536 * 3 // 2
        fr = raw_nv[: (len(raw_nv) // fsz) * fsz].reshape(-1, 1536 * 3 // 2, 1920)
        acc = []
        for f in fr:
            Y = f[:1536, :].astype(np.float32)
            uv = f[1536:, :].reshape(768, 960, 2).astype(np.float32)
            U = np.repeat(np.repeat(uv[..., 0], 2, 0), 2, 1) - 128.0
            V = np.repeat(np.repeat(uv[..., 1], 2, 0), 2, 1) - 128.0
            acc.append(np.clip(np.stack([Y + 1.402 * V, Y - 0.344136 * U - 0.714136 * V, Y + 1.772 * U], -1), 0, 255))
        d8 = cv2.resize(np.mean(acc, axis=0), (960, 768), interpolation=cv2.INTER_AREA).astype(np.float32)
        cams[c] = {"low": low, "d8": d8, "gt": gt}

    flat_floors = [
        ("cam0_floor_dark", 0, (460, 390, 140, 100)),
        ("cam0_floor_left", 0, (190, 390, 120, 90)),
        ("cam2_floor_flat", 2, (250, 410, 130, 100)),
        ("cam3_floor_flat", 3, (560, 430, 110, 100)),
    ]
    edge_rois = [
        ("thin_cables", 0, (110, 260, 130, 120)),
        ("dark_robot", 0, (740, 290, 130, 120)),
        ("text_zuoshi", 2, (400, 465, 110, 80)),
        ("shutter_slats", 3, (400, 165, 130, 110)),
    ]

    models = {}
    m_orig = load_orig_mobileie(device)
    if m_orig is not None:
        models["MobileIE_Orig_4K"] = m_orig
    m_kd = load_mnx(
        [
            os.path.join(MNX_ROOT, "experiments/v22b_c16_kd_qat_g1flat_v2/best_kd.pth"),
            os.path.join(MNX_ROOT, "pretrained_weights/avm/KD_v2_c16.pth"),
        ],
        "v2",
        16,
        device,
    )
    if m_kd is not None:
        models["MultinexV2_KDv2_169K"] = m_kd
    m_avm = load_slim_6ch(os.path.join(EXP_ROOT, "avm_stage4/best_slim_101k.pth"), device)
    models["MobileIE6Ch_Stage4_101K"] = m_avm

    print("\n=== [Benchmark B] Real Vehicle SA8255P pos05 (4x 960x768 NV12) ===")
    metrics = {}
    preds = {k: {} for k in models}
    for name, net in models.items():
        psnrs, ssims, full_chs, dark_chs = [], [], [], []
        for c in range(4):
            pr = infer_pad32(net, cams[c]["low"], device)
            preds[name][c] = pr
            mse = float(np.mean((pr - cams[c]["gt"]) ** 2))
            psnrs.append(10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8)))
            ssims.append(ssim_gray(pr, cams[c]["gt"]))
            full_chs.append(chroma_hf(pr))
            yin = to_y(cams[c]["low"])
            dark_chs.append(chroma_hf(pr, yin < 30.0))
        g_excs = []
        for _, c, (x, y, w, h) in flat_floors:
            patch = preds[name][c][y : y + h, x : x + w]
            g_excs.append(float(patch[..., 1].mean() - 0.5 * (patch[..., 0].mean() + patch[..., 2].mean())))
        e_nccs, e_sobels = {}, {}
        for ename, c, (x, y, w, h) in edge_rois:
            p_roi = preds[name][c][y : y + h, x : x + w]
            r8_roi = cams[c]["d8"][y : y + h, x : x + w]
            gt_roi = cams[c]["gt"][y : y + h, x : x + w]
            hp_p = (to_y(p_roi) - cv2.GaussianBlur(to_y(p_roi), (5, 5), 1.2)).ravel()
            hp_r = (to_y(r8_roi) - cv2.GaussianBlur(to_y(r8_roi), (5, 5), 1.2)).ravel()
            hp_p, hp_r = hp_p - hp_p.mean(), hp_r - hp_r.mean()
            e_nccs[ename] = float(np.dot(hp_p, hp_r) / (np.linalg.norm(hp_p) * np.linalg.norm(hp_r) + 1e-8))
            e_sobels[ename] = round(100.0 * float(sobel_mag(to_y(p_roi)).mean()) / max(float(sobel_mag(to_y(gt_roi)).mean()), 1e-6), 1)

        agg = dict(
            params=count_params(net),
            psnr=float(np.mean(psnrs)),
            ssim=float(np.mean(ssims)),
            full_ch=float(np.mean(full_chs)),
            dark30_ch=float(np.mean(dark_chs)),
            g_exc=float(np.mean(g_excs)),
            edge_ncc=e_nccs,
            edge_sobel_pct=e_sobels,
        )
        metrics[name] = agg
        ncc_str = "/".join(f"{v:.3f}" for v in e_nccs.values())
        print(
            f"  {name:28s} ({agg['params']/1e3:6.1f}K) | PSNR={agg['psnr']:.2f} SSIM={agg['ssim']:.4f} "
            f"| full_ch={agg['full_ch']:.3f} dark30_ch={agg['dark30_ch']:.3f} G_exc={agg['g_exc']:+.2f} | NCC={ncc_str}",
            flush=True,
        )

    # Save pos05 3x zoomed ROI comparison sheet
    zw, zh = 320, 240
    roi_rows = []
    for ename, c, (x, y, w, h) in edge_rois + [("floor_dark_mud", 0, (460, 390, 140, 100))]:
        tiles = [draw_tag(np.clip(cams[c]["low"][y : y + h, x : x + w] * 2.5, 0, 255), f"{ename} In(x2.5)", (255, 220, 120), (zw, zh))]
        for name in models:
            clr = (80, 255, 120) if "MobileIE6Ch" in name else (255, 255, 0)
            lbl = name.replace("_101K", "").replace("_169K", "")
            tiles.append(draw_tag(preds[name][c][y : y + h, x : x + w], lbl, clr, (zw, zh)))
        tiles.append(draw_tag(cams[c]["gt"][y : y + h, x : x + w], "Vehicle GT (3x)", (120, 230, 255), (zw, zh)))
        rim = Image.new("RGB", (zw * len(tiles), zh))
        for i, t in enumerate(tiles):
            rim.paste(t, (i * zw, 0))
        roi_rows.append(rim)
    if roi_rows:
        psheet = Image.new("RGB", (roi_rows[0].width, zh * len(roi_rows)))
        for i, r in enumerate(roi_rows):
            psheet.paste(r, (0, i * zh))
        psheet.save(os.path.join(OUT_DIR, "avm_pos05_rois_3x.png"))

    # Real extreme-dark vehicle night frame (38623077.jpg) + Daytime identity + Synthetic Oncoming Headlight safety check
    dark_f = sorted(glob.glob(os.path.join(DATA_ROOT, "captured_avm_data_261130/front/*38623077*.jpg")))
    day_f = sorted(glob.glob(os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/front/*.jpg")))
    safety = {}
    scene_rows = []
    test_scenes = []
    if dark_f:
        im_dark = np.asarray(Image.open(dark_f[0]).convert("RGB").resize((960, 768), Image.Resampling.BOX), dtype=np.float32)
        test_scenes.append(("ExtremeDark_Y5.6", im_dark))
        # Create realistic night scene with pure-white oncoming headlight core RGB(255,255,255)
        im_hl = im_dark.copy()
        cv2.circle(im_hl, (480, 320), 28, (255.0, 255.0, 255.0), -1)
        im_hl = cv2.GaussianBlur(im_hl, (15, 15), 4.0)
        cv2.circle(im_hl, (480, 320), 14, (255.0, 255.0, 255.0), -1)
        test_scenes.append(("Night_Headlight_255", im_hl))
    if day_f:
        im_day = np.asarray(Image.open(day_f[10]).convert("RGB").resize((960, 768), Image.Resampling.BOX), dtype=np.float32)
        test_scenes.append(("Daytime_Identity", im_day))

    for sname, img in test_scenes:
        tiles = [draw_tag(img, f"{sname} Input (Y={to_y(img).mean():.1f})", (255, 220, 120), (384, 307))]
        safety[sname] = {}
        for mname, net in models.items():
            pr = infer_pad32(net, img, device)
            if "Headlight" in sname:
                core_rgb = [round(float(v), 1) for v in pr[320, 480]]
                safety[sname][mname] = {"lamp_core_rgb": core_rgb, "mean_y": round(float(to_y(pr).mean()), 1)}
                tag = f"{mname.split('_')[0]} Core={int(min(core_rgb))}"
            else:
                safety[sname][mname] = {"mean_y": round(float(to_y(pr).mean()), 1)}
                tag = f"{mname} (Y={to_y(pr).mean():.1f})"
            clr = (80, 255, 120) if "MobileIE6Ch" in mname else (255, 255, 0)
            tiles.append(draw_tag(pr, tag, clr, (384, 307)))
        rim = Image.new("RGB", (384 * len(tiles), 307))
        for i, t in enumerate(tiles):
            rim.paste(t, (i * 384, 0))
        scene_rows.append(rim)
    if scene_rows:
        ssheet = Image.new("RGB", (scene_rows[0].width, 307 * len(scene_rows)))
        for i, r in enumerate(scene_rows):
            ssheet.paste(r, (0, i * 307))
        ssheet.save(os.path.join(OUT_DIR, "avm_real_night_headlight_daytime.png"))

    metrics["safety_checks"] = safety
    return metrics


# ---------------------------------------------------------------------------
# Part C: Speed / Latency Benchmark on RTX 5090 (FP32 & FP16)
# ---------------------------------------------------------------------------
@torch.no_grad()
def benchmark_speed(device: torch.device) -> dict:
    m = MobileIE6ChSlim().to(device).eval()
    m_fp16 = MobileIE6ChSlim().to(device).half().eval()
    speed = {}
    for h, w in [(544, 960), (768, 960), (1088, 1920)]:
        x32 = torch.rand(1, 3, h, w, device=device, dtype=torch.float32)
        x16 = x32.half()
        for _ in range(15):
            _ = m(x32)
            _ = m_fp16(x16)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        iters = 80
        for _ in range(iters):
            _ = m(x32)
        torch.cuda.synchronize(device)
        ms32 = (time.perf_counter() - t0) * 1000.0 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = m_fp16(x16)
        torch.cuda.synchronize(device)
        ms16 = (time.perf_counter() - t0) * 1000.0 / iters
        speed[f"{w}x{h}"] = {
            "fp32_ms": round(ms32, 3),
            "fp32_fps": round(1000.0 / ms32, 1),
            "fp16_ms": round(ms16, 3),
            "fp16_fps": round(1000.0 / ms16, 1),
        }
        print(f"[Speed {w}x{h}] FP32: {ms32:.2f} ms ({1000/ms32:.1f} FPS) | FP16: {ms16:.2f} ms ({1000/ms16:.1f} FPS)")
    return speed


def export_and_verify_slim_pair(exp_subdir: str, onnx_name: str, h: int, w: int, device: torch.device) -> dict:
    mb_path = os.path.join(EXP_ROOT, exp_subdir, "best_multibranch.pth")
    sl_path = os.path.join(EXP_ROOT, exp_subdir, "best_slim_101k.pth")
    mb = MobileIE6Ch().to(device).eval()
    sl = MobileIE6ChSlim().to(device).eval()
    mb.load_state_dict(torch.load(mb_path, map_location="cpu", weights_only=True)["params"], strict=True)
    ck_sl = torch.load(sl_path, map_location="cpu", weights_only=True)
    sl.load_state_dict(ck_sl["params"], strict=True)

    orig_m, orig_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        x = torch.rand(1, 3, 256, 256, device=device)
        diff = float((mb(x) - sl(x)).abs().max().item())
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = orig_m, orig_c

    onnx_out = os.path.join(EXP_ROOT, exp_subdir, onnx_name)
    sl_cpu = MobileIE6ChSlim().eval()
    sl_cpu.load_state_dict(ck_sl["params"], strict=True)
    dummy = torch.rand(1, 3, h, w, dtype=torch.float32)
    torch.onnx.export(
        sl_cpu,
        dummy,
        onnx_out,
        opset_version=13,
        export_params=True,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )
    return {
        "train_params": count_params(mb),
        "slim_params": count_params(sl),
        "max_abs_diff": diff,
        "slim_ckpt_kb": round(os.path.getsize(sl_path) / 1024.0, 1),
        "onnx_path": onnx_out,
        "onnx_kb": round(os.path.getsize(onnx_out) / 1024.0, 1),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    reparam_res = {
        "lijing_stage4": export_and_verify_slim_pair("lijing_stage4", "mobileie_6ch_lijing_960x544.onnx", 544, 960, device),
        "avm_stage4": export_and_verify_slim_pair("avm_stage4", "mobileie_6ch_avm_960x768.onnx", 768, 960, device),
        "lijing_nostage4": export_and_verify_slim_pair("lijing_nostage4", "mobileie_6ch_lijing_nostage4_960x544.onnx", 544, 960, device),
    }
    print("[Reparam & ONNX]", json.dumps(reparam_res, indent=2))
    lijing_res = eval_lijing_benchmark(device)
    avm_res = eval_avm_benchmark(device)
    speed_res = benchmark_speed(device)

    report = {
        "model": "MobileIE-6Ch (Multi-Branch Reparameterized -> 101,632 Slimmed Params)",
        "reparameterization_and_onnx": reparam_res,
        "lijing_12cam_heldout": lijing_res,
        "avm_pos05_and_safety": avm_res,
        "rtx5090_speed": speed_res,
    }
    with open(os.path.join(OUT_DIR, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[All Done] Full report & visual galleries saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
