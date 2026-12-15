#!/usr/bin/env python3
"""Stage 1 & Stage 2 Diagnostic Experiments (Zero Retraining, Zero Weight Modification).

Stage 1 (Fixed 8-frame average input across all 12 held-out Lijing cameras):
  A: V24-c24 original (hf_out = 100%)
  B: V24-c24 hf_out = 75%
  C: V24-c24 hf_out = 50%
  D: V24-c24 hf_out = 25%
  E: V24-c24 hf_out = 0%
  F: V23-c48 original (sharpness control)
  G: V24-c24 Gain/Offset Rebalance (reduce flat offset by 50%, scale gain to preserve meanY, hf=50%)

Stage 2 (Camera & Downscale Detail Ceiling: 1080P native vs 540P vs 8f stretched vs V24 vs GT):
  Reads native 1920x1080 Full-Range YUYV directly from $MULTINEX_DATA_ROOT/night_pairs
  for the exact same held-out scenes & 5 focus ROIs:
    1. Blinds (office_02 pos01 v0)
    2. Chair mesh (office_02 pos01 v0)
    3. Chair wheels (pos04 v0)
    4. Signage / Text (office_02 pos01 v1/v2 snack bag & text)
    5. Floor + caution tape (pos04 v0 marble floor & office_02 pos01 v0 floor)

Outputs saved to: video_outputs/lijing_stage1_stage2_20261215/
"""

from __future__ import annotations

import csv
import glob
import importlib.util
import json
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
VAL_DIR = os.path.join(ROOT, "datasets/lijing_0lc009b2_pairs_20261214/val")
RAW_NIGHT_PAIRS = os.path.join(os.environ.get("MULTINEX_DATA_ROOT", os.path.abspath(os.path.join(ROOT, "../../../data"))), "night_pairs")
OUT_DIR = os.path.join(ROOT, "video_outputs/lijing_stage1_stage2_20261215")

_spec = importlib.util.spec_from_file_location("MultinexV2_arch", os.path.join(ROOT, "basicsr/models/archs/MultinexV2_arch.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def to_y(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def ssim_gray(a, b, mask=None):
    ay, by = to_y(a).astype(np.float64), to_y(b).astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(ay, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(by, (11, 11), 1.5)
    sig1 = cv2.GaussianBlur(ay * ay, (11, 11), 1.5) - mu1 * mu1
    sig2 = cv2.GaussianBlur(by * by, (11, 11), 1.5) - mu2 * mu2
    sig12 = cv2.GaussianBlur(ay * by, (11, 11), 1.5) - mu1 * mu2
    smap = ((2 * mu1 * mu2 + C1) * (2 * sig12 + C2)) / ((mu1 * mu1 + mu2 * mu2 + C1) * (sig1 + sig2 + C2))
    return float(smap[mask].mean()) if mask is not None else float(smap.mean())


def hp_y(rgb: np.ndarray) -> np.ndarray:
    y = to_y(rgb)
    return y - cv2.GaussianBlur(y, (5, 5), 1.2)


def hp_ncc(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    a = hp_y(pred)[mask]
    b = hp_y(gt)[mask]
    a = a - a.mean()
    b = b - b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def flat_dark_mask(dark64: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Exact definition from lijing_blur_check: dark64 Y < 25, valid mask, and GT 11x11 local std < 2.5."""
    yd = to_y(dark64)
    yg = to_y(gt)
    mu = cv2.boxFilter(yg, cv2.CV_32F, (11, 11))
    var = np.maximum(cv2.boxFilter(yg * yg, cv2.CV_32F, (11, 11)) - mu * mu, 0.0)
    std_g = np.sqrt(var)
    return (valid_mask > 0.5) & (yd < 25.0) & (std_g < 2.5)


def slat_contrast_dn(img_rgb: np.ndarray, gt_rgb: np.ndarray, roi_xyxy) -> float:
    """Exact stripe contrast metric from lijing_blur_check: top 25% minus bottom 25% GT-HF pixel locations."""
    x0, y0, x1, y1 = roi_xyxy
    hp_g = hp_y(gt_rgb[y0:y1, x0:x1])
    hp_p = hp_y(img_rgb[y0:y1, x0:x1])
    q75 = np.percentile(hp_g, 75)
    q25 = np.percentile(hp_g, 25)
    hi = hp_g >= q75
    lo = hp_g <= q25
    return float(hp_p[hi].mean() - hp_p[lo].mean())


def yuyv_to_rgb_full(raw_u8: np.ndarray, w: int = 1920, h: int = 1080) -> np.ndarray:
    yuyv = raw_u8.reshape(h, w // 2, 4).astype(np.float32)
    Y = np.empty((h, w), dtype=np.float32)
    Y[:, 0::2] = yuyv[:, :, 0]
    Y[:, 1::2] = yuyv[:, :, 2]
    U = np.repeat(yuyv[:, :, 1], 2, axis=1) - 128.0
    V = np.repeat(yuyv[:, :, 3], 2, axis=1) - 128.0
    return np.clip(np.stack([Y + 1.402 * V, Y - 0.344136 * U - 0.714136 * V, Y + 1.772 * U], axis=-1), 0.0, 255.0)


def load_model(ckpt_path, arch, base_ch, device):
    cls = {"v23": _mod.MultinexV23, "v24": _mod.MultinexV24}[arch]
    m = cls(in_ch=3, out_ch=3, base_ch=base_ch)
    if not os.path.isfile(ckpt_path):
        ckpt_path = os.path.join(ROOT, "pretrained_weights", "avm", f"{arch}_c{base_ch}.pth")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m.to(device)


@torch.no_grad()
def forward_v24_controlled(
    model,
    img_f32: np.ndarray,
    device: torch.device,
    hf_scale: float = 1.0,
    offset_scale: float = 1.0,
    rebalance_gain: bool = False,
):
    """Run V24 forward pass with exact in-memory control over hf_out scale and gain/offset balance."""
    h, w = img_f32.shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    pad = cv2.copyMakeBorder(img_f32, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else img_f32
    x = torch.from_numpy((pad / 255.0).transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(device)
    hp, wp = x.shape[-2:]

    x_un = model.unshuffle(x)
    e1 = model.enc1_2(model.enc1_1(x_un))
    e2 = model.enc2_2(model.enc2_1(model.down1(e1)))
    e3 = model.enc3_2(model.enc3_1(model.down2(e2)))
    e4 = model.enc4_1(model.down3(e3))
    b = model.bot_se(model.bot_1(model.down4(e4)))
    b = b + model.global_fc(b)

    d4 = model.dec4(model.up4_proj(F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False)) + e4)
    d3 = model.dec3(model.up3_proj(F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False)) + e3)
    d2 = model.dec2(model.up2_proj(F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)) + e2)

    illum_8 = model.illum_head(d3)
    illum_full = F.interpolate(illum_8, size=(hp, wp), mode="bilinear", align_corners=False)
    gain = 1.0 + model.max_gain * torch.sigmoid(illum_full[:, : model.out_ch, :, :])
    pedestal = 0.06 + 0.16 * torch.tanh(illum_full[:, model.out_ch :, :, :])

    if offset_scale != 1.0:
        removed_offset = pedestal * (1.0 - offset_scale)
        pedestal = pedestal * offset_scale
        if rebalance_gain:
            # Transfer removed flat offset into smooth multiplicative gain (computed from smoothed x so noise isn't amplified locally)
            x_smooth = F.avg_pool2d(x, kernel_size=15, stride=1, padding=7).clamp(min=0.04)
            delta_gain = (removed_offset / x_smooth).clamp(0.0, 5.0)
            gain = (gain + delta_gain).clamp(1.0, 14.0)

    d1 = model.dec1(model.up1_proj(F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)) + e1)
    dec_part = model.shuffle(model.detail_head(d1))
    hf_part = model.hf_out(model.hf_in(x))
    detail = 0.15 * torch.tanh(dec_part + hf_scale * hf_part)

    out = torch.clamp(x * gain + pedestal + detail, 0.0, 1.0)
    out_np = out[0].permute(1, 2, 0).cpu().numpy()[:h, :w] * 255.0
    base_np = torch.clamp(x * gain + pedestal, 0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()[:h, :w] * 255.0
    return out_np.astype(np.float32), {
        "gain_part_Y": float(to_y((x * gain)[0].permute(1, 2, 0).cpu().numpy()[:h, :w] * 255.0).mean()),
        "offset_part_Y": float(to_y(pedestal[0].permute(1, 2, 0).cpu().numpy()[:h, :w] * 255.0).mean()),
        "base_np": base_np.astype(np.float32),
    }


@torch.no_grad()
def forward_v23(model, img_f32: np.ndarray, device: torch.device) -> np.ndarray:
    h, w = img_f32.shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    pad = cv2.copyMakeBorder(img_f32, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else img_f32
    x = torch.from_numpy((pad / 255.0).transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(device)
    out = model(x)[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()[:h, :w] * 255.0
    return out.astype(np.float32)


def label_tile(img_f32: np.ndarray, text: str, color=(255, 255, 0)) -> Image.Image:
    im = Image.fromarray(np.clip(img_f32 + 0.5, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, min(im.width, 7 * len(text) + 12), 18], fill=(0, 0, 0))
    d.text((4, 2), text, fill=color)
    return im


def run_stage1(v24, v23, device):
    print("\n================ STAGE 1: Fixed 8f Input — 12-Cam Ablation (A..G) ================")
    gt_paths = sorted(glob.glob(os.path.join(VAL_DIR, "gt", "*.png")))
    if not gt_paths:
        raise SystemExit(f"Missing validation pairs in {VAL_DIR}. Run prepare_night_pairs.py first.")
    data = {}
    for gp in gt_paths:
        pid = os.path.splitext(os.path.basename(gp))[0]
        data[pid] = {
            "gt": np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32),
            "lq_1f": np.asarray(Image.open(os.path.join(VAL_DIR, "dark_1f", f"{pid}_f00.png")).convert("RGB"), dtype=np.float32),
            "lq_8f": np.asarray(Image.open(os.path.join(VAL_DIR, "dark_mfnr", f"{pid}_8f.png")).convert("RGB"), dtype=np.float32),
            "lq_64f": np.asarray(Image.open(os.path.join(VAL_DIR, "dark_mfnr", f"{pid}_64f.png")).convert("RGB"), dtype=np.float32),
            "mask": np.asarray(Image.open(os.path.join(VAL_DIR, "mask", f"{pid}.png")).convert("L"), dtype=np.float32) / 255.0,
        }

    exps = [
        ("A_V24_hf100", "v24", dict(hf_scale=1.00, offset_scale=1.0, rebalance_gain=False)),
        ("B_V24_hf075", "v24", dict(hf_scale=0.75, offset_scale=1.0, rebalance_gain=False)),
        ("C_V24_hf050", "v24", dict(hf_scale=0.50, offset_scale=1.0, rebalance_gain=False)),
        ("D_V24_hf025", "v24", dict(hf_scale=0.25, offset_scale=1.0, rebalance_gain=False)),
        ("E_V24_hf000", "v24", dict(hf_scale=0.00, offset_scale=1.0, rebalance_gain=False)),
        ("F_V23_c48",   "v23", {}),
        ("G_V24_GainUp_hf50", "v24", dict(hf_scale=0.50, offset_scale=0.50, rebalance_gain=True)),
    ]

    preds = {name: {} for name, _, _ in exps}
    summary = {}
    csv_rows = []

    blinds_pid = "office_02__pos01_20261212_194653_v0"
    blinds_roi = (70, 267, 104, 332)
    mesh_roi = (170, 268, 215, 305)

    # Also log raw 8f input hpNCC & slat contrast
    in_nccs = [hp_ncc(d["lq_8f"], d["gt"], d["mask"] > 0.5) for d in data.values()]
    in_slat = slat_contrast_dn(data[blinds_pid]["lq_8f"], data[blinds_pid]["gt"], blinds_roi)
    print(f"  [Ref Input 8f] mean_hpNCC={np.mean(in_nccs):.3f} | lower_slats_contrast={in_slat:.2f} DN")

    for name, kind, kw in exps:
        psnrs, ssims, nccs, flats, mud_ys, mud_chs = [], [], [], [], [], []
        for pid, d in data.items():
            if kind == "v24":
                pr, info = forward_v24_controlled(v24, d["lq_8f"], device, **kw)
            else:
                pr = forward_v23(v23, d["lq_8f"], device)
            preds[name][pid] = pr

            vm = d["mask"] > 0.5
            mse = float(np.mean((pr[vm] - d["gt"][vm]) ** 2))
            psnr = 10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8))
            ssim = ssim_gray(pr, d["gt"], vm)
            ncc = hp_ncc(pr, d["gt"], vm)

            fm = flat_dark_mask(d["lq_64f"], d["gt"], d["mask"])
            flat_std = float(hp_y(pr)[fm].std()) if fm.sum() > 200 else float("nan")

            dm = vm & (to_y(d["lq_64f"]) < 25.0)
            y_lf_err = np.abs(cv2.GaussianBlur(to_y(pr) - to_y(d["gt"]), (25, 25), 6.0))
            mud_y = float(y_lf_err[dm].mean()) if dm.sum() > 500 else 0.0
            r, g, b = pr[..., 0], pr[..., 1], pr[..., 2]
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b
            mud_ch = float(0.5 * (cv2.GaussianBlur(cb, (21, 21), 5.0)[dm].std() + cv2.GaussianBlur(cr, (21, 21), 5.0)[dm].std())) if dm.sum() > 500 else 0.0

            psnrs.append(psnr); ssims.append(ssim); nccs.append(ncc)
            if not math.isnan(flat_std):
                flats.append(flat_std)
            mud_ys.append(mud_y); mud_chs.append(mud_ch)
            csv_rows.append(dict(exp=name, pid=pid, psnr=round(psnr, 3), ssim=round(ssim, 4), hp_ncc=round(ncc, 4), flat_hp_std=round(flat_std, 4), mud_y=round(mud_y, 3), mud_ch=round(mud_ch, 3)))

        slat_c = slat_contrast_dn(preds[name][blinds_pid], data[blinds_pid]["gt"], blinds_roi)
        mesh_c = slat_contrast_dn(preds[name][blinds_pid], data[blinds_pid]["gt"], mesh_roi)
        summary[name] = {
            "psnr": round(float(np.mean(psnrs)), 3),
            "ssim": round(float(np.mean(ssims)), 4),
            "hp_ncc": round(float(np.mean(nccs)), 4),
            "flat_hp_std": round(float(np.mean(flats)), 3),
            "mud_y": round(float(np.mean(mud_ys)), 2),
            "mud_ch": round(float(np.mean(mud_chs)), 2),
            "slat_contrast_dn": round(slat_c, 2),
            "mesh_contrast_dn": round(mesh_c, 2),
        }
        s = summary[name]
        print(
            f"  {name:18s} | PSNR={s['psnr']:.2f} SSIM={s['ssim']:.4f} | hpNCC={s['hp_ncc']:.4f} "
            f"flat_std={s['flat_hp_std']:.3f} | slats={s['slat_contrast_dn']:5.2f}DN mesh={s['mesh_contrast_dn']:4.2f}DN | "
            f"mudY={s['mud_y']:.2f} mudCh={s['mud_ch']:.2f}"
        )

    # Save CSV
    with open(os.path.join(OUT_DIR, "stage1_8f_ablation_per_cam.csv"), "w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(csv_rows)

    # Build Stage 1 Visual Comparison Sheet across the 5 focus ROIs!
    # ROIs in 960x540 coordinates: (name, pid, x0, y0, rw, rh, stretch_k)
    focus_rois = [
        ("1_blinds_mesh",  "office_02__pos01_20261212_194653_v0", 55, 220, 175, 130, 7.2),
        ("2_chair_wheels", "pos04_20261212_190612_v0",           240, 140, 185, 135, 4.5),
        ("3_signage_text", "office_02__pos01_20261212_194653_v2", 12, 135, 145, 135, 5.5),
        ("4_marble_floor", "pos04_20261212_190612_v0",           230, 340, 210, 145, 4.5),
        ("5_tape_floor",   "office_02__pos01_20261212_194653_v0", 420, 350, 210, 145, 5.5),
    ]
    col_names = ["A_V24_hf100", "B_V24_hf075", "C_V24_hf050", "D_V24_hf025", "E_V24_hf000", "G_V24_GainUp_hf50", "F_V23_c48"]
    rows_img = []
    for rname, pid, x0, y0, rw, rh, k_st in focus_rois:
        d = data[pid]
        cells = [label_tile(np.clip(d["lq_8f"][y0:y0+rh, x0:x0+rw] * k_st, 0, 255), f"{rname} 8f*{k_st:.1f}", (0, 255, 255))]
        for cn in col_names:
            crop = preds[cn][pid][y0:y0+rh, x0:x0+rw]
            short = cn.replace("_V24_", " ").replace("_V23_", " V23 ").replace("GainUp_hf50", "GainUp+hf50")
            cells.append(label_tile(crop, short))
        cells.append(label_tile(d["gt"][y0:y0+rh, x0:x0+rw], "Bright GT 64f", (120, 255, 120)))
        row = Image.new("RGB", (sum(c.width for c in cells), rh))
        xx = 0
        for c in cells:
            row.paste(c, (xx, 0))
            xx += c.width
        rows_img.append(row.resize((row.width * 2, row.height * 2), Image.Resampling.NEAREST))

    sheet = Image.new("RGB", (max(r.width for r in rows_img), sum(r.height for r in rows_img)))
    yy = 0
    for r in rows_img:
        sheet.paste(r, (0, yy))
        yy += r.height
    sheet.save(os.path.join(OUT_DIR, "stage1_8f_hf_ablation_5rois_2x.png"))
    print(f"[Saved] {os.path.join(OUT_DIR, 'stage1_8f_hf_ablation_5rois_2x.png')}")
    return summary, preds, data


def run_stage2(preds_s1, data_540):
    print("\n================ STAGE 2: Native 1080P vs 540P Detail Ceiling ================")
    # Scenes needed at native 1920x1080:
    raw_sources = {
        "office_02__pos01_20261212_194653_v0": (
            os.path.join(RAW_NIGHT_PAIRS, "office_02/pos01_20261212_194653_off/video0.yuyv"),
            os.path.join(RAW_NIGHT_PAIRS, "office_02/pos01_20261212_194653_on/video0.yuyv"),
        ),
        "pos04_20261212_190612_v0": (
            os.path.join(RAW_NIGHT_PAIRS, "pos04_20261212_190612_off/video0.yuyv"),
            os.path.join(RAW_NIGHT_PAIRS, "pos04_20261212_190612_on/video0.yuyv"),
        ),
        "office_02__pos01_20261212_194653_v2": (
            os.path.join(RAW_NIGHT_PAIRS, "office_02/pos01_20261212_194653_off/video2.yuyv"),
            os.path.join(RAW_NIGHT_PAIRS, "office_02/pos01_20261212_194653_on/video2.yuyv"),
        ),
    }

    w, h = 1920, 1080
    fsz = w * h * 2
    native = {}
    for pid, (p_off, p_on) in raw_sources.items():
        raw_off = np.fromfile(p_off, dtype=np.uint8, count=fsz * 8).reshape(8, h * w * 2)
        raw_on = np.fromfile(p_on, dtype=np.uint8, count=fsz * 8).reshape(8, h * w * 2)
        f1_1080 = yuyv_to_rgb_full(raw_off[0], w, h)
        f8_1080 = np.mean([yuyv_to_rgb_full(raw_off[k], w, h) for k in range(8)], axis=0)
        gt_1080 = np.mean([yuyv_to_rgb_full(raw_on[k], w, h) for k in range(8)], axis=0)
        f8_540 = cv2.resize(f8_1080, (960, 540), interpolation=cv2.INTER_AREA)
        f1_540 = cv2.resize(f1_1080, (960, 540), interpolation=cv2.INTER_AREA)
        native[pid] = dict(f1_1080=f1_1080, f8_1080=f8_1080, gt_1080=gt_1080, f1_540=f1_540, f8_540=f8_540)

    # Quantitative 1080P vs 540P contrast on blinds (1080P coords = 2x 540P coords) and chair mesh
    pid_b = "office_02__pos01_20261212_194653_v0"
    b540 = (70, 267, 104, 332)
    b1080 = (140, 534, 208, 664)
    m540 = (170, 268, 215, 305)
    m1080 = (340, 536, 430, 610)

    # For 1080P, compute high-pass at equivalent physical scale (Gaussian sigma=2.4 on 1080P vs 1.2 on 540P)
    def contrast_scale(img, gt, roi, sigma):
        x0, y0, x1, y1 = roi
        yg = to_y(gt[y0:y1, x0:x1])
        yp = to_y(img[y0:y1, x0:x1])
        k = int(round(sigma * 4)) * 2 + 1
        hpg = yg - cv2.GaussianBlur(yg, (k, k), sigma)
        hpp = yp - cv2.GaussianBlur(yp, (k, k), sigma)
        hi = hpg >= np.percentile(hpg, 75)
        lo = hpg <= np.percentile(hpg, 25)
        # Also compute normalized SNR = contrast / noise_std_within_stripe
        return float(hpp[hi].mean() - hpp[lo].mean()), float(hpp.std())

    s2_stats = {}
    for label, img, gt, roi, sig in [
        ("blinds_1080p_1f",  native[pid_b]["f1_1080"], native[pid_b]["gt_1080"], b1080, 2.4),
        ("blinds_1080p_8f",  native[pid_b]["f8_1080"], native[pid_b]["gt_1080"], b1080, 2.4),
        ("blinds_540p_1f",   native[pid_b]["f1_540"],  data_540[pid_b]["gt"],    b540,  1.2),
        ("blinds_540p_8f",   native[pid_b]["f8_540"],  data_540[pid_b]["gt"],    b540,  1.2),
        ("blinds_540p_V24_hf100", preds_s1["A_V24_hf100"][pid_b], data_540[pid_b]["gt"], b540, 1.2),
        ("blinds_540p_V24_hf050", preds_s1["C_V24_hf050"][pid_b], data_540[pid_b]["gt"], b540, 1.2),
        ("blinds_540p_V24_hf000", preds_s1["E_V24_hf000"][pid_b], data_540[pid_b]["gt"], b540, 1.2),
        ("blinds_540p_V24_GainUp", preds_s1["G_V24_GainUp_hf50"][pid_b], data_540[pid_b]["gt"], b540, 1.2),
        ("blinds_540p_V23_c48",   preds_s1["F_V23_c48"][pid_b], data_540[pid_b]["gt"], b540, 1.2),
        ("mesh_1080p_8f",    native[pid_b]["f8_1080"], native[pid_b]["gt_1080"], m1080, 2.4),
        ("mesh_540p_8f",     native[pid_b]["f8_540"],  data_540[pid_b]["gt"],    m540,  1.2),
        ("mesh_1080p_GT",    native[pid_b]["gt_1080"], native[pid_b]["gt_1080"], m1080, 2.4),
    ]:
        c_dn, hp_std = contrast_scale(img, gt, roi, sig)
        s2_stats[label] = {"contrast_dn": round(c_dn, 3), "hp_std": round(hp_std, 3)}
        print(f"  {label:24s} | aligned_contrast={c_dn:6.3f} DN | local_hp_std={hp_std:6.3f}")

    # Build Stage 2 Side-by-Side 1080P Native (1:1 pixels!) vs 540P (2x upscaled to exact same physical size)
    # Columns: [1080P 1f*k | 1080P 8f*k | 540P 8f*k | V24 hf100 (8f) | V24 hf50 (8f) | V24 GainUp (8f) | V23-c48 (8f) | 1080P GT]
    rois_s2 = [
        ("1_blinds_mesh",  "office_02__pos01_20261212_194653_v0", 60, 225, 165, 125, 7.5),
        ("2_chair_wheels", "pos04_20261212_190612_v0",           240, 145, 180, 130, 4.8),
        ("3_signage_text", "office_02__pos01_20261212_194653_v2", 14, 135, 140, 130, 5.8),
        ("4_marble_floor", "pos04_20261212_190612_v0",           230, 340, 190, 130, 4.8),
    ]
    rows = []
    for rname, pid, x0, y0, rw, rh, k_st in rois_s2:
        # Target display tile size = (rw*2, rh*2) = native 1080P 1:1 crop!
        tw, th = rw * 2, rh * 2
        nat = native[pid]
        c_1080_1f = np.clip(nat["f1_1080"][y0*2:(y0+rh)*2, x0*2:(x0+rw)*2] * k_st, 0, 255)
        c_1080_8f = np.clip(nat["f8_1080"][y0*2:(y0+rh)*2, x0*2:(x0+rw)*2] * k_st, 0, 255)
        c_540_8f = cv2.resize(np.clip(nat["f8_540"][y0:y0+rh, x0:x0+rw] * k_st, 0, 255), (tw, th), interpolation=cv2.INTER_NEAREST)
        c_v24_100 = cv2.resize(preds_s1["A_V24_hf100"][pid][y0:y0+rh, x0:x0+rw], (tw, th), interpolation=cv2.INTER_NEAREST)
        c_v24_50 = cv2.resize(preds_s1["C_V24_hf050"][pid][y0:y0+rh, x0:x0+rw], (tw, th), interpolation=cv2.INTER_NEAREST)
        c_v24_gu = cv2.resize(preds_s1["G_V24_GainUp_hf50"][pid][y0:y0+rh, x0:x0+rw], (tw, th), interpolation=cv2.INTER_NEAREST)
        c_v23 = cv2.resize(preds_s1["F_V23_c48"][pid][y0:y0+rh, x0:x0+rw], (tw, th), interpolation=cv2.INTER_NEAREST)
        c_gt_1080 = nat["gt_1080"][y0*2:(y0+rh)*2, x0*2:(x0+rw)*2]

        cells = [
            label_tile(c_1080_1f, f"{rname} 1080P 1f*{k_st:.1f}", (0, 255, 255)),
            label_tile(c_1080_8f, "1080P 8f (Native 1:1)", (0, 255, 255)),
            label_tile(c_540_8f,  "540P 8f (INTER_AREA)", (255, 200, 100)),
            label_tile(c_v24_100, "V24 hf100 (8f)"),
            label_tile(c_v24_50,  "V24 hf50 (8f)"),
            label_tile(c_v24_gu,  "V24 GainUp+hf50"),
            label_tile(c_v23,     "V23-c48 (8f)"),
            label_tile(c_gt_1080, "1080P Bright GT", (120, 255, 120)),
        ]
        row = Image.new("RGB", (sum(c.width for c in cells), th))
        xx = 0
        for c in cells:
            row.paste(c, (xx, 0))
            xx += c.width
        rows.append(row)

    sheet2 = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)))
    yy = 0
    for r in rows:
        sheet2.paste(r, (0, yy))
        yy += r.height
    sheet2.save(os.path.join(OUT_DIR, "stage2_1080p_vs_540p_vs_models.png"))
    print(f"[Saved] {os.path.join(OUT_DIR, 'stage2_1080p_vs_540p_vs_models.png')}")
    return s2_stats


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    v24 = load_model(os.path.join(ROOT, "experiments/lijing_0lc009b2_v24_c24/best.pth"), "v24", 24, device)
    v23 = load_model(os.path.join(ROOT, "experiments/lijing_0lc009b2_v23_c48/best.pth"), "v23", 48, device)

    s1_summary, preds_s1, data_540 = run_stage1(v24, v23, device)
    s2_stats = run_stage2(preds_s1, data_540)

    out_json = os.path.join(OUT_DIR, "stage1_stage2_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"stage1_8f_ablation": s1_summary, "stage2_1080p_vs_540p": s2_stats}, f, indent=2, ensure_ascii=False)
    print(f"\n[Done] Full JSON saved to {out_json}")


if __name__ == "__main__":
    main()
