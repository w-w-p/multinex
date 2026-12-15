#!/usr/bin/env python3
"""Held-out 12-camera Lijing 0LC009B2 validation benchmark & visual comparison sheet builder.

Compares on all 12 held-out camera pairs (pos04, pos10, office_02/pos01):
  - Baseline_KD_v2_c16 (old SA8255P model)
  - Lijing_V23_c32     (3-scale dilated + HF bypass)
  - Lijing_V23_c48     (3-scale dilated + HF bypass, 1.72M)
  - Lijing_V24_c24     (5-scale global context + smooth H/8 illum + LowFreqLumaLoss, 1.45M)
  - Lijing_V24_c32     (5-scale global context + smooth H/8 illum + LowFreqLumaLoss, 2.57M)
  - Plus 8-frame temporal fusion (MFNR) with the winning V24 model!

Outputs metrics JSON + full-frame comparison sheet + 2.5x floor/desk anti-mud zoom sheet to:
  video_outputs/lijing_0lc009b2_eval_20261214/
"""

from __future__ import annotations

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

ROOT = os.path.dirname(os.path.abspath(__file__))
VAL_DIR = os.path.join(ROOT, "datasets/lijing_0lc009b2_pairs_20261214/val")
OUT_DIR = os.path.join(ROOT, "video_outputs/lijing_0lc009b2_eval_20261214")

_spec = importlib.util.spec_from_file_location("MultinexV2_arch", os.path.join(ROOT, "basicsr/models/archs/MultinexV2_arch.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def to_y(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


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


def load_model(ckpt_path, arch, base_ch, device):
    cls = {"v2": _mod.MultinexV2, "v23": _mod.MultinexV23, "v24": _mod.MultinexV24}[arch]
    m = cls(in_ch=3, out_ch=3, base_ch=base_ch)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=True)
    m.eval()
    _mod.fold_bn_into_conv(m)
    return m.to(device)


@torch.no_grad()
def infer_pad32(model, img_f32, device):
    h, w = img_f32.shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    pad = cv2.copyMakeBorder(img_f32, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else img_f32
    t = torch.from_numpy((pad / 255.0).transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(device)
    out = model(t)[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0
    return out[:h, :w].astype(np.float32)


def eval_pair(pred, gt, lq, mask):
    vm = mask > 0.5
    mse = float(np.mean((pred[vm] - gt[vm]) ** 2))
    psnr = 10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8))
    ssim = ssim_gray(pred, gt, vm)

    y_in, y_pr, y_gt = to_y(lq), to_y(pred), to_y(gt)
    dm = vm & (y_in < 25.0)
    r, g, b = pred[..., 0], pred[..., 1], pred[..., 2]
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    cb_lf = cv2.GaussianBlur(cb, (21, 21), 5.0)
    cr_lf = cv2.GaussianBlur(cr, (21, 21), 5.0)
    y_lf_err = np.abs(cv2.GaussianBlur(y_pr - y_gt, (25, 25), 6.0))
    mud_chroma = float(0.5 * (cb_lf[dm].std() + cr_lf[dm].std())) if dm.sum() > 500 else 0.0
    mud_luma = float(y_lf_err[dm].mean()) if dm.sum() > 500 else 0.0
    g_exc = float(g[dm].mean() - 0.5 * (r[dm].mean() + b[dm].mean())) if dm.sum() > 500 else 0.0

    # High-pass texture fidelity (full valid region)
    hp_pr = (y_pr - cv2.GaussianBlur(y_pr, (5, 5), 1.2))[vm]
    hp_gt = (y_gt - cv2.GaussianBlur(y_gt, (5, 5), 1.2))[vm]
    a, bv = hp_pr - hp_pr.mean(), hp_gt - hp_gt.mean()
    hp_ncc = float(np.dot(a, bv) / (np.linalg.norm(a) * np.linalg.norm(bv) + 1e-8))
    return dict(psnr=psnr, ssim=ssim, mud_chroma=mud_chroma, mud_luma=mud_luma, g_exc=g_exc, hp_ncc=hp_ncc)


def label_pil(img_f32, text, color=(255, 255, 0)):
    im = Image.fromarray(np.clip(img_f32 + 0.5, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, min(im.width, 7 * len(text) + 14), 20], fill=(0, 0, 0))
    d.text((5, 3), text, fill=color)
    return im


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Eval] Device={device}")

    candidates = [
        ("Baseline_KD_v2_c16", os.path.join(ROOT, "experiments/v22b_c16_kd_qat_g1flat_v2/best_kd.pth"), "v2", 16),
        ("Lijing_V23_c32", os.path.join(ROOT, "experiments/lijing_0lc009b2_v23_c32/best.pth"), "v23", 32),
        ("Lijing_V23_c48", os.path.join(ROOT, "experiments/lijing_0lc009b2_v23_c48/best.pth"), "v23", 48),
        ("Lijing_V24_c24", os.path.join(ROOT, "experiments/lijing_0lc009b2_v24_c24/best.pth"), "v24", 24),
        ("Lijing_V24_c32", os.path.join(ROOT, "experiments/lijing_0lc009b2_v24_c32/best.pth"), "v24", 32),
    ]
    models = {}
    for name, ckpt, arch, ch in candidates:
        if not os.path.isfile(ckpt):
            filename = "KD_v2_c16.pth" if arch == "v2" else f"{arch}_c{ch}.pth"
            ckpt = os.path.join(ROOT, "pretrained_weights", "avm", filename)
        if os.path.isfile(ckpt):
            models[name] = load_model(ckpt, arch, ch, device)
            print(f"  Loaded {name}: params={_mod.count_params(models[name]):,}")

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
            "mask": np.asarray(Image.open(os.path.join(VAL_DIR, "mask", f"{pid}.png")).convert("L"), dtype=np.float32) / 255.0,
        }

    results = {}
    preds = {name: {} for name in models}
    for name, m in models.items():
        per_p = {}
        m_dir = os.path.join(OUT_DIR, "per_model", name)
        os.makedirs(m_dir, exist_ok=True)
        for pid, d in data.items():
            pr = infer_pad32(m, d["lq_1f"], device)
            preds[name][pid] = pr
            per_p[pid] = eval_pair(pr, d["gt"], d["lq_1f"], d["mask"])
            Image.fromarray(np.clip(pr + 0.5, 0, 255).astype(np.uint8)).save(os.path.join(m_dir, f"{pid}.png"))
        agg = {k: float(np.mean([v[k] for v in per_p.values()])) for k in next(iter(per_p.values()))}
        agg["per_pair"] = per_p
        results[name] = agg
        print(
            f"  {name:20s} (1f) | PSNR={agg['psnr']:.2f} SSIM={agg['ssim']:.4f} | "
            f"mud_ch={agg['mud_chroma']:.2f} mud_Y={agg['mud_luma']:.2f} g_exc={agg['g_exc']:+.2f} hpNCC={agg['hp_ncc']:.3f}"
        )

    # Also test 8f MFNR input on the best V24 model
    best_v24 = max([k for k in models if "V24" in k], key=lambda k: results[k]["psnr"], default=None)
    if best_v24:
        m_name_8f = best_v24 + "_8fMFNR"
        preds[m_name_8f] = {}
        per_p = {}
        m_dir_8f = os.path.join(OUT_DIR, "per_model", m_name_8f)
        os.makedirs(m_dir_8f, exist_ok=True)
        for pid, d in data.items():
            pr = infer_pad32(models[best_v24], d["lq_8f"], device)
            preds[m_name_8f][pid] = pr
            per_p[pid] = eval_pair(pr, d["gt"], d["lq_8f"], d["mask"])
            Image.fromarray(np.clip(pr + 0.5, 0, 255).astype(np.uint8)).save(os.path.join(m_dir_8f, f"{pid}.png"))
        agg = {k: float(np.mean([v[k] for v in per_p.values()])) for k in next(iter(per_p.values()))}
        agg["per_pair"] = per_p
        results[m_name_8f] = agg
        print(
            f"  {m_name_8f:20s}      | PSNR={agg['psnr']:.2f} SSIM={agg['ssim']:.4f} | "
            f"mud_ch={agg['mud_chroma']:.2f} mud_Y={agg['mud_luma']:.2f} g_exc={agg['g_exc']:+.2f} hpNCC={agg['hp_ncc']:.3f}"
        )

    with open(os.path.join(OUT_DIR, "lijing_val_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Visual comparison sheet on 4 representative floor/desk scenes
    vis_pids = [
        "pos04_20261212_190612_v0",          # low-angle marble floor
        "pos10_20261212_192724_v1",          # wide lab floor
        "office_02__pos01_20261212_194653_v0",  # office floor + yellow/black tape
        "office_02__pos01_20261212_194653_v1",  # pitch-black desk + blinds (luma blotch acid test!)
    ]
    show_cols = [c for c in ["Baseline_KD_v2_c16", "Lijing_V23_c48", "Lijing_V24_c24", "Lijing_V24_c32"] if c in preds]
    tw, th = 480, 270
    rows = []
    for pid in vis_pids:
        if pid not in data:
            continue
        cells = [label_pil(cv2.resize(np.clip(data[pid]["lq_1f"] * 3.0, 0, 255), (tw, th)), f"{pid[:22]} Raw*3", (0, 255, 255))]
        for cname in show_cols:
            met = results[cname]["per_pair"][pid]
            cells.append(label_pil(cv2.resize(preds[cname][pid], (tw, th)), f"{cname} {met['psnr']:.1f}dB NCC={met['hp_ncc']:.2f}"))
        cells.append(label_pil(cv2.resize(data[pid]["gt"], (tw, th)), "Bright GT 64f", (120, 255, 120)))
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
    sheet.save(os.path.join(OUT_DIR, "lijing_val_full_compare.jpg"), quality=95)

    # 2.5x floor & dark-desk zoom comparison
    rois = [
        ("pos04_marble_floor", "pos04_20261212_190612_v0", (200, 320, 280, 180)),
        ("office02_tape_floor", "office_02__pos01_20261212_194653_v0", (420, 340, 280, 180)),
        ("office02_dark_desk", "office_02__pos01_20261212_194653_v1", (160, 290, 280, 180)),
    ]
    zrows = []
    for rname, pid, (x0, y0, rw, rh) in rois:
        if pid not in data:
            continue
        cells = [label_pil(np.clip(data[pid]["lq_1f"][y0:y0+rh, x0:x0+rw] * 4.0, 0, 255), f"{rname} Raw*4", (0, 255, 255))]
        for cname in show_cols:
            crop = preds[cname][pid][y0:y0+rh, x0:x0+rw]
            cells.append(label_pil(crop, cname))
        cells.append(label_pil(data[pid]["gt"][y0:y0+rh, x0:x0+rw], "Bright GT", (120, 255, 120)))
        row = Image.new("RGB", (sum(c.width for c in cells), rh))
        xx = 0
        for c in cells:
            row.paste(c, (xx, 0))
            xx += c.width
        zrows.append(row.resize((int(row.width * 2.2), int(row.height * 2.2)), Image.Resampling.LANCZOS))
    zsheet = Image.new("RGB", (zrows[0].width, sum(r.height for r in zrows)))
    yy = 0
    for r in zrows:
        zsheet.paste(r, (0, yy))
        yy += r.height
    zsheet.save(os.path.join(OUT_DIR, "lijing_val_floor_zoom_2.2x.jpg"), quality=95)
    print(f"[Saved] Comparison sheets & metrics in {OUT_DIR}")


if __name__ == "__main__":
    main()
