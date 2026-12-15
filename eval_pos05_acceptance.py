#!/usr/bin/env python3
"""Self-contained pos05 dev-val acceptance evaluation script (6 criteria + 3x edge/floor visual sheets).

Usage:
  python3 eval_pos05_acceptance.py
  python3 eval_pos05_acceptance.py --ckpt latest.pth --extra 2A_snr=/path/to/latest.pth
"""
import argparse
import importlib.util
import math
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(ROOT, "datasets/avm_real_nv12_paired_20261203")
DEFAULT_OUT_DIR = os.path.join(ROOT, "video_outputs/sa8255_v2_eval/ablation_r7_g1_noise")

_spec = importlib.util.spec_from_file_location(
    "MultinexV2_arch", os.path.join(ROOT, "basicsr/models/archs/MultinexV2_arch.py")
)
_v2_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v2_mod)
MultinexV2 = _v2_mod.MultinexV2

_kd_spec = importlib.util.spec_from_file_location(
    "train_multinex_v22_kd_qat", os.path.join(ROOT, "train_multinex_v22_kd_qat.py")
)
try:
    _kd_mod = importlib.util.module_from_spec(_kd_spec)
    _kd_spec.loader.exec_module(_kd_mod)
    MultinexV2Teacher = _kd_mod.MultinexV2Teacher
except Exception:
    MultinexV2Teacher = None

DEFAULT_EXPS = [
    ("F1_realcurve", "experiments/ablation_r6_F1_realcurve"),
    ("F_realbank",   "experiments/ablation_r5_F_real_noise_bank"),
    ("G1_flat",      "experiments/ablation_r7_G1_flat"),
    ("G1_all",       "experiments/ablation_r7_G1_all"),
]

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


def read_nv12_frames(path, w=1920, h=1536):
    raw = np.fromfile(path, dtype=np.uint8)
    frame_sz = w * h * 3 // 2
    n = len(raw) // frame_sz
    return raw[: n * frame_sz].reshape(n, h * 3 // 2, w)


def nv12_to_rgb_bt601_full(nv12, w=1920, h=1536):
    Y = nv12[:h, :].astype(np.float32)
    uv = nv12[h:, :].reshape(h // 2, w // 2, 2).astype(np.float32)
    U = np.repeat(np.repeat(uv[..., 0], 2, axis=0), 2, axis=1) - 128.0
    V = np.repeat(np.repeat(uv[..., 1], 2, axis=0), 2, axis=1) - 128.0
    R = Y + 1.402 * V
    G = Y - 0.344136 * U - 0.714136 * V
    B = Y + 1.772 * U
    return np.clip(np.stack([R, G, B], axis=-1), 0.0, 255.0)


def load_pos05_960():
    cams = {}
    for c in range(4):
        low = np.asarray(
            Image.open(os.path.join(DS, f"paired_png/low/pos05_cam{c}.png")).resize((960, 768), Image.Resampling.BILINEAR)
        )
        gt = np.asarray(
            Image.open(os.path.join(DS, f"paired_png/gt/pos05_cam{c}.png")).resize((960, 768), Image.Resampling.BILINEAR)
        )
        fr = read_nv12_frames(os.path.join(DS, f"pos05/dark/cam{c}_1920x1536_8f.nv12"))
        d_8f_full = np.mean([nv12_to_rgb_bt601_full(f) for f in fr], axis=0)
        d_8f_960 = cv2.resize(d_8f_full, (960, 768), interpolation=cv2.INTER_AREA).astype(np.float32)
        cams[c] = {"d_f0": low, "d_8f": d_8f_960, "b_15f": gt}
    return cams


def to_y(rgb):
    rgb = rgb.astype(np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def sobel_mag(y):
    gx = cv2.Sobel(y.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def highpass_y(rgb):
    y = to_y(rgb)
    return y - cv2.GaussianBlur(y, (5, 5), 1.2)


def edge_ncc_hp(pred_rgb, ref8f_rgb):
    a = highpass_y(pred_rgb).astype(np.float64).ravel()
    b = highpass_y(ref8f_rgb).astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / den) if den > 1e-12 else 0.0


def chroma_hf(rgb, mask=None):
    r, g, b = rgb[..., 0].astype(np.float32), rgb[..., 1].astype(np.float32), rgb[..., 2].astype(np.float32)
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    cb_hf = cb - cv2.GaussianBlur(cb, (5, 5), 1.2)
    cr_hf = cr - cv2.GaussianBlur(cr, (5, 5), 1.2)
    if mask is not None:
        return float(0.5 * (cb_hf[mask].std() + cr_hf[mask].std()))
    return float(0.5 * (cb_hf.std() + cr_hf.std()))


def green_exc(rgb):
    r, g, b = float(rgb[..., 0].mean()), float(rgb[..., 1].mean()), float(rgb[..., 2].mean())
    return g - 0.5 * (r + b)


def psnr_u8(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-12))


def ssim_gray(a, b):
    a = to_y(a).astype(np.float64)
    b = to_y(b).astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    sig1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1 * mu1
    sig2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2 * mu2
    sig12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1 * mu2
    return float((((2 * mu1 * mu2 + C1) * (2 * sig12 + C2)) / ((mu1 * mu1 + mu2 * mu2 + C1) * (sig1 + sig2 + C2))).mean())


@torch.no_grad()
def run_model(model, img_u8, device):
    t = torch.from_numpy(img_u8.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(device)
    out = model(t)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return (out * 255.0 + 0.5).astype(np.uint8)


def evaluate_model(preds_m, cams, ref_preds):
    """Compute all acceptance metrics for one model. Masks align to the F_realbank reference."""
    psnrs = [psnr_u8(preds_m[c], cams[c]["b_15f"]) for c in range(4)]
    ssims = [ssim_gray(preds_m[c], cams[c]["b_15f"]) for c in range(4)]
    full_chs = [chroma_hf(preds_m[c]) for c in range(4)]
    dark30_chs = [
        chroma_hf(preds_m[c], mask=(to_y(cams[c]["d_f0"]) < 30.0))
        for c in range(4)
        if (to_y(cams[c]["d_f0"]) < 30.0).sum() > 1000
    ]
    fl_chs = [chroma_hf(preds_m[cid][y0:y0 + h, x0:x0 + w]) for _, cid, (x0, y0, w, h) in FLAT_FLOORS]
    fl_gex = [green_exc(preds_m[cid][y0:y0 + h, x0:x0 + w]) for _, cid, (x0, y0, w, h) in FLAT_FLOORS]

    edges = {}
    for ename, cid, (x0, y0, w, h) in EDGE_ROIS:
        c_f0 = cams[cid]["d_f0"][y0:y0 + h, x0:x0 + w].astype(np.float32)
        c_8f = cams[cid]["d_8f"][y0:y0 + h, x0:x0 + w].astype(np.float32)
        c_ref = ref_preds[cid][y0:y0 + h, x0:x0 + w].astype(np.float32)
        gain = float(to_y(c_ref).mean()) / max(float(to_y(c_f0).mean()), 1.0)
        c_8f_g = np.clip(c_8f * gain, 0, 255)
        s8 = float(np.percentile(sobel_mag(to_y(c_8f_g)), 95))
        cm = preds_m[cid][y0:y0 + h, x0:x0 + w].astype(np.float32)
        sm = float(np.percentile(sobel_mag(to_y(cm)), 95))
        edges[ename] = {
            "sobel_p95": sm,
            "sobel_pct": sm / max(s8, 1e-6) * 100.0,
            "edge_ncc": edge_ncc_hp(cm, c_8f_g),
        }

    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "full_chroma_hf": float(np.mean(full_chs)),
        "flat_chroma_hf": float(np.mean(fl_chs)),
        "dark30_chroma_hf": float(np.mean(dark30_chs)) if dark30_chs else float("nan"),
        "flat_green_exc": float(np.mean(fl_gex)),
        "edges": edges,
    }


def tier_2a(metric, ref_metric):
    """Approved 2A gates: all 4 edges above F_realbank on both Sobel% and Edge NCC;
    full chroma_hf <= 0.56; dark(Y<30) chroma_hf <= 0.80."""
    edges_pass = all(
        metric["edges"][k]["sobel_pct"] > ref_metric["edges"][k]["sobel_pct"]
        and metric["edges"][k]["edge_ncc"] > ref_metric["edges"][k]["edge_ncc"]
        for k in metric["edges"]
    )
    return {
        "edges_beat_F_realbank_both": bool(edges_pass),
        "full_chroma_le_0.56": bool(metric["full_chroma_hf"] <= 0.56),
        "dark30_chroma_le_0.80": bool(metric["dark30_chroma_hf"] <= 0.80),
    }


def save_sheets(model_list, preds, cams, metrics, out_dir, scale=3):
    """Write the two report sheets: 4 fine edges and 4 flat floors / dark region."""
    from PIL import ImageDraw

    def label(img, text, color=(255, 255, 0)):
        im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, min(im.width, 9 * len(text) + 6), 13], fill=(0, 0, 0))
        d.text((3, 1), text, fill=color)
        return im

    ref_preds = preds["F_realbank"]

    # --- Sheet 1: fine edges, columns = [8f avg, models...] at `scale` x
    rows = []
    for ename, cid, (x0, y0, w, h) in EDGE_ROIS:
        c_f0 = cams[cid]["d_f0"][y0:y0 + h, x0:x0 + w].astype(np.float32)
        c_8f = cams[cid]["d_8f"][y0:y0 + h, x0:x0 + w].astype(np.float32)
        c_ref = ref_preds[cid][y0:y0 + h, x0:x0 + w].astype(np.float32)
        gain = float(to_y(c_ref).mean()) / max(float(to_y(c_f0).mean()), 1.0)
        c_8f_g = np.clip(c_8f * gain, 0, 255)
        cells = [label(c_8f_g, "8f avg", (0, 255, 255))]
        for mname, _ in model_list:
            cm = preds[mname][cid][y0:y0 + h, x0:x0 + w].astype(np.float32)
            e = metrics[mname]["edges"][ename]
            cells.append(label(cm, f"{mname} {e['sobel_pct']:.0f}% NCC={e['edge_ncc']:.3f}"))
        row = Image.new("RGB", (sum(c.width for c in cells), max(c.height for c in cells)))
        x = 0
        for c in cells:
            row.paste(c, (x, 0))
            x += c.width
        rows.append(row.resize((row.width * scale, row.height * scale), Image.Resampling.LANCZOS))
    W = max(r.width for r in rows)
    sheet = Image.new("RGB", (W, sum(r.height for r in rows)), (0, 0, 0))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    p1 = os.path.join(out_dir, "r8_edges_3x.png")
    sheet.save(p1)
    print(f"[Saved] {p1}")

    # --- Sheet 2: flat floors + dark(Y<30) region
    rows = []
    for fname, cid, (x0, y0, w, h) in FLAT_FLOORS:
        cells = []
        src = cams[cid]
        c_f0 = src["d_f0"][y0:y0 + h, x0:x0 + w].astype(np.float32)
        c_ref = ref_preds[cid][y0:y0 + h, x0:x0 + w].astype(np.float32)
        gain = float(to_y(c_ref).mean()) / max(float(to_y(c_f0).mean()), 1.0)
        cells.append(label(np.clip(c_f0 * gain, 0, 255), f"{fname} 1f", (0, 255, 255)))
        cells.append(label(src["b_15f"][y0:y0 + h, x0:x0 + w], f"{fname} 15f ref", (0, 255, 0)))
        for mname, _ in model_list:
            cm = preds[mname][cid][y0:y0 + h, x0:x0 + w].astype(np.float32)
            cells.append(label(cm, f"{mname} ch={chroma_hf(cm):.3f}"))
        row = Image.new("RGB", (sum(c.width for c in cells), max(c.height for c in cells)))
        x = 0
        for c in cells:
            row.paste(c, (x, 0))
            x += c.width
        rows.append(row.resize((row.width * 2, row.height * 2), Image.Resampling.LANCZOS))
    W = max(r.width for r in rows)
    sheet = Image.new("RGB", (W, sum(r.height for r in rows)), (0, 0, 0))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    p2 = os.path.join(out_dir, "r8_floors_dark.png")
    sheet.save(p2)
    print(f"[Saved] {p2}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="latest.pth", help="Checkpoint filename inside default experiment dirs")
    ap.add_argument("--extra", action="append", default=[], help="Extra models as name=/abs/path/to/ckpt.pth")
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", default="", help="Optional path to dump all metrics as JSON")
    ap.add_argument("--save_vis", action="store_true", help="Write the edge 3x and floor/dark comparison sheets")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    cams = load_pos05_960()

    model_list = []
    for name, exp in DEFAULT_EXPS:
        path = os.path.join(ROOT, exp, args.ckpt)
        if args.ckpt == "latest.pth" and not os.path.isfile(path):
            stem = "F_realbank_latest" if name == "F_realbank" else name
            path = os.path.join(ROOT, "pretrained_weights", "avm", stem + ".pth")
        model_list.append((name, path))
    for item in args.extra:
        name, path = item.split("=", 1)
        model_list.append((name, path))

    preds = {}
    for mname, ckpt_path in model_list:
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        state = ck["params"] if "params" in ck else ck
        base_ch = ck.get("base_ch", 16) if isinstance(ck, dict) else 16
        # The c48 teacher has a different module tree (enc1.0.*, 4 levels); build it accordingly.
        is_teacher = any(k.startswith("enc1.0.") for k in state)
        bn_folded = bool(ck.get("bn_folded", False)) if isinstance(ck, dict) else False
        if is_teacher:
            if MultinexV2Teacher is None:
                raise SystemExit(f"{mname}: teacher checkpoint given but MultinexV2Teacher is unavailable")
            m = MultinexV2Teacher(in_ch=3, out_ch=3, base_ch=base_ch).to(device).eval()
        else:
            m = MultinexV2(in_ch=3, out_ch=3, base_ch=base_ch).to(device).eval()
        # QAT checkpoints are saved with BN already folded into conv, so the plain module
        # tree (which still has bn.*) must be folded too before loading.
        if bn_folded:
            _v2_mod.fold_bn_into_conv(m)
        m.load_state_dict(state)
        preds[mname] = {c: run_model(m, cams[c]["d_f0"], device) for c in range(4)}
        print(f"[Load] {mname}: {'teacher' if is_teacher else 'student'} base_ch={base_ch}")

    if "F_realbank" not in preds:
        raise SystemExit("F_realbank baseline checkpoint missing; edge gating needs it.")
    ref_preds = preds["F_realbank"]

    metrics = {mname: evaluate_model(preds[mname], cams, ref_preds) for mname, _ in model_list}
    ref_metric = metrics["F_realbank"]

    print(f"\n=== pos05 Dev-Val Acceptance ({args.ckpt}) ===")
    print(f"{'Model':15s} | {'PSNR':7s} | {'SSIM':6s} | {'full_ch':7s} | {'flat_ch':7s} | {'dark30_ch':9s} | {'flat_Gexc':9s}")
    print("-" * 78)
    for mname, _ in model_list:
        d = metrics[mname]
        print(
            f"{mname:15s} | {d['psnr']:6.2f}d | {d['ssim']:.4f} | {d['full_chroma_hf']:7.3f} | "
            f"{d['flat_chroma_hf']:7.3f} | {d['dark30_chroma_hf']:9.3f} | {d['flat_green_exc']:+8.2f} DN"
        )

    print("\n--- 4 Confirmed Single-Frame Fine Edges: Sobel p95 (% of 8f) / High-Pass Edge NCC vs 8f ---")
    hdr = f"{'Edge ROI':19s} | " + " | ".join(f"{m:21s}" for m, _ in model_list)
    print(hdr)
    print("-" * len(hdr))
    for ename, _, _ in EDGE_ROIS:
        cols = [f"{ename:19s}"]
        for mname, _ in model_list:
            e = metrics[mname]["edges"][ename]
            cols.append(f"{e['sobel_p95']:5.1f}({e['sobel_pct']:3.0f}%) / {e['edge_ncc']:.3f}")
        print(" | ".join(cols))

    print("\n--- Tier 2A verdict (edges: both Sobel% and Edge NCC > F_realbank on all 4) ---")
    out = {"checkpoint": args.ckpt, "metrics": metrics, "verdicts": {}}
    for mname, _ in model_list:
        if mname == "F_realbank":
            continue
        v = tier_2a(metrics[mname], ref_metric)
        out["verdicts"][mname] = v
        ok = all(v.values())
        print(f"{mname:15s} | edges={v['edges_beat_F_realbank_both']!s:5s} "
              f"| full<=0.56={v['full_chroma_le_0.56']!s:5s} "
              f"| dark30<=0.80={v['dark30_chroma_le_0.80']!s:5s} | {'PASS' if ok else 'FAIL'}")

    if args.save_vis:
        save_sheets(model_list, preds, cams, metrics, args.out_dir)

    if args.json:
        import json
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n[Saved] {args.json}")


if __name__ == "__main__":
    main()
