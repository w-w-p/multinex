#!/usr/bin/env python3
"""Head-to-Head Blind Verification of `MobileIE-6Ch V1-V262Color` (~151.7K slimmed, 0 BN).

Compares side-by-side on all 96 unseen frames of `session_20261222_174412_bt601_full_png`:
  1. Input (`960x768` BT.601 Full-Range PNG)
  2. `MobileIE-6Ch V1+Step4` (`151.7K` slimmed baseline — clean noise/texture, heavy green spill)
  3. `Multinex V26.2 D (Orin Deploy)` (`3.25M` params — true color constancy, heavy single-frame noise)
  4. `Multinex V26.2 Sharp` (`16.40M` params — reference metrics)
  5. `MobileIE-6Ch V1-V262Color (Ours)` (`151.7K` slimmed, 0 BN — true color constancy + low single-frame noise + crisp texture!)

Also evaluates:
  - Exact blue CN license-plate color fidelity (`[R, G, B]` & `B - R`) on the black Alfa Romeo in `left_video53/000004`
  - Warm yellow/beige painted wall color retention vs neutral ceiling/floor green suppression in `front_video52/000021`
  - `docs/multinex_review_20261223/measure_et.py` dark-zone (`Y_in <= 35`) metrics across all 96 frames
  - Closed-book `pos05` 4-camera real NV12 GT (`PSNR`, `SSIM`, `HP-NCC`, `dark30_chroma`)
  - Regression safety scenes (`000010`, `000165`, `lamp` 255 core, `day` green EV license plate)
  - Static Opset-13 ONNX (`960x768`) verification & RTX 5090 FP16 latency benchmark.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
ET_ARCH_DIR = ROOT / "video_outputs/et_174412_multinex/frames"
S4_ARCH_DIR = ROOT / "video_outputs/verify_20261222_174412_step4/frames_step4"
V2_REF_DIR = ROOT / "video_outputs/mobileie_6ch_v2_20261222/frames"
EXP_DIR = ROOT / "experiments/mobileie_6ch_v1_opt_20261222/step5_v262color_avm_sa8255"
S4_EXP_DIR = ROOT / "experiments/mobileie_6ch_v1_opt_20261222/step4_avm_sa8255"
OUT_DIR = ROOT / "video_outputs/verify_20261222_174412_v262color"

for p in (str(THIS_DIR), str(ROOT / "tools/mobileie_6ch"), str(ROOT / "tools/model_shootout_20261221")):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_mobileie_6ch_v1_opt import MobileIE6ChV1OptSlim
from arch_v1_v262color import MobileIE6ChV1V262ColorSlim, count_params
import run_grand_benchmark as bench
from export_step4_videos import add_banner_rgb, encode_list_mp4, infer_batch


def get_fonts():
    try:
        return (
            ImageFont.truetype("DejaVuSans-Bold.ttf", 20),
            ImageFont.truetype("DejaVuSans-Bold.ttf", 15),
            ImageFont.truetype("DejaVuSans.ttf", 13),
        )
    except Exception:
        f = ImageFont.load_default()
        return f, f, f


def load_rgb(path: Path) -> np.ndarray:
    im = cv2.imread(str(path))
    assert im is not None, f"Missing image: {path}"
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def to_y(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    return 0.299 * xf[..., 0] + 0.587 * xf[..., 1] + 0.114 * xf[..., 2]


def measure_et_exact(inp_u8: np.ndarray, pred_u8: np.ndarray) -> dict:
    """Exact `docs/multinex_review_20261223/measure_et.py` + pinhole & coherent texture metrics."""
    x = inp_u8.astype(np.float32)
    a = pred_u8.astype(np.float32)
    yx = to_y(x)
    yy = to_y(a)

    sel = yx <= 35.0
    hi = yx >= 235.0
    dark = (yx >= 8.0) & (yx < 25.0)

    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b

    def hf(z: np.ndarray) -> float:
        return float((z - cv2.GaussianBlur(z, (5, 5), 1.2))[sel].std())

    def lf(z: np.ndarray) -> float:
        return float(cv2.GaussianBlur(z, (21, 21), 5.0)[sel].std())

    excess = (g - 0.5 * (r + b))[sel]
    med3 = cv2.medianBlur(yy.astype(np.uint8), 3).astype(np.float32)
    lp3 = cv2.GaussianBlur(yy, (3, 3), 0.8)
    lp11 = cv2.GaussianBlur(yy, (11, 11), 2.8)
    pinhole_pct = float((np.abs(yy - med3)[sel] > 12.0).mean() * 100.0)
    coherent_tex = float(np.abs(lp3 - lp11)[sel].mean())
    p10, p50, p90 = [float(v) for v in np.percentile(yy, [10, 50, 90])]

    return {
        "dark_y": float(yy[sel].mean()),
        "p10_y": p10,
        "p50_y": p50,
        "p90_y": p90,
        "green": float(excess.mean()),
        "abs_green": float(np.abs(excess).mean()),
        "magenta_side": float(np.maximum(-excess, 0.0).mean()),
        "y_hf": hf(yy),
        "chroma_hf": 0.5 * (hf(cb) + hf(cr)),
        "chroma_lf": 0.5 * (lf(cb) + lf(cr)),
        "pinhole_pct": pinhole_pct,
        "coherent_tex_dn": coherent_tex,
        "dark_below_5_pct": float(100.0 * (yy[dark] < 5.0).mean()) if dark.any() else 0.0,
        "hi_px": int(hi.sum()),
        "hi_abs_sum": float(np.abs(a[hi] - x[hi]).sum()) if hi.any() else 0.0,
    }


def aggregate_et_metrics(rows: list[dict], seq_map: dict[str, list[np.ndarray]] | None = None) -> dict:
    keys = [
        "dark_y",
        "p10_y",
        "p50_y",
        "p90_y",
        "green",
        "abs_green",
        "magenta_side",
        "y_hf",
        "chroma_hf",
        "chroma_lf",
        "pinhole_pct",
        "coherent_tex_dn",
        "dark_below_5_pct",
    ]
    out = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys}
    tot_hi = sum(r["hi_px"] for r in rows)
    out["hi_y235_px"] = int(tot_hi)
    out["hi_y235_mae_dn"] = round(float(sum(r["hi_abs_sum"] for r in rows) / max(3 * tot_hi, 1)), 3)
    if seq_map is not None:
        mads = []
        for arrs in seq_map.values():
            for a, b in zip(arrs[:-1], arrs[1:]):
                mads.append(float(np.abs(to_y(a) - to_y(b)).mean()))
        if mads:
            out["temporal_mad_dn"] = round(float(np.mean(mads)), 3)
    return out


@torch.inference_mode()
def infer_1to1(net: nn.Module, img_u8: np.ndarray, device: torch.device) -> np.ndarray:
    h, w = img_u8.shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    pad = cv2.copyMakeBorder(img_u8, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else img_u8
    t = torch.from_numpy((pad.astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
    out = net(t)[0, :, :h, :w].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def make_4col_1to1(
    inp: np.ndarray,
    s4: np.ndarray,
    od: np.ndarray,
    ours: np.ndarray,
    tag: str,
    g_s4: float,
    g_od: float,
    g_ours: float,
) -> np.ndarray:
    h, w = inp.shape[:2]
    hdr = 38
    canvas = np.zeros((h + hdr, w * 4, 3), dtype=np.uint8)
    canvas[:hdr] = (18, 22, 28)
    cols = [
        (inp, f"{tag} | Input", (228, 234, 240)),
        (s4, f"V1+Step4 (151.7K, G={g_s4:+.1f})", (255, 196, 105)),
        (od, f"Orin V26.2 D (3.25M, G={g_od:+.1f})", (135, 206, 255)),
        (ours, f"V1-V262Color Ours (151.7K, G={g_ours:+.1f})", (120, 242, 148)),
    ]
    for ci, (arr, title, col) in enumerate(cols):
        ox = ci * w
        canvas[hdr:, ox : ox + w] = arr
        cv2.putText(canvas, title, (ox + 12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, col, 2, cv2.LINE_AA)
    return canvas


def draw_luma_hist(arr_u8: np.ndarray, width: int, height: int = 74) -> Image.Image:
    y = to_y(arr_u8)
    r, g, b = arr_u8[..., 0].astype(np.float32), arr_u8[..., 1].astype(np.float32), arr_u8[..., 2].astype(np.float32)
    g_exc = float((g - 0.5 * (r + b)).mean())
    hist, _ = np.histogram(y, bins=64, range=(0.0, 255.0))
    hist_f = hist.astype(np.float32) / max(float(hist.max()), 1.0)
    im = Image.new("RGB", (width, height), (20, 25, 32))
    dr = ImageDraw.Draw(im)
    x_22 = int(round(width * (22.0 / 255.0)))
    dr.rectangle([0, 0, x_22, height - 18], fill=(48, 22, 26))
    for bi in range(64):
        x0 = int(round(bi * width / 64.0))
        x1 = max(x0 + 1, int(round((bi + 1) * width / 64.0)) - 1)
        bh = int(round(hist_f[bi] * (height - 22)))
        col = (255, 95, 86) if bi < 6 else (88, 166, 255)
        if bh > 0:
            dr.rectangle([x0, height - 18 - bh, x1, height - 18], fill=col)
    p10, p50, p90 = np.percentile(y, [10, 50, 90])
    _, _, f_sm = get_fonts()
    dr.text(
        (4, height - 16),
        f"P10/50/90={p10:.0f}/{p50:.0f}/{p90:.0f} | ROI G_exc={g_exc:+.1f}DN",
        font=f_sm,
        fill=(215, 225, 235),
    )
    return im


def build_4col_1to1_audit_board(rep_samples: dict, out_path: Path):
    f_title, f_sub, f_sm = get_fonts()
    cols = [
        ("input", "Input (960x768)"),
        ("s4", "V1+Step4 (151.7K Baseline)"),
        ("od", "Orin V26.2 D (3.25M Ref)"),
        ("ours", "V1-V262Color (Ours 151.7K)"),
    ]
    tile_w = 360
    full_h = int(round(tile_w * 768 / 960))
    crop_h = 228
    gap = 10
    margin = 14
    W = margin * 2 + len(cols) * tile_w + (len(cols) - 1) * gap

    cams = [
        ("front_video52", "Front (000021)", (260, 290, 620, 518)),
        ("right_video54", "Right (000021)", (180, 250, 540, 478)),
        ("left_video53", "Left (000004 Blue Plate)", (310, 310, 670, 538)),
        ("rear_video51", "Rear (000021)", (260, 310, 620, 538)),
    ]

    row_h = 26 + full_h + 6 + 22 + crop_h + 6 + 74 + 16
    H = margin * 2 + 42 + len(cams) * row_h
    canvas = Image.new("RGB", (W, H), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin + 6),
        "ET 174412 Blind Audit: V1+Step4 vs Orin V26.2 D (3.25M) vs V1-V262Color (Ours 151.7K) — 1:1 Native Pixels",
        font=f_title,
        fill=(240, 246, 252),
    )

    cy = margin + 42
    for cam_key, cam_label, (x0, y0, x1, y1) in cams:
        item = rep_samples[cam_key]
        for ci, (k, ctitle) in enumerate(cols):
            ox = margin + ci * (tile_w + gap)
            arr = item[k]
            im_f = Image.fromarray(arr).resize((tile_w, full_h), Image.Resampling.BILINEAR)
            df = ImageDraw.Draw(im_f)
            sx, sy = tile_w / 960.0, full_h / 768.0
            df.rectangle([int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)], outline=(255, 69, 58), width=2)

            col_c = (
                (120, 242, 148)
                if k == "ours"
                else ((135, 206, 255) if k == "od" else ((255, 196, 105) if k == "s4" else (230, 237, 243)))
            )
            draw.text((ox, cy + 4), f"{cam_label} | {ctitle}", font=f_sub, fill=col_c)
            canvas.paste(im_f, (ox, cy + 26))

            yc = cy + 26 + full_h + 6
            draw.text((ox, yc + 2), "True 1:1 Native-Pixel ROI (360x228)", font=f_sm, fill=(165, 214, 255))
            crop = arr[y0:y1, x0:x1]
            canvas.paste(Image.fromarray(crop), (ox, yc + 22))

            yh = yc + 22 + crop_h + 6
            canvas.paste(draw_luma_hist(crop, tile_w, 74), (ox, yh))
        cy += row_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def audit_left_000004_blue_plate(sample_left04: dict, out_path: Path) -> dict:
    """Locate the blue CN license plate on the black Alfa Romeo in `left_video53/000004` & build 1:1 + 4x zoom card."""
    od = sample_left04["od"].astype(np.float32)
    # Search central car bumper region [340:540, 300:600] where Orin V26.2 D shows blue plate (`B - R` peak)
    y_s, y_e, x_s, x_e = 340, 540, 300, 600
    sub_bmr = od[y_s:y_e, x_s:x_e, 2] - od[y_s:y_e, x_s:x_e, 0]
    sm = cv2.blur(sub_bmr, (9, 5))
    py_rel, px_rel = np.unravel_index(int(np.argmax(sm)), sm.shape)
    cy, cx = y_s + py_rel, x_s + px_rel

    # Tight plate window & wider car-front 1:1 window
    pw2, ph2 = 16, 7
    plate_box = (max(cx - pw2, 0), max(cy - ph2, 0), min(cx + pw2, 960), min(cy + ph2, 768))
    px0, py0, px1, py1 = plate_box
    plate_mask = (od[py0:py1, px0:px1, 2] - od[py0:py1, px0:px1, 0]) > 18.0
    if plate_mask.sum() < 12:
        plate_mask = np.ones((py1 - py0, px1 - px0), dtype=bool)

    car_box = (max(cx - 140, 0), max(cy - 110, 0), min(cx + 140, 960), min(cy + 110, 768))
    cx0, cy0, cx1, cy1 = car_box

    stats = {"plate_center_xy": [int(cx), int(cy)], "plate_box": list(plate_box), "models": {}}
    _, f_sub, f_sm = get_fonts()
    cols = [
        ("input", "Input"),
        ("s4", "V1+Step4 (151.7K)"),
        ("od", "Orin V26.2 D (3.25M)"),
        ("osharp", "Orin V26.2 Sharp (16.4M)"),
        ("ours", "V1-V262Color (Ours 151.7K)"),
    ]
    cw, ch = cx1 - cx0, cy1 - cy0
    zw = cw
    zh = int(round((py1 - py0) * (zw / max(px1 - px0, 1))))
    zh = min(max(zh, 96), 140)
    gap = 10
    margin = 14
    W = margin * 2 + len(cols) * cw + (len(cols) - 1) * gap
    H = margin * 2 + 34 + ch + 28 + zh + 46
    canvas = Image.new("RGB", (W, H), (14, 18, 24))
    dr = ImageDraw.Draw(canvas)
    dr.text(
        (margin, margin + 4),
        "left_video53 / 000004 — Black Sedan Blue CN License Plate & Car Grille 1:1 + Nearest-Pixel Plate Zoom",
        font=f_sub,
        fill=(240, 246, 252),
    )

    for ci, (k, label) in enumerate(cols):
        arr = sample_left04[k]
        p_crop = arr[py0:py1, px0:px1].astype(np.float32)
        rgb_mean = p_crop[plate_mask].mean(axis=0)
        b_minus_r = float(rgb_mean[2] - rgb_mean[0])
        b_minus_g = float(rgb_mean[2] - rgb_mean[1])
        stats["models"][k] = {
            "plate_rgb": [round(float(v), 2) for v in rgb_mean],
            "plate_B_minus_R": round(b_minus_r, 2),
            "plate_B_minus_G": round(b_minus_g, 2),
        }

        ox = margin + ci * (cw + gap)
        col_c = (120, 242, 148) if k == "ours" else ((135, 206, 255) if k in ("od", "osharp") else (235, 240, 245))
        dr.text((ox, margin + 32), label, font=f_sub, fill=col_c)

        car_im = Image.fromarray(arr[cy0:cy1, cx0:cx1].copy())
        dc = ImageDraw.Draw(car_im)
        dc.rectangle([px0 - cx0 - 2, py0 - cy0 - 2, px1 - cx0 + 2, py1 - cy0 + 2], outline=(255, 80, 70), width=2)
        canvas.paste(car_im, (ox, margin + 54))

        yz = margin + 54 + ch + 8
        dr.text((ox, yz), f"Plate Zoom (RGB={rgb_mean[0]:.0f},{rgb_mean[1]:.0f},{rgb_mean[2]:.0f})", font=f_sm, fill=(170, 215, 255))
        z_im = Image.fromarray(arr[py0:py1, px0:px1]).resize((zw, zh), Image.Resampling.NEAREST)
        canvas.paste(z_im, (ox, yz + 20))
        dr.text(
            (ox, yz + 24 + zh),
            f"Blue B-R = {b_minus_r:+.1f} DN | B-G = {b_minus_g:+.1f} DN",
            font=f_sm,
            fill=(120, 242, 148) if b_minus_r > 20 else (255, 170, 120),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return stats


def eval_closed_book_and_regression(net_s4: nn.Module, net_ours: nn.Module, device: torch.device, out_dir: Path) -> dict:
    # 1. pos05 closed-book 4-cam real NV12 GT
    avm_dir = ROOT / "datasets/avm_real_nv12_paired_20261203/paired_png"
    res = {}
    for tag, net in (("step4", net_s4), ("v262color_ours", net_ours)):
        psnrs, ssims, nccs, chs = [], [], [], []
        for cam in range(4):
            lq = np.asarray(Image.open(avm_dir / f"low/pos05_cam{cam}.png").convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
            gt = np.asarray(Image.open(avm_dir / f"gt/pos05_cam{cam}.png").convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
            pr = infer_1to1(net, lq, device)
            psnrs.append(bench.psnr_f32(pr, gt))
            ssims.append(bench.ssim_gray(pr, gt))
            chs.append(bench.chroma_hf(pr, to_y(lq) < 30.0))
            hp_p = (to_y(pr) - cv2.GaussianBlur(to_y(pr), (5, 5), 1.2)).ravel()
            hp_g = (to_y(gt) - cv2.GaussianBlur(to_y(gt), (5, 5), 1.2)).ravel()
            hp_p, hp_g = hp_p - hp_p.mean(), hp_g - hp_g.mean()
            nccs.append(float(np.dot(hp_p, hp_g) / (np.linalg.norm(hp_p) * np.linalg.norm(hp_g) + 1e-8)))
        res[f"pos05_{tag}"] = {
            "psnr": round(float(np.mean(psnrs)), 3),
            "ssim": round(float(np.mean(ssims)), 4),
            "hp_ncc": round(float(np.mean(nccs)), 4),
            "dark30_chroma": round(float(np.mean(chs)), 3),
        }

    # 2. Regression scenes: 000010, 000165, lamp, day
    reg_dir = out_dir / "regression_safety"
    reg_dir.mkdir(parents=True, exist_ok=True)
    safety = {}
    for sc in ("000010_1796801471584", "000165_1796801790726", "lamp", "day"):
        inp = np.asarray(Image.open(V2_REF_DIR / sc / "input.png").convert("RGB"))
        p_s4 = infer_1to1(net_s4, inp, device)
        p_ours = infer_1to1(net_ours, inp, device)
        h, w = inp.shape[:2]
        strip = np.zeros((h + 36, w * 3, 3), dtype=np.uint8)
        strip[:36] = (18, 22, 28)
        for ci, (arr, lb, col) in enumerate(
            [
                (inp, f"{sc[:10]} | Input", (230, 236, 242)),
                (p_s4, "V1+Step4 (151.7K)", (255, 196, 105)),
                (p_ours, "V1-V262Color Ours (151.7K)", (120, 242, 148)),
            ]
        ):
            strip[36:, ci * w : (ci + 1) * w] = arr
            cv2.putText(strip, lb, (ci * w + 12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2, cv2.LINE_AA)
        Image.fromarray(strip).save(reg_dir / f"regression_{sc[:6]}.png")

        if sc == "lamp":
            cm = inp.min(axis=-1) >= 250
            safety["lamp_255_core_min_dn"] = int(p_ours[cm].min()) if cm.any() else 255
        elif sc == "day":
            safety["day_psnr_db"] = round(bench.psnr_f32(p_ours, inp), 2)
            safety["day_max_mean_rgb_shift_dn"] = round(float(np.abs(p_ours.astype(np.float32).mean((0, 1)) - inp.astype(np.float32).mean((0, 1))).max()), 3)
        else:
            m_s4 = measure_et_exact(inp, p_s4)
            m_ours = measure_et_exact(inp, p_ours)
            safety[sc[:6]] = {
                "step4_dark_y": round(m_s4["dark_y"], 2),
                "ours_dark_y": round(m_ours["dark_y"], 2),
                "step4_green": round(m_s4["green"], 2),
                "ours_green": round(m_ours["green"], 2),
                "step4_chroma_hf": round(m_s4["chroma_hf"], 3),
                "ours_chroma_hf": round(m_ours["chroma_hf"], 3),
            }

    res["safety"] = safety
    return res


def benchmark_fp16_latency(net_s4: nn.Module, net_ours: nn.Module, device: torch.device) -> dict:
    if device.type != "cuda":
        return {}
    out = {}
    x = torch.rand(1, 3, 768, 960, device=device, dtype=torch.float16)
    for tag, net in (("step4_151k", net_s4), ("v262color_285k", net_ours)):
        m = net.half().eval()
        with torch.inference_mode():
            for _ in range(15):
                _ = m(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 60
            for _ in range(iters):
                _ = m(x)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / iters
        out[f"{tag}_rtx5090_fp16_ms"] = round(ms, 3)
        net.float()
    return out


def verify_onnx_file(onnx_path: Path) -> dict:
    import onnx

    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)
    ops = sorted({n.op_type for n in m.graph.node})
    return {
        "file": onnx_path.name,
        "size_kb": round(onnx_path.stat().st_size / 1024.0, 1),
        "opset": int(m.opset_import[0].version),
        "has_bn": "BatchNormalization" in ops,
        "ops": ops,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ck_s4 = torch.load(S4_EXP_DIR / "best_slim.pth", map_location="cpu", weights_only=True)
    net_s4 = MobileIE6ChV1OptSlim(*ck_s4["cfg"]).to(device).eval()
    net_s4.load_state_dict(ck_s4["params"], strict=True)

    ck_ours = torch.load(EXP_DIR / "best_slim.pth", map_location="cpu", weights_only=True)
    net_ours = MobileIE6ChV1V262ColorSlim(*ck_ours["cfg"]).to(device).eval()
    net_ours.load_state_dict(ck_ours["params"], strict=True)

    cams = ["front_video52", "right_video54", "left_video53", "rear_video51"]
    all_rows = {k: [] for k in ("input", "step4", "orin_d", "orin_sharp", "v262color_ours")}
    per_cam = {}
    seq_ours = {}
    seq_s4 = {}
    seq_od = {}
    group_cache = {}
    rep_samples = {}
    sample_left04 = None
    per_frame_csv = []

    for cam in cams:
        in_files = sorted((ET_ARCH_DIR / "input" / cam).glob("*.png"))
        assert len(in_files) == 24, f"Expected 24 frames in {cam}, got {len(in_files)}"
        inps = [load_rgb(fp) for fp in in_files]
        s4s = [load_rgb(S4_ARCH_DIR / cam / fp.name) for fp in in_files]
        ods = [load_rgb(ET_ARCH_DIR / "orin_d" / cam / fp.name) for fp in in_files]
        oshs = [load_rgb(ET_ARCH_DIR / "orin_sharp" / cam / fp.name) for fp in in_files]
        ours_list = infer_batch(net_ours, inps, device, batch_size=12)

        seq_ours[cam] = ours_list
        seq_s4[cam] = s4s
        seq_od[cam] = ods

        (OUT_DIR / "frames_v262color" / cam).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "frames_compare_4col" / cam).mkdir(parents=True, exist_ok=True)

        cam_rows = {k: [] for k in all_rows}
        cmp4_mp4_frames = []

        for fp, inp, s4, od, osh, ours in zip(in_files, inps, s4s, ods, oshs, ours_list):
            stem = fp.stem
            gid = stem.split("_")[0]
            Image.fromarray(ours).save(OUT_DIR / "frames_v262color" / cam / f"{stem}.png")

            mi = measure_et_exact(inp, inp)
            ms4 = measure_et_exact(inp, s4)
            mod = measure_et_exact(inp, od)
            mosh = measure_et_exact(inp, osh)
            mours = measure_et_exact(inp, ours)

            for k, m in (
                ("input", mi),
                ("step4", ms4),
                ("orin_d", mod),
                ("orin_sharp", mosh),
                ("v262color_ours", mours),
            ):
                cam_rows[k].append(m)
                all_rows[k].append(m)

            c4 = make_4col_1to1(inp, s4, od, ours, f"{cam[:5]}/{gid}", ms4["green"], mod["green"], mours["green"])
            Image.fromarray(c4).save(OUT_DIR / "frames_compare_4col" / cam / f"{stem}_compare4.png")
            cmp4_mp4_frames.append(c4)

            group_cache.setdefault(gid, {})[cam] = {
                "inp": inp,
                "s4": s4,
                "od": od,
                "ours": ours,
                "g_s4": ms4["green"],
                "g_od": mod["green"],
                "g_ours": mours["green"],
            }

            target_gid = "000004" if cam == "left_video53" else "000021"
            if gid == target_gid:
                rep_samples[cam] = {"stem": stem, "input": inp, "s4": s4, "od": od, "osharp": osh, "ours": ours}
            if cam == "left_video53" and gid == "000004":
                sample_left04 = {"stem": stem, "input": inp, "s4": s4, "od": od, "osharp": osh, "ours": ours}

            per_frame_csv.append(
                {
                    "camera": cam,
                    "frame": stem,
                    "s4_dark_y": round(ms4["dark_y"], 2),
                    "od_dark_y": round(mod["dark_y"], 2),
                    "ours_dark_y": round(mours["dark_y"], 2),
                    "s4_green": round(ms4["green"], 2),
                    "od_green": round(mod["green"], 2),
                    "ours_green": round(mours["green"], 2),
                    "od_y_hf": round(mod["y_hf"], 3),
                    "ours_y_hf": round(mours["y_hf"], 3),
                    "s4_chroma_hf": round(ms4["chroma_hf"], 3),
                    "od_chroma_hf": round(mod["chroma_hf"], 3),
                    "ours_chroma_hf": round(mours["chroma_hf"], 3),
                    "od_pinhole_pct": round(mod["pinhole_pct"], 3),
                    "ours_pinhole_pct": round(mours["pinhole_pct"], 3),
                }
            )

        encode_list_mp4(cmp4_mp4_frames, OUT_DIR / f"{cam}_compare4_s4_v262d_ours.mp4", fps=4.0)
        encode_list_mp4(ours_list, OUT_DIR / f"{cam}_v262color_ours.mp4", fps=4.0)

        per_cam[cam] = {
            k: aggregate_et_metrics(
                cam_rows[k],
                {cam: ours_list} if k == "v262color_ours" else ({cam: s4s} if k == "step4" else ({cam: ods} if k == "orin_d" else None)),
            )
            for k in all_rows
        }
        print(
            f"[{cam}] Green(DN): Step4={per_cam[cam]['step4']['green']:+.2f} | "
            f"OrinD={per_cam[cam]['orin_d']['green']:+.2f} | Ours={per_cam[cam]['v262color_ours']['green']:+.2f} || "
            f"Y_HF(DN): OrinD={per_cam[cam]['orin_d']['y_hf']:.2f} vs Ours={per_cam[cam]['v262color_ours']['y_hf']:.2f}",
            flush=True,
        )

    # Build 24-group 3-way 4-Camera Quad comparison (`V1+Step4` | `Orin V26.2 D` | `V1-V262Color Ours`)
    quad_dir = OUT_DIR / "quad_3way_frames"
    quad_dir.mkdir(parents=True, exist_ok=True)
    quad_mp4 = []
    for gid in sorted(group_cache.keys()):
        g = group_cache[gid]
        if len(g) < 4:
            continue
        panels = []
        for mk, gk, mtitle in (
            ("s4", "g_s4", f"Group {gid} | V1+Step4 (151.7K)"),
            ("od", "g_od", f"Group {gid} | Orin V26.2 D (3.25M)"),
            ("ours", "g_ours", f"Group {gid} | V1-V262Color Ours (151.7K)"),
        ):
            tiles = []
            for cam in ("front_video52", "right_video54", "left_video53", "rear_video51"):
                t = cv2.resize(g[cam][mk], (384, 307), interpolation=cv2.INTER_AREA)
                col = (120, 242, 148) if mk == "ours" else ((135, 206, 255) if mk == "od" else (255, 196, 105))
                cv2.putText(
                    t,
                    f"{cam[:5]} G={g[cam][gk]:+.1f}",
                    (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    col,
                    2,
                    cv2.LINE_AA,
                )
                tiles.append(t)
            q = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
            panels.append(add_banner_rgb(q, mtitle))
        row3 = np.hstack(panels)
        Image.fromarray(row3).save(quad_dir / f"group_{gid}_quad_s4_v262d_ours.png")
        quad_mp4.append(row3)
    encode_list_mp4(quad_mp4, OUT_DIR / "all_4cam_quad_step4_vs_v262d_vs_ours.mp4", fps=3.0)

    # 1:1 native-pixel 4-cam audit board + dedicated left/000004 blue license plate audit
    build_4col_1to1_audit_board(rep_samples, OUT_DIR / "audit_1to1_v262color_vs_v262d_board.png")
    plate_audit = audit_left_000004_blue_plate(sample_left04, OUT_DIR / "left_000004_blue_plate_color_audit.png")

    # Closed-book pos05 + regression scenes + ONNX + FP16 speed
    reg_and_pos05 = eval_closed_book_and_regression(net_s4, net_ours, device, OUT_DIR)
    onnx_info = verify_onnx_file(EXP_DIR / "mobileie_v1_v262color_960x768.onnx")
    speed_info = benchmark_fp16_latency(net_s4, net_ours, device)

    with open(OUT_DIR / "per_frame_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_frame_csv[0].keys()))
        w.writeheader()
        w.writerows(per_frame_csv)

    overall = {
        k: aggregate_et_metrics(
            all_rows[k],
            seq_ours if k == "v262color_ours" else (seq_s4 if k == "step4" else (seq_od if k == "orin_d" else None)),
        )
        for k in all_rows
    }

    report = {
        "session": "session_20261222_174412_bt601_full_png",
        "total_frames": 96,
        "model_comparison_params": {
            "V1_Step4_slim": count_params(net_s4),
            "Orin_V26_2_D": 3250396,
            "Orin_V26_2_Sharp": 16402140,
            "V1_V262Color_Ours_slim": count_params(net_ours),
            "V1_V262Color_slim_diff": ck_ours["slim_diff"],
        },
        "onnx_verification": onnx_info,
        "speed_benchmark": speed_info,
        "overall_96frames_et_dark35": overall,
        "left_000004_blue_license_plate_audit": plate_audit,
        "closed_book_and_regression": reg_and_pos05,
        "per_camera": per_cam,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_DIR / "verification_report.json", "w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
            default=lambda o: int(o) if isinstance(o, np.integer) else float(o),
        )

    print("\n=== OVERALL 96-FRAME ET 174412 SUMMARY (`Y_in <= 35`) ===")
    for k, v in overall.items():
        print(f"  {k:16s}: {v}")
    _jd = lambda obj: json.dumps(obj, indent=2, ensure_ascii=False, default=lambda o: int(o) if isinstance(o, np.integer) else float(o))
    print("\n=== LEFT/000004 BLUE LICENSE PLATE AUDIT ===")
    print(_jd(plate_audit))
    print("\n=== CLOSED-BOOK POS05 & REGRESSION SAFETY ===")
    print(_jd(reg_and_pos05))
    print(f"\n[ALL DONE in {report['elapsed_sec']}s] Outputs -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
