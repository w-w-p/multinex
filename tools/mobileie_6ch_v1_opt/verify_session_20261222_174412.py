#!/usr/bin/env python3
"""Complete Blind Verification of MobileIE-6Ch V1+Step4 on session_20261222_174412_bt601_full_png.

Evaluates all 96 frames (4 cameras x 24 synchronized timestamps) comparing:
  - Input (BT.601 Full-Range PNG -> 960x768 deployment resolution)
  - MobileIE-6Ch V1 (Stage4, 101.6K slimmed)
  - MobileIE-6Ch V1+Step4 (Ours, 151.7K slimmed)

Outputs into `video_outputs/verify_20261222_174412_step4/`:
  1. All 96 enhanced Step 4 frames (`frames_step4/<camera>/<name>.png`) & 96 3-col 1:1 comparison PNGs
  2. Per-camera 3-column 1:1 comparison MP4s + standalone Step 4 MP4s + 24-group 4-camera Quad MP4
  3. 4-camera True 1:1 Native-Pixel Dark-Region Zoom + Inline Luminance Histogram Audit Board
  4. Per-camera & overall quantitative metrics JSON + CSV (luminance percentiles, <22 DN black-shadow ratio,
     dark chroma speckle, low-freq chroma mud, 2-6px coherent texture energy, 1px pinhole ratio,
     >=250 highlight core retention, and temporal frame-to-frame stability).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
SESS_DIR = Path("/data/wwp/data/et_avm_uyvy_capture/session_20261222_174412_bt601_full_png")
OUT_DIR = ROOT / "video_outputs/verify_20261222_174412_step4"

for p in (str(THIS_DIR), str(ROOT / "tools/mobileie_6ch"), str(ROOT / "tools/model_shootout_20261221")):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_grand_benchmark as bench
from export_step4_videos import (
    add_banner_rgb,
    encode_list_mp4,
    infer_batch,
    load_models,
    make_3col_frame,
)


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


def draw_luma_hist(arr_u8: np.ndarray, width: int, height: int = 76) -> Image.Image:
    y = bench.to_y(arr_u8)
    hist, _ = np.histogram(y, bins=64, range=(0.0, 255.0))
    hist_f = hist.astype(np.float32) / max(float(hist.max()), 1.0)
    im = Image.new("RGB", (width, height), (20, 25, 32))
    dr = ImageDraw.Draw(im)
    x_22 = int(round(width * (22.0 / 255.0)))
    dr.rectangle([0, 0, x_22, height - 18], fill=(48, 22, 26))
    for bi in range(64):
        x0 = int(round(bi * width / 64.0))
        x1 = max(x0 + 1, int(round((bi + 1) * width / 64.0)) - 1)
        bh = int(round(hist_f[bi] * (height - 24)))
        col = (255, 95, 86) if bi < 6 else (88, 166, 255)
        if bh > 0:
            dr.rectangle([x0, height - 18 - bh, x1, height - 18], fill=col)
    p10, p50, p90 = np.percentile(y, [10, 50, 90])
    ink_pct = float((y < 22.0).mean() * 100.0)
    _, _, f_sm = get_fonts()
    dr.text(
        (4, height - 16),
        f"Y P10/50/90={p10:.0f}/{p50:.0f}/{p90:.0f} | <22DN={ink_pct:.1f}%",
        font=f_sm,
        fill=(210, 220, 230),
    )
    return im


def frame_metrics(pred_u8: np.ndarray, inp_u8: np.ndarray) -> dict:
    p = pred_u8.astype(np.float32)
    x = inp_u8.astype(np.float32)
    yp = bench.to_y(p)
    yx = bench.to_y(x)

    dark30 = yx < 30.0
    dark20 = (yx >= 2.0) & (yx < 22.0)
    p05, p10, p50, p90, p95 = [float(v) for v in np.percentile(yp, [5, 10, 50, 90, 95])]

    med3 = cv2.medianBlur(yp.astype(np.uint8), 3).astype(np.float32)
    lp3 = cv2.GaussianBlur(yp, (3, 3), 0.8)
    lp11 = cv2.GaussianBlur(yp, (11, 11), 2.8)
    tex_map = np.abs(lp3 - lp11)
    pin_map = np.abs(yp - med3) > 12.0

    # Highlight core retention where input RGB min >= 248
    hi_m = inp_u8.min(axis=-1) >= 248
    hi_min = float(pred_u8[hi_m].min(axis=-1).mean()) if hi_m.sum() > 10 else 255.0

    return {
        "mean_y": float(yp.mean()),
        "p10_y": p10,
        "p50_y": p50,
        "p90_y": p90,
        "dark20_out_y": float(yp[dark20].mean()) if dark20.sum() > 100 else float(yp.mean()),
        "ink_shadow_lt22_pct": float((yp[dark20] < 22.0).mean() * 100.0) if dark20.sum() > 100 else 0.0,
        "dark30_chroma_hf": bench.chroma_hf(p, dark30 if dark30.sum() > 100 else None),
        "dark30_mud_lf": bench.chroma_lf_mud(p, dark30 if dark30.sum() > 200 else None),
        "coherent_tex_dn": float(tex_map[dark30].mean()) if dark30.sum() > 100 else float(tex_map.mean()),
        "pinhole_pct": float(pin_map[dark30].mean() * 100.0) if dark30.sum() > 100 else float(pin_map.mean() * 100.0),
        "highlight_core_mean": hi_min,
    }


def summarize_metrics(rows: list[dict], arrs: list[np.ndarray]) -> dict:
    keys = list(rows[0].keys())
    out = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys}
    if len(arrs) > 1:
        mads = []
        for a, b in zip(arrs[:-1], arrs[1:]):
            mads.append(float(np.abs(bench.to_y(a) - bench.to_y(b)).mean()))
        out["temporal_mad_dn"] = round(float(np.mean(mads)), 3)
    return out


def build_1to1_audit_board(rep_samples: dict, out_path: Path):
    """Build 4-Camera True 1:1 Native-Pixel Dark ROI + Luminance Histogram Audit Board."""
    f_title, f_sub, f_sm = get_fonts()
    cols = [
        ("input", "Input (BT.601 Full PNG 960x768)"),
        ("v1", "MobileIE-6Ch V1 (Stage4 101.6K)"),
        ("s4", "MobileIE-6Ch V1+Step4 (Ours 151.7K)"),
    ]
    tile_w = 460
    full_h = int(round(tile_w * 768 / 960))
    crop_h = 240
    gap = 12
    margin = 16
    W = margin * 2 + len(cols) * tile_w + (len(cols) - 1) * gap

    cams = [
        ("front_video52", "Front (video52)", (250, 380, 710, 620)),
        ("left_video53", "Left (video53)", (250, 380, 710, 620)),
        ("right_video54", "Right (video54)", (250, 380, 710, 620)),
        ("rear_video51", "Rear (video51)", (250, 380, 710, 620)),
    ]

    row_h = 28 + full_h + 6 + 24 + crop_h + 6 + 76 + 18
    H = margin * 2 + 44 + len(cams) * row_h
    canvas = Image.new("RGB", (W, H), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin + 6),
        "Blind Test: session_20261222_174412_bt601_full_png (Full Frame + True 1:1 Native-Pixel Dark ROI + Luma Histogram)",
        font=f_title,
        fill=(240, 246, 252),
    )

    cy = margin + 44
    for cam_key, cam_label, (x0, y0, x1, y1) in cams:
        item = rep_samples[cam_key]
        stem = item["stem"]
        for ci, (k, ctitle) in enumerate(cols):
            ox = margin + ci * (tile_w + gap)
            arr = item[k]
            im_f = Image.fromarray(arr).resize((tile_w, full_h), Image.Resampling.BILINEAR)
            df = ImageDraw.Draw(im_f)
            sx, sy = tile_w / 960.0, full_h / 768.0
            df.rectangle([int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)], outline=(255, 69, 58), width=2)

            col_c = (126, 231, 135) if k == "s4" else ((255, 200, 110) if k == "v1" else (230, 237, 243))
            draw.text((ox, cy + 4), f"{cam_label} [{stem[:6]}] | {ctitle}", font=f_sub, fill=col_c)
            canvas.paste(im_f, (ox, cy + 28))

            yc = cy + 28 + full_h + 6
            draw.text((ox, yc + 3), f"{cam_label} Dark ROI — True 1:1 Native Pixels (460x240)", font=f_sm, fill=(165, 214, 255))
            crop = arr[y0:y1, x0:x1]
            canvas.paste(Image.fromarray(crop), (ox, yc + 24))

            yh = yc + 24 + crop_h + 6
            canvas.paste(draw_luma_hist(crop, tile_w, 76), (ox, yh))
        cy += row_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net_v1, net_s4 = load_models("avm_sa8255", device)

    cams_order = ["front_video52", "left_video53", "right_video54", "rear_video51"]
    per_cam_summary = {}
    per_frame_csv = []
    group_frames = {}
    rep_samples = {}

    for cam in cams_order:
        files = sorted(glob.glob(str(SESS_DIR / cam / "*.png")))
        inps = [
            cv2.resize(np.asarray(Image.open(fp).convert("RGB")), (960, 768), interpolation=cv2.INTER_AREA)
            for fp in files
        ]
        v1s = infer_batch(net_v1, inps, device, batch_size=12)
        s4s = infer_batch(net_s4, inps, device, batch_size=12)

        (OUT_DIR / "frames_step4" / cam).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "frames_compare_3col" / cam).mkdir(parents=True, exist_ok=True)

        cmp3_list = []
        m_in, m_v1, m_s4 = [], [], []
        for idx, (fp, inp, v1, s4) in enumerate(zip(files, inps, v1s, s4s)):
            stem = Path(fp).stem
            gid = stem.split("_")[0]
            Image.fromarray(s4).save(OUT_DIR / "frames_step4" / cam / f"{stem}.png")
            c3 = make_3col_frame(inp, v1, s4, f"20261222_174412/{cam[:5]}/{gid}")
            Image.fromarray(c3).save(OUT_DIR / "frames_compare_3col" / cam / f"{stem}_compare3.png")
            cmp3_list.append(c3)
            group_frames.setdefault(gid, {})[cam] = (inp, v1, s4)

            mi = frame_metrics(inp, inp)
            mv = frame_metrics(v1, inp)
            ms = frame_metrics(s4, inp)
            m_in.append(mi)
            m_v1.append(mv)
            m_s4.append(ms)
            per_frame_csv.append(
                {
                    "camera": cam,
                    "frame": stem,
                    "in_mean_y": round(mi["mean_y"], 2),
                    "v1_mean_y": round(mv["mean_y"], 2),
                    "s4_mean_y": round(ms["mean_y"], 2),
                    "v1_dark30_ch": round(mv["dark30_chroma_hf"], 3),
                    "s4_dark30_ch": round(ms["dark30_chroma_hf"], 3),
                    "v1_mud_lf": round(mv["dark30_mud_lf"], 3),
                    "s4_mud_lf": round(ms["dark30_mud_lf"], 3),
                    "v1_tex_dn": round(mv["coherent_tex_dn"], 3),
                    "s4_tex_dn": round(ms["coherent_tex_dn"], 3),
                    "v1_pinhole_pct": round(mv["pinhole_pct"], 3),
                    "s4_pinhole_pct": round(ms["pinhole_pct"], 3),
                }
            )

        # Pick darkest / mid representative frame for 1:1 audit board
        darkest_idx = int(np.argmin([r["mean_y"] for r in m_in]))
        rep_samples[cam] = {
            "stem": Path(files[darkest_idx]).stem,
            "input": inps[darkest_idx],
            "v1": v1s[darkest_idx],
            "s4": s4s[darkest_idx],
        }

        encode_list_mp4(cmp3_list, OUT_DIR / f"{cam}_compare3.mp4", fps=4.0)
        encode_list_mp4(s4s, OUT_DIR / f"{cam}_step4.mp4", fps=4.0)

        per_cam_summary[cam] = {
            "count": len(files),
            "darkest_frame": Path(files[darkest_idx]).stem,
            "input": summarize_metrics(m_in, inps),
            "v1_stage4": summarize_metrics(m_v1, v1s),
            "step4": summarize_metrics(m_s4, s4s),
        }
        print(f"[Verified {cam}] {len(files)} frames | darkest={Path(files[darkest_idx]).stem}", flush=True)

    # Synchronized 24-group 4-Camera Surround-View Quad Videos:
    #   (1) Left 2x2 Input vs Right 2x2 V1+Step4
    #   (2) Left 2x2 V1 Stage4 vs Right 2x2 V1+Step4
    quad_in_s4 = []
    quad_v1_s4 = []
    for gid in sorted(group_frames.keys()):
        g = group_frames[gid]
        if len(g) < 4:
            continue
        t_in, t_v1, t_s4 = [], [], []
        for cam in ("front_video52", "right_video54", "left_video53", "rear_video51"):
            ti = cv2.resize(g[cam][0], (480, 384), interpolation=cv2.INTER_AREA)
            tv = cv2.resize(g[cam][1], (480, 384), interpolation=cv2.INTER_AREA)
            ts = cv2.resize(g[cam][2], (480, 384), interpolation=cv2.INTER_AREA)
            for tile, col in ((ti, (230, 230, 230)), (tv, (255, 200, 110)), (ts, (120, 240, 145))):
                cv2.putText(tile, cam[:5], (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)
            t_in.append(ti)
            t_v1.append(tv)
            t_s4.append(ts)
        qi = add_banner_rgb(np.vstack([np.hstack(t_in[:2]), np.hstack(t_in[2:])]), f"20261222_174412 Group {gid} | 4-Cam Input")
        qv = add_banner_rgb(
            np.vstack([np.hstack(t_v1[:2]), np.hstack(t_v1[2:])]),
            f"20261222_174412 Group {gid} | 4-Cam V1 (Stage4)",
            color=(255, 200, 110),
        )
        qs = add_banner_rgb(
            np.vstack([np.hstack(t_s4[:2]), np.hstack(t_s4[2:])]),
            f"20261222_174412 Group {gid} | 4-Cam V1+Step4 (Ours)",
            color=(120, 240, 145),
        )
        quad_in_s4.append(np.hstack([qi, qs]))
        quad_v1_s4.append(np.hstack([qv, qs]))
        if gid in ("000000", "000012", "000023"):
            Image.fromarray(np.hstack([qv, qs])).save(OUT_DIR / f"quad_v1_vs_step4_group_{gid}.png")

    encode_list_mp4(quad_in_s4, OUT_DIR / "quad_4cam_input_vs_step4.mp4", fps=4.0)
    encode_list_mp4(quad_v1_s4, OUT_DIR / "quad_4cam_v1stage4_vs_step4.mp4", fps=4.0)

    build_1to1_audit_board(rep_samples, OUT_DIR / "00_1to1_dark_roi_and_histogram_4cams.png")

    with open(OUT_DIR / "per_frame_metrics.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(per_frame_csv[0].keys()))
        wr.writeheader()
        wr.writerows(per_frame_csv)

    # Compute overall 96-frame average across 4 cameras
    overall = {}
    for model_key in ("input", "v1_stage4", "step4"):
        mk = list(per_cam_summary["front_video52"][model_key].keys())
        overall[model_key] = {
            k: round(float(np.mean([per_cam_summary[c][model_key][k] for c in cams_order])), 3) for k in mk
        }

    report = {
        "dataset": str(SESS_DIR),
        "total_frames": 96,
        "groups": 24,
        "elapsed_sec": round(time.time() - t0, 2),
        "overall_96frames": overall,
        "per_camera": per_cam_summary,
    }
    with open(OUT_DIR / "verification_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
