#!/usr/bin/env python3
"""Generate 1:1 Native-Pixel Visual Progression Boards & Luminance Histogram Plots Across V1 -> Steps 1..4."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
V2_REF = ROOT / "video_outputs/mobileie_6ch_v2_20261222/frames"
OUT_ROOT = ROOT / "video_outputs/mobileie_6ch_v1_opt_20261222"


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


def load_frame(scene: str, tag: str) -> np.ndarray:
    if tag in ("input", "stage4"):
        p = V2_REF / scene / f"{tag}.png"
    else:
        p = OUT_ROOT / "frames" / scene / f"{tag}.png"
    return np.asarray(Image.open(p).convert("RGB"))


def draw_luma_hist(crop_u8: np.ndarray, width: int, height: int = 76) -> Image.Image:
    """Render an inline luminance histogram bar with P10 / P50 / P90 & <22 DN black-shadow marker."""
    y = (0.299 * crop_u8[..., 0] + 0.587 * crop_u8[..., 1] + 0.114 * crop_u8[..., 2]).astype(np.float32)
    hist, _ = np.histogram(y, bins=64, range=(0.0, 255.0))
    hist_f = hist.astype(np.float32) / max(float(hist.max()), 1.0)

    im = Image.new("RGB", (width, height), (20, 25, 32))
    dr = ImageDraw.Draw(im)
    # Highlight < 22 DN ink-black shadow zone in dark red tint
    x_22 = int(round(width * (22.0 / 255.0)))
    dr.rectangle([0, 0, x_22, height - 18], fill=(48, 22, 26))

    bw = max(1, width // 64)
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


def build_board(title: str, rows_cfg: list, cols_cfg: list, out_name: str):
    f_title, f_sub, f_sm = get_fonts()
    tile_w = 360
    gap = 10
    margin = 14
    W = margin * 2 + len(cols_cfg) * tile_w + (len(cols_cfg) - 1) * gap

    # Compute exact canvas height
    total_h = margin * 2 + 44
    for scene, label, box in rows_cfg:
        sample = load_frame(scene, "input")
        sh, sw = sample.shape[:2]
        full_h = int(round(tile_w * sh / sw))
        crop_h = box[3] - box[1]
        total_h += 28 + full_h + 6 + 24 + crop_h + 6 + 76 + 18

    canvas = Image.new("RGB", (W, total_h), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, margin + 6), title, font=f_title, fill=(240, 246, 252))

    cy = margin + 44
    for scene, row_label, box in rows_cfg:
        sample = load_frame(scene, "input")
        sh, sw = sample.shape[:2]
        full_h = int(round(tile_w * sh / sw))
        x0, y0, x1, y1 = box
        # Force exact 1:1 native pixel crop width = tile_w (zero interpolation blur!)
        cx_mid = (x0 + x1) // 2
        x0_1to1 = max(0, min(sw - tile_w, cx_mid - tile_w // 2))
        x1_1to1 = x0_1to1 + tile_w
        crop_h = y1 - y0

        for ci, (tag, col_title) in enumerate(cols_cfg):
            ox = margin + ci * (tile_w + gap)
            arr = load_frame(scene, tag)
            im_full = Image.fromarray(arr).resize((tile_w, full_h), Image.Resampling.BILINEAR)
            d_f = ImageDraw.Draw(im_full)
            sx, sy = tile_w / float(sw), full_h / float(sh)
            d_f.rectangle(
                [int(x0_1to1 * sx), int(y0 * sy), int(x1_1to1 * sx), int(y1 * sy)],
                outline=(255, 69, 58),
                width=2,
            )

            col_color = (126, 231, 135) if tag == "step4" else ((88, 166, 255) if tag.startswith("step") else (230, 237, 243))
            draw.text((ox, cy + 4), f"{col_title}", font=f_sub, fill=col_color)
            canvas.paste(im_full, (ox, cy + 28))

            # TRUE 1:1 Native Pixel Crop (1 image pixel == 1 display pixel!)
            yc_top = cy + 28 + full_h + 6
            draw.text((ox, yc_top + 3), f"{row_label} (1:1 Native Pixels)", font=f_sm, fill=(165, 214, 255))
            crop_arr = arr[y0:y1, x0_1to1:x1_1to1]
            canvas.paste(Image.fromarray(crop_arr), (ox, yc_top + 24))

            # Inline Luminance Histogram of the 1:1 dark ROI
            yh_top = yc_top + 24 + crop_h + 6
            hist_im = draw_luma_hist(crop_arr, tile_w, 76)
            canvas.paste(hist_im, (ox, yh_top))

        cy += 28 + full_h + 6 + 24 + crop_h + 6 + 76 + 18

    out_p = OUT_ROOT / out_name
    canvas.save(out_p)
    print("[Saved Gallery]", out_p)


def main():
    cols = [
        ("input", "Input (1-Frame)"),
        ("stage4", "V1 Stage4 (101.6K Base)"),
        ("step1", "+Step1 (YLAFA+MonoCurve)"),
        ("step2", "+Step2 (+Multinex Vmax+1x)"),
        ("step3", "+Step3 (+SNR Gate+Dilated)"),
        ("step4", "+Step4 (+VGG19+ExtremeS4)"),
    ]

    build_board(
        "ET Car Extreme-Dark Garage Step-by-Step Ablation on V1 (Full Frame + True 1:1 Native-Pixel Dark ROI + Luma Histogram)",
        [
            ("000010_1796801471584", "ET 000010 Garage Floor & Bracket Text", (260, 355, 620, 565)),
            ("000165_1796801790726", "ET 000165 Dark Concrete, Board & Wire", (240, 445, 600, 665)),
            ("pos05_cam2", "Closed-Book pos05_cam2 Floor & Mount", (260, 390, 620, 600)),
        ],
        cols,
        "01_et_garage_v1_to_step4_1to1.png",
    )

    build_board(
        "Lijing Lab Extreme-Dark Step-by-Step Ablation on V1 (Full Frame + True 1:1 Anti-Black-Shadow & Texture ROI + Histogram)",
        [
            ("office_02__pos01_20261212_194653_v0", "Lijing office_02 Chair & Shadow Zone", (80, 250, 440, 490)),
            ("extreme0", "Lijing extreme0 Dark Office & Floor", (180, 220, 540, 460)),
            ("extreme3", "Lijing extreme3 Cabinet Vertical Slats", (140, 240, 500, 470)),
        ],
        cols,
        "02_lijing_lab_v1_to_step4_1to1.png",
    )

    import sys
    import time
    import torch

    sys.path.insert(0, str(ROOT / "tools/mobileie_6ch_v1_opt"))
    from arch_mobileie_6ch_v1_opt import MobileIE6ChV1OptSlim

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        x = torch.rand(1, 3, 768, 960, device=dev)
        lat = {}
        for st in (1, 2, 3):
            net = MobileIE6ChV1OptSlim(arch_step=st, c1=(16 if st == 1 else 20)).to(dev).eval()
            for _ in range(15):
                _ = net(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(60):
                _ = net(x)
            torch.cuda.synchronize()
            fp32_ms = (time.perf_counter() - t0) * 1000.0 / 60.0

            net16 = net.half()
            x16 = x.half()
            for _ in range(15):
                _ = net16(x16)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(60):
                _ = net16(x16)
            torch.cuda.synchronize()
            fp16_ms = (time.perf_counter() - t0) * 1000.0 / 60.0
            lat[f"step{st}"] = {"fp32_ms": round(fp32_ms, 2), "fp16_ms": round(fp16_ms, 2)}
        with open(OUT_ROOT / "latency_5090_960x768.json", "w", encoding="utf-8") as f:
            json.dump(lat, f, indent=2)
        print("[Latency 960x768]", json.dumps(lat))


if __name__ == "__main__":
    main()
