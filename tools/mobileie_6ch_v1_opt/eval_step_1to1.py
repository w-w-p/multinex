#!/usr/bin/env python3
"""1:1 Full-Resolution Visual + Luminance Histogram + Closed-Book Benchmark Evaluator for V1-Opt Steps."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
for p in (str(THIS_DIR), str(ROOT / "tools/mobileie_6ch"), str(ROOT / "tools/model_shootout_20261221")):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_mobileie_6ch_v1_opt import MobileIE6ChV1OptSlim, count_params
import run_grand_benchmark as bench

V2_FRAMES_REF = ROOT / "video_outputs/mobileie_6ch_v2_20261222/frames"
EXP_ROOT = ROOT / "experiments/mobileie_6ch_v1_opt_20261222"
OUT_ROOT = ROOT / "video_outputs/mobileie_6ch_v1_opt_20261222"


@torch.inference_mode()
def infer_1to1(net: nn.Module, img_u8: np.ndarray, device: torch.device) -> np.ndarray:
    h, w = img_u8.shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    pad = cv2.copyMakeBorder(img_u8, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else img_u8
    t = torch.from_numpy((pad.astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
    out = net(t)[0, :, :h, :w].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def analyze_dark_1to1_and_hist(pred_u8: np.ndarray, inp_u8: np.ndarray, box=None) -> dict:
    """Compute luminance histogram distribution + dark-zone ink-shadow pct + texture-vs-pinhole ratio."""
    p = pred_u8.astype(np.float32)
    x = inp_u8.astype(np.float32)
    if box is not None:
        x0, y0, x1, y1 = box
        p = p[y0:y1, x0:x1]
        x = x[y0:y1, x0:x1]

    yp = 0.299 * p[..., 0] + 0.587 * p[..., 1] + 0.114 * p[..., 2]
    yx = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]

    # Luminance histogram percentiles
    p05, p10, p25, p50, p75, p90 = [round(float(v), 2) for v in np.percentile(yp, [5, 10, 25, 50, 75, 90])]
    # Ink-black shadow puddle ratio (< 22 DN in output where input was < 25 DN)
    dark_in = yx < 25.0
    ink_shadow_pct = round(float((yp[dark_in] < 22.0).mean() * 100.0), 2) if dark_in.sum() > 50 else 0.0

    # Coherent 2-6 px surface texture std vs 1-px salt-and-pepper pinhole outlier count
    med3 = cv2.medianBlur(yp.astype(np.uint8), 3).astype(np.float32)
    lp3 = cv2.GaussianBlur(yp, (3, 3), 0.8)
    lp11 = cv2.GaussianBlur(yp, (11, 11), 2.8)
    coherent_tex_dn = round(float((lp3 - lp11).std()), 3)
    pinhole_pct = round(float((np.abs(yp - med3) > 12.0).mean() * 100.0), 3)

    # Chroma mud (low-freq 21x21) and chroma speckle (high-freq 5x5)
    mud_lf = round(bench.chroma_lf_mud(p, dark_in if dark_in.sum() > 200 else None), 3)
    ch_hf = round(bench.chroma_hf(p, dark_in if dark_in.sum() > 200 else None), 3)

    return {
        "mean_y": round(float(yp.mean()), 2),
        "hist_p05_10_50_90": [p05, p10, p50, p90],
        "ink_shadow_lt22_pct": ink_shadow_pct,
        "coherent_tex_2to6px_dn": coherent_tex_dn,
        "pinhole_gt12dn_pct": pinhole_pct,
        "chroma_mud_lf": mud_lf,
        "chroma_speckle_hf": ch_hf,
    }


def load_slim(step: int, domain: str, device: torch.device):
    p = EXP_ROOT / f"step{step}_{domain}/best_slim.pth"
    ckpt = torch.load(p, map_location="cpu", weights_only=True)
    net = MobileIE6ChV1OptSlim(*ckpt["cfg"]).to(device).eval()
    net.load_state_dict(ckpt["params"], strict=True)
    return net, ckpt


def check_onnx(onnx_p: Path) -> dict:
    import onnx
    m = onnx.load(str(onnx_p))
    onnx.checker.check_model(m)
    ops = sorted({n.op_type for n in m.graph.node})
    return {
        "size_kb": round(onnx_p.stat().st_size / 1024.0, 1),
        "opset": int(m.opset_import[0].version),
        "has_bn": "BatchNormalization" in ops,
        "ops": ops,
    }


def eval_pos05_closed_book(net_avm: nn.Module, device: torch.device) -> dict:
    avm_dir = ROOT / "datasets/avm_real_nv12_paired_20261203/paired_png"
    psnrs, ssims, ch_darks, nccs = [], [], [], []
    for cam in range(4):
        lp = avm_dir / f"low/pos05_cam{cam}.png"
        gp = avm_dir / f"gt/pos05_cam{cam}.png"
        lq = np.asarray(Image.open(lp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
        gt = np.asarray(Image.open(gp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
        pr = infer_1to1(net_avm, lq, device)
        psnrs.append(bench.psnr_f32(pr, gt))
        ssims.append(bench.ssim_gray(pr, gt))
        yin = bench.to_y(lq)
        ch_darks.append(bench.chroma_hf(pr, yin < 30.0))
        hp_p = (bench.to_y(pr) - cv2.GaussianBlur(bench.to_y(pr), (5, 5), 1.2)).ravel()
        hp_g = (bench.to_y(gt) - cv2.GaussianBlur(bench.to_y(gt), (5, 5), 1.2)).ravel()
        hp_p, hp_g = hp_p - hp_p.mean(), hp_g - hp_g.mean()
        nccs.append(float(np.dot(hp_p, hp_g) / (np.linalg.norm(hp_p) * np.linalg.norm(hp_g) + 1e-8)))
    return {
        "psnr": round(float(np.mean(psnrs)), 3),
        "ssim": round(float(np.mean(ssims)), 4),
        "hp_ncc": round(float(np.mean(nccs)), 4),
        "dark30_chroma": round(float(np.mean(ch_darks)), 3),
    }


def make_1to1_crop_strip(scene: str, box: tuple, steps_avail: list, out_p: Path):
    """Save TRUE 1:1 native-pixel (NO downscaling!) side-by-side crop strip for honest visual inspection."""
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    cols = [("input", "Input (1:1)"), ("stage4", "V1 Stage4 (1:1)")]
    for st in steps_avail:
        cols.append((f"step{st}", f"V1+Step{st} (1:1)"))

    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    gap = 8
    hdr = 32
    canvas = Image.new("RGB", (len(cols) * cw + (len(cols) - 1) * gap, ch + hdr), (16, 20, 24))
    draw = ImageDraw.Draw(canvas)

    for i, (k, title) in enumerate(cols):
        if k in ("input", "stage4"):
            im = Image.open(V2_FRAMES_REF / scene / f"{k}.png").convert("RGB")
        else:
            im = Image.open(OUT_ROOT / "frames" / scene / f"{k}.png").convert("RGB")
        crop = im.crop(box)
        ox = i * (cw + gap)
        draw.text((ox + 6, 7), f"{scene[:12]} | {title}", font=font, fill=(240, 246, 252))
        canvas.paste(crop, (ox, hdr))

    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    net_avm, ck_avm = load_slim(args.step, "avm_sa8255", device)
    net_lij, ck_lij = load_slim(args.step, "lijing", device)

    avm_onnx = next((EXP_ROOT / f"step{args.step}_avm_sa8255").glob("*.onnx"))
    lij_onnx = next((EXP_ROOT / f"step{args.step}_lijing").glob("*.onnx"))

    avm_scenes = [
        "000010_1796801471584",
        "000165_1796801790726",
        "000144_1796801747422",
        "000162_1796801784557",
        "000181_1796801823692",
        "000224_1796801912158",
        "000130_1796810556847",
        "pos05_cam0",
        "pos05_cam1",
        "pos05_cam2",
        "pos05_cam3",
        "lamp",
        "day",
    ]
    lij_scenes = [
        "office_02__pos01_20261212_194653_v0",
        "office_02__pos01_20261212_194653_v1",
        "extreme0",
        "extreme1",
        "extreme2",
        "extreme3",
        "mid0",
        "mid3",
        "pos04_20261212_190612_v0",
        "pos04_20261212_190612_v1",
        "pos10_20261212_192724_v0",
    ]

    for sc in avm_scenes:
        inp_p = V2_FRAMES_REF / sc / "input.png"
        if inp_p.is_file():
            inp = np.asarray(Image.open(inp_p).convert("RGB"))
            pr = infer_1to1(net_avm, inp, device)
            od = OUT_ROOT / "frames" / sc
            od.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pr).save(od / f"step{args.step}.png")

    for sc in lij_scenes:
        inp_p = V2_FRAMES_REF / sc / "input.png"
        if inp_p.is_file():
            inp = np.asarray(Image.open(inp_p).convert("RGB"))
            pr = infer_1to1(net_lij, inp, device)
            od = OUT_ROOT / "frames" / sc
            od.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pr).save(od / f"step{args.step}.png")

    # Key ROI boxes for quantitative + 1:1 native-pixel visual audit
    rois = {
        "ET_000010_floor": ("000010_1796801471584", (180, 340, 780, 560)),
        "ET_000165_floor": ("000165_1796801790726", (160, 440, 820, 680)),
        "Lijing_office02_shadow": ("office_02__pos01_20261212_194653_v0", (60, 220, 620, 520)),
        "Lijing_extreme0_room": ("extreme0", (120, 180, 780, 490)),
        "Lijing_extreme3_slats": ("extreme3", (88, 230, 650, 470)),
    }

    roi_metrics = {}
    for rname, (sc, box) in rois.items():
        inp = np.asarray(Image.open(V2_FRAMES_REF / sc / "input.png").convert("RGB"))
        v1 = np.asarray(Image.open(V2_FRAMES_REF / sc / "stage4.png").convert("RGB"))
        st = np.asarray(Image.open(OUT_ROOT / "frames" / sc / f"step{args.step}.png").convert("RGB"))
        roi_metrics[rname] = {
            "v1_stage4": analyze_dark_1to1_and_hist(v1, inp, box),
            f"step{args.step}": analyze_dark_1to1_and_hist(st, inp, box),
        }

    # Lamp 255 core & daytime identity safety check
    lamp_in = np.asarray(Image.open(V2_FRAMES_REF / "lamp/input.png").convert("RGB"))
    lamp_pr = np.asarray(Image.open(OUT_ROOT / "frames/lamp" / f"step{args.step}.png").convert("RGB"))
    core_m = lamp_in.min(axis=-1) >= 250
    lamp_min_ch = int(lamp_pr[core_m].min()) if core_m.any() else 255

    day_in = np.asarray(Image.open(V2_FRAMES_REF / "day/input.png").convert("RGB"))
    day_pr = np.asarray(Image.open(OUT_ROOT / "frames/day" / f"step{args.step}.png").convert("RGB"))
    day_psnr = round(bench.psnr_f32(day_pr, day_in), 2)
    day_y = round(float(bench.to_y(day_pr).mean()), 2)

    steps_avail = [s for s in (1, 2, 3, 4) if (OUT_ROOT / "frames/000010_1796801471584" / f"step{s}.png").is_file()]
    make_1to1_crop_strip("000010_1796801471584", (220, 340, 620, 560), steps_avail, OUT_ROOT / "crops_1to1/et_000010_floor_1to1.png")
    make_1to1_crop_strip("000165_1796801790726", (220, 440, 620, 680), steps_avail, OUT_ROOT / "crops_1to1/et_000165_floor_1to1.png")
    make_1to1_crop_strip("office_02__pos01_20261212_194653_v0", (60, 230, 480, 520), steps_avail, OUT_ROOT / "crops_1to1/lijing_office02_shadow_1to1.png")
    make_1to1_crop_strip("extreme0", (140, 200, 560, 490), steps_avail, OUT_ROOT / "crops_1to1/lijing_extreme0_shadow_1to1.png")
    make_1to1_crop_strip("extreme3", (88, 240, 508, 480), steps_avail, OUT_ROOT / "crops_1to1/lijing_extreme3_slats_1to1.png")

    report = {
        "step": args.step,
        "slim_params": count_params(net_avm),
        "avm_slim_diff": ck_avm["slim_diff"],
        "lijing_slim_diff": ck_lij["slim_diff"],
        "onnx_avm": check_onnx(avm_onnx),
        "onnx_lijing": check_onnx(lij_onnx),
        "pos05_closed_book": eval_pos05_closed_book(net_avm, device),
        "safety": {"lamp_255_core_min": lamp_min_ch, "day_psnr": day_psnr, "day_mean_y": day_y},
        "roi_1to1_and_hist": roi_metrics,
    }
    out_json = OUT_ROOT / f"step{args.step}_eval.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
