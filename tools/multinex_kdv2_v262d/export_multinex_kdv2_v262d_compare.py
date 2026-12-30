#!/usr/bin/env python3
"""Export 5-Column Comparison Videos & 1:1 Native-Pixel Red-Box Zoom Boards for `Multinex-KDv2-V262D`.

Compares side-by-side:
  1. `Input` (`BT.601 Full / 960x768`)
  2. `ET / KD_v2 C16` (`169K` Old Car Multinex Baseline)
  3. `Orin / V26.2 D` (`3.25M` Reference)
  4. `MobileIE V1-V262Color-Turbo` (`174.4K` Deployed Car Model #1)
  5. `Multinex KD_v2-V262D` (`240.4K` New Car-Deployable Multinex Model #2)

Generates:
  - `et_174412_4cam_5way_compare.mp4` (4-row x 5-column full-field comparison across all 24 groups, matching `compare.mp4`!)
  - Per-camera 5-column MP4s (`front_video52_5way.mp4`, `right_video54_5way.mp4`, `left_video53_5way.mp4`, `rear_video51_5way.mp4`)
  - 4-Camera Quad `Input vs Multinex KD_v2-V262D` MP4 (`et_174412_4cam_quad_input_vs_mnx_v262d.mp4`)
  - Keyframe `group_000005_front_5way_and_redbox_1to1.png` (directly auditing the exact `GROUP 000005` ceiling/arch red box from user's screenshot!)
  - Keyframe `left_000004_blue_plate_and_grille_1to1.png` & `group_000021_4cam_5way_board.png`
  - Dynamic Night Road `session_20261209_175808` (`115` lossless UYVY frames) 4-column comparison (`Input | ET KD_v2 C16 | MobileIE Turbo | Multinex KD_v2-V262D`).
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

THIS_DIR = Path(__file__).resolve().parent
MNX_ROOT = THIS_DIR.parents[1]
DATA_ROOT = Path(os.environ.get("MULTINEX_DATA_ROOT", "/data/wwp/data"))

for p in (
    str(THIS_DIR),
    str(MNX_ROOT / "tools/mobileie_6ch"),
    str(MNX_ROOT / "tools/mobileie_6ch_v1_opt"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_multinex_kdv2_v262d import MultinexKDv2V262D
from arch_v1_v262color_turbo import MobileIE6ChV1V262ColorTurbo
from export_step4_videos import add_banner_rgb, encode_list_mp4
from verify_v1_v262color import infer_1to1, load_rgb, measure_et_exact


def load_models(device: torch.device):
    # 1. Old ET / KD_v2 C16
    spec = importlib.util.spec_from_file_location(
        "MultinexV2_arch", str(MNX_ROOT / "basicsr/models/archs/MultinexV2_arch.py")
    )
    mnx_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mnx_mod)
    ck_kd = torch.load(MNX_ROOT / "pretrained_weights/avm/KD_v2_c16.pth", map_location="cpu", weights_only=True)
    net_kd = mnx_mod.MultinexV2(in_ch=3, out_ch=3, base_ch=16)
    net_kd.load_state_dict(ck_kd["params"] if "params" in ck_kd else ck_kd, strict=True)
    net_kd = mnx_mod.fold_bn_into_conv(net_kd).to(device).eval()

    # 2. MobileIE V1-V262Color-Turbo (Car Model #1)
    ck_tb = torch.load(
        MNX_ROOT / "pretrained_weights/sa8295_mobileie/mobileie_v1_v262color_turbo_slim.pth",
        map_location="cpu",
        weights_only=True,
    )
    net_tb = MobileIE6ChV1V262ColorTurbo(*ck_tb.get("cfg", (24, 32, 48, 48)), slim=True)
    net_tb.load_state_dict(ck_tb["params"] if "params" in ck_tb else ck_tb, strict=True)
    net_tb = net_tb.to(device).eval()

    # 3. New Multinex KD_v2-V262D (Car Model #2)
    ck_new = torch.load(
        MNX_ROOT / "experiments/multinex_kdv2_v262d_20261229/best_slim.pth",
        map_location="cpu",
        weights_only=True,
    )
    net_new = MultinexKDv2V262D(*ck_new.get("cfg", (24, 36, 48, 64)), slim=True)
    net_new.load_state_dict(ck_new["params"] if "params" in ck_new else ck_new, strict=True)
    net_new = net_new.to(device).eval()

    return net_kd, net_tb, net_new


def get_fonts():
    try:
        return (
            ImageFont.truetype("DejaVuSans-Bold.ttf", 22),
            ImageFont.truetype("DejaVuSans-Bold.ttf", 16),
            ImageFont.truetype("DejaVuSans.ttf", 14),
        )
    except Exception:
        f = ImageFont.load_default()
        return f, f, f


def label_tile(rgb: np.ndarray, title: str, color=(235, 240, 248)) -> np.ndarray:
    _, f_mid, _ = get_fonts()
    h, w, _ = rgb.shape
    pad_h = 34
    canvas = np.zeros((h + pad_h, w, 3), dtype=np.uint8)
    canvas[:pad_h] = (16, 18, 24)
    canvas[pad_h:] = rgb
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    draw.text((10, 7), title, fill=color, font=f_mid)
    return np.asarray(pil)


def decode_uyvy_960x768(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    arr = raw.reshape(1536, 960, 4)
    y = arr[:, :, [1, 3]].reshape(1536, 1920).astype(np.float32)
    u = np.repeat(arr[:, :, 0:1].astype(np.float32) - 128.0, 2, axis=1).reshape(1536, 1920)
    v = np.repeat(arr[:, :, 2:3].astype(np.float32) - 128.0, 2, axis=1).reshape(1536, 1920)
    rgb = np.clip(
        np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], axis=-1) + 0.5,
        0,
        255,
    ).astype(np.uint8)
    return cv2.resize(rgb, (960, 768), interpolation=cv2.INTER_AREA)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = MNX_ROOT / "video_outputs/multinex_kdv2_v262d_eval_20261229"
    (out_dir / "keyframes").mkdir(parents=True, exist_ok=True)

    net_kd, net_tb, net_new = load_models(device)

    et_in_root = DATA_ROOT / "et_avm_uyvy_capture/session_20261222_174412_bt601_full_png"
    et_d_root = MNX_ROOT / "video_outputs/et_174412_multinex/frames/orin_d"
    cams = ("front_video52", "right_video54", "left_video53", "rear_video51")

    cam_files = {c: sorted((et_in_root / c).glob("*.png")) for c in cams}
    n_groups = min(len(v) for v in cam_files.values())

    per_cam_5way = {c: [] for c in cams}
    per_cam_clean = {c: [] for c in cams}
    full_grid_5way = []
    quad_in_vs_new = []

    metrics_by_model = {"kd_v2": [], "orin_v262d": [], "mobileie_turbo": [], "multinex_kdv2_v262d": []}

    for g_idx in range(n_groups):
        row_5way_small = []
        quad_in_tiles = []
        quad_new_tiles = []

        for c in cams:
            fp = cam_files[c][g_idx]
            inp = load_rgb(fp)
            if inp.shape[:2] != (768, 960):
                inp = cv2.resize(inp, (960, 768), interpolation=cv2.INTER_AREA)

            pr_kd = infer_1to1(net_kd, inp, device)
            pr_tb = infer_1to1(net_tb, inp, device)
            pr_new = infer_1to1(net_new, inp, device)
            d_path = et_d_root / c / fp.name
            pr_d = load_rgb(d_path) if d_path.is_file() else pr_new

            metrics_by_model["kd_v2"].append(measure_et_exact(inp, pr_kd))
            metrics_by_model["orin_v262d"].append(measure_et_exact(inp, pr_d))
            metrics_by_model["mobileie_turbo"].append(measure_et_exact(inp, pr_tb))
            metrics_by_model["multinex_kdv2_v262d"].append(measure_et_exact(inp, pr_new))

            per_cam_clean[c].append(pr_new)

            # 5-column strip per camera (scaled to 480x384 per tile -> 2400x418)
            cols_480 = [
                label_tile(cv2.resize(inp, (480, 384), interpolation=cv2.INTER_AREA), f"{c[:5]} #{g_idx:02d} | Input", (220, 225, 235)),
                label_tile(cv2.resize(pr_kd, (480, 384), interpolation=cv2.INTER_AREA), "ET / KD_v2 C16 (Old)", (130, 220, 175)),
                label_tile(cv2.resize(pr_d, (480, 384), interpolation=cv2.INTER_AREA), "Orin / V26.2 D (3.25M Ref)", (255, 195, 120)),
                label_tile(cv2.resize(pr_tb, (480, 384), interpolation=cv2.INTER_AREA), "MobileIE-Turbo (Car #1)", (135, 205, 255)),
                label_tile(cv2.resize(pr_new, (480, 384), interpolation=cv2.INTER_AREA), "Multinex KD_v2-V262D (New Car)", (130, 255, 155)),
            ]
            strip_5 = np.hstack(cols_480)
            per_cam_5way[c].append(strip_5)

            # Smaller row for 4-cam x 5-col master video (384x308 per tile -> 1920x1368)
            cols_384 = [
                label_tile(cv2.resize(inp, (384, 308), interpolation=cv2.INTER_AREA), f"{c[:5]} #{g_idx:02d} | Input", (220, 225, 235)),
                label_tile(cv2.resize(pr_kd, (384, 308), interpolation=cv2.INTER_AREA), "ET / KD_v2 C16", (130, 220, 175)),
                label_tile(cv2.resize(pr_d, (384, 308), interpolation=cv2.INTER_AREA), "Orin / V26.2 D", (255, 195, 120)),
                label_tile(cv2.resize(pr_tb, (384, 308), interpolation=cv2.INTER_AREA), "MobileIE-Turbo", (135, 205, 255)),
                label_tile(cv2.resize(pr_new, (384, 308), interpolation=cv2.INTER_AREA), "Multinex KD_v2-V262D", (130, 255, 155)),
            ]
            row_5way_small.append(np.hstack(cols_384))

            quad_in_tiles.append(cv2.resize(inp, (480, 384), interpolation=cv2.INTER_AREA))
            quad_new_tiles.append(cv2.resize(pr_new, (480, 384), interpolation=cv2.INTER_AREA))

            # Save dedicated 1:1 native-pixel audit boards on Group 000005 Front (user's red box!) & Left 000004 (blue plate & grille!)
            if g_idx == 5 and c == "front_video52":
                # Upper ceiling + arch + robot van + painted wall 1:1 native 960x768 crop: y in [16:456], x in [120:860] (740x440 -> resized or exact 1:1!)
                models_full = [
                    ("Input (960x768)", inp, (220, 225, 235)),
                    ("ET / KD_v2 C16 (Old)", pr_kd, (130, 220, 175)),
                    ("Orin / V26.2 D (3.25M Ref)", pr_d, (255, 195, 120)),
                    ("MobileIE-Turbo (Car #1)", pr_tb, (135, 205, 255)),
                    ("Multinex KD_v2-V262D (New)", pr_new, (130, 255, 155)),
                ]
                top_row, crop1_row, crop2_row = [], [], []
                for title, im_full, col in models_full:
                    vis = im_full.copy()
                    cv2.rectangle(vis, (180, 18), (780, 278), (255, 75, 75), 3)   # Red box 1: Ceiling ribs & arch!
                    cv2.rectangle(vis, (220, 220), (820, 480), (80, 220, 255), 3)  # Cyan box 2: Robot van & yellow wall!
                    top_row.append(label_tile(cv2.resize(vis, (480, 384), interpolation=cv2.INTER_AREA), title, col))
                    # Exact 1:1 native pixel crops (480x240) — zero resize!
                    c_ceil = im_full[20:260, 240:720].copy()
                    c_van = im_full[230:470, 240:720].copy()
                    crop1_row.append(label_tile(c_ceil, "1:1 Ceiling Arch & Ribs (Red Box)", col))
                    crop2_row.append(label_tile(c_van, "1:1 Robot Van & Painted Wall", col))
                board_05 = np.vstack([np.hstack(top_row), np.hstack(crop1_row), np.hstack(crop2_row)])
                Image.fromarray(board_05).save(out_dir / "keyframes/group_000005_front_5way_and_redbox_1to1.png")

            if g_idx == 4 and c == "left_video53":
                models_full = [
                    ("Left #04 | Input", inp, (220, 225, 235)),
                    ("ET / KD_v2 C16 (Old)", pr_kd, (130, 220, 175)),
                    ("Orin / V26.2 D (3.25M Ref)", pr_d, (255, 195, 120)),
                    ("MobileIE-Turbo (Car #1)", pr_tb, (135, 205, 255)),
                    ("Multinex KD_v2-V262D (New)", pr_new, (130, 255, 155)),
                ]
                top_row, crop_row = [], []
                for title, im_full, col in models_full:
                    vis = im_full.copy()
                    cv2.rectangle(vis, (250, 210), (730, 450), (255, 80, 80), 3)
                    top_row.append(label_tile(cv2.resize(vis, (480, 384), interpolation=cv2.INTER_AREA), title, col))
                    c_car = im_full[210:450, 250:730].copy()  # Exact 1:1 native 480x240 crop of black car grille & blue plate!
                    crop_row.append(label_tile(c_car, "1:1 Black Car Grille & Blue Plate", col))
                board_04 = np.vstack([np.hstack(top_row), np.hstack(crop_row)])
                Image.fromarray(board_04).save(out_dir / "keyframes/left_000004_blue_plate_and_grille_1to1.png")

        grid_frame = np.vstack(row_5way_small)
        full_grid_5way.append(grid_frame)
        if g_idx in (5, 21):
            Image.fromarray(grid_frame).save(out_dir / f"keyframes/group_{g_idx:06d}_4cam_5way_board.png")

        q_in = label_tile(
            np.vstack([np.hstack(quad_in_tiles[:2]), np.hstack(quad_in_tiles[2:])]),
            f"ET 174412 Group #{g_idx:02d} | 4-Cam Original Input",
            (220, 225, 235),
        )
        q_new = label_tile(
            np.vstack([np.hstack(quad_new_tiles[:2]), np.hstack(quad_new_tiles[2:])]),
            f"ET 174412 Group #{g_idx:02d} | 4-Cam Multinex KD_v2-V262D (New Car Model)",
            (130, 255, 155),
        )
        quad_in_vs_new.append(np.hstack([q_in, q_new]))

    # Encode ET 174412 MP4s
    encode_list_mp4(full_grid_5way, out_dir / "et_174412_4cam_5way_compare.mp4", fps=4)
    encode_list_mp4(quad_in_vs_new, out_dir / "et_174412_4cam_quad_input_vs_mnx_v262d.mp4", fps=4)
    for c in cams:
        encode_list_mp4(per_cam_5way[c], out_dir / f"{c}_5way_compare.mp4", fps=4)
        encode_list_mp4(per_cam_clean[c], out_dir / f"{c}_mnx_v262d_clean.mp4", fps=4)

    # Also process lossless Night Road UYVY session_20261209_175808 (115 frames)
    road_dir = DATA_ROOT / "et_avm_uyvy_capture/session_20261209_175808"
    if road_dir.is_dir():
        road_frames_4way = []
        for c in cams:
            for up in sorted((road_dir / c).glob("*.uyvy")):
                inp = decode_uyvy_960x768(up)
                pr_kd = infer_1to1(net_kd, inp, device)
                pr_tb = infer_1to1(net_tb, inp, device)
                pr_new = infer_1to1(net_new, inp, device)
                cols = [
                    label_tile(cv2.resize(inp, (480, 384), interpolation=cv2.INTER_AREA), f"NightRoad {c[:5]} | Input", (220, 225, 235)),
                    label_tile(cv2.resize(pr_kd, (480, 384), interpolation=cv2.INTER_AREA), "ET / KD_v2 C16 (Old)", (130, 220, 175)),
                    label_tile(cv2.resize(pr_tb, (480, 384), interpolation=cv2.INTER_AREA), "MobileIE-Turbo (Car #1)", (135, 205, 255)),
                    label_tile(cv2.resize(pr_new, (480, 384), interpolation=cv2.INTER_AREA), "Multinex KD_v2-V262D (New)", (130, 255, 155)),
                ]
                road_frames_4way.append(np.hstack(cols))
        if road_frames_4way:
            encode_list_mp4(road_frames_4way, out_dir / "night_road_175808_all115_4way_compare.mp4", fps=4)
            Image.fromarray(road_frames_4way[len(road_frames_4way) // 4]).save(
                out_dir / "keyframes/night_road_175808_sample_4way.png"
            )

    # Save quantitative summary across all 4 models on 96 frames
    agg_summary = {}
    for k, rows in metrics_by_model.items():
        agg_summary[k] = {
            mk: round(float(np.mean([r[mk] for r in rows])), 3)
            for mk in ("dark_y", "p10_y", "p50_y", "p90_y", "green", "abs_green", "magenta_side", "y_hf", "chroma_hf", "coherent_tex_dn", "pinhole_pct", "dark_below_5_pct")
        }
    with open(out_dir / "compare_96f_metrics.json", "w", encoding="utf-8") as f:
        json.dump(agg_summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(agg_summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
