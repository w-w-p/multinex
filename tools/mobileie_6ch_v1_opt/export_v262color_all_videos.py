#!/usr/bin/env python3
"""Batch Video Exporter for Current SA8295P Deployed Models (`MobileIE V1-V262Color-Turbo` & `HQ`) Across All Datasets.

Processes all ET vehicle & Lijing lab video datasets:
  1. `01_et_green_garage_20261222_174412` (4 cams x 24f = 96f, green-charger garage + blue CN license plate)
  2. `02_et_garage_dynamic_driving_261130` (4 cams x 168f = 672f @ 10 FPS, extreme-dark Y~5.7 DN underground driving)
  3. `03_et_session_20261209_153049` (4 cams, 60 UYVY frames decoded in exact BT.601 Full-Range + 2x2 area average)
  4. `04_et_night_road_20261209_175808` (4 cams, 115 UYVY frames @ 3 FPS, nighttime road driving with headlights)
  5. `05_lijing_extreme_dark_20261219_192f` (4 cams x 192f = 768f @ 30 FPS, extreme-dark lights-off lab)
  6. `06_lijing_ambient_lab_20261218_450f` (4 cams x 450f = 1800f @ 30 FPS, 15s full lab sequence)

Outputs per dataset into `video_outputs/v262color_turbo_dataset_videos_20261228/`:
  - Synchronized 4-Camera Quad Grid MP4 (`Left 2x2: Original Input` vs `Right 2x2: Current Car Model V1-V262Color-Turbo`)
  - Synchronized 4-Camera 3-Way Quad Grid MP4 (`Input` | `V1-V262Color (HQ)` | `V1-V262Color-Turbo (Car 11FPS)`)
  - Per-camera 4-Column Comparison MP4s (`Input` | `V1+Step4` | `V1-V262Color HQ` | `V1-V262Color-Turbo`)
  - Per-camera clean `V1-V262Color-Turbo` MP4s
  - High-resolution Keyframe PNGs & `summary_metrics.json` + `README.md`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
DATA = Path("/data/wwp/data")
OUT_BASE = ROOT / "video_outputs/v262color_turbo_dataset_videos_20261228"

for p in (str(THIS_DIR), str(ROOT / "tools/mobileie_6ch")):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_mobileie_6ch_v1_opt import MobileIE6ChV1OptSlim
from arch_v1_v262color import MobileIE6ChV1V262ColorSlim
from arch_v1_v262color_turbo import MobileIE6ChV1V262ColorTurbo
from export_step4_videos import FFmpegWriter, add_banner_rgb, decode_lijing_yuyv_frame_960x540, encode_list_mp4


def load_all_models(device: torch.device):
    # 1. Previous baseline V1+Step4 (AVM)
    s4_p = ROOT / "experiments/mobileie_6ch_v1_opt_20261222/step4_avm_sa8255/best_slim.pth"
    ck4 = torch.load(s4_p, map_location="cpu", weights_only=True)
    net_s4 = MobileIE6ChV1OptSlim(*ck4["cfg"]).to(device).eval()
    net_s4.load_state_dict(ck4["params"], strict=True)

    # 2. V1-V262Color HQ (151.7K slimmed)
    hq_p = ROOT / "pretrained_weights/sa8295_mobileie/mobileie_v1_v262color_slim.pth"
    if not hq_p.is_file():
        hq_p = ROOT / "experiments/mobileie_6ch_v1_opt_20261222/step5_v262color_avm_sa8255/best_slim.pth"
    ck_hq = torch.load(hq_p, map_location="cpu", weights_only=True)
    net_hq = MobileIE6ChV1V262ColorSlim(*ck_hq["cfg"]).to(device).eval()
    net_hq.load_state_dict(ck_hq["params"], strict=True)

    # 3. Current SA8295P Car-Deployed High-FPS Model: V1-V262Color-Turbo (174.4K slimmed, 107 QNN nodes)
    tb_p = ROOT / "pretrained_weights/sa8295_mobileie/mobileie_v1_v262color_turbo_slim.pth"
    if not tb_p.is_file():
        tb_p = ROOT / "experiments/mobileie_6ch_v1_opt_20261222/step6_v262color_fast_sa8295/best_slim.pth"
    ck_tb = torch.load(tb_p, map_location="cpu", weights_only=True)
    net_tb = MobileIE6ChV1V262ColorTurbo(*ck_tb["cfg"], slim=True).to(device).eval()
    net_tb.load_state_dict(ck_tb["params"], strict=True)

    return net_s4, net_hq, net_tb


@torch.inference_mode()
def infer_batch_fp32(net: nn.Module, frames_rgb_u8: list[np.ndarray], device: torch.device, batch_size: int = 4) -> list[np.ndarray]:
    if not frames_rgb_u8:
        return []
    h, w = frames_rgb_u8[0].shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    outs = []
    for i in range(0, len(frames_rgb_u8), batch_size):
        chunk = frames_rgb_u8[i : i + batch_size]
        chunk_p = [cv2.copyMakeBorder(im, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) for im in chunk] if (ph or pw) else chunk
        arr = np.stack(chunk_p, axis=0).astype(np.float32) / 255.0
        t = torch.from_numpy(arr.transpose(0, 3, 1, 2)).to(device, non_blocking=True)
        pr = net(t)
        pr_np = (pr[:, :, :h, :w].float().clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        outs.extend([pr_np[j] for j in range(pr_np.shape[0])])
    return outs


def decode_et_uyvy_bt601_full_960x768(uyvy_path: str) -> np.ndarray:
    """Exact BT.601 Full-Range UYVY (1920x1536) -> RGB -> 2x2 INTER_AREA 960x768 (matches SA8295P car App!)."""
    uyvy = np.fromfile(uyvy_path, dtype=np.uint8).reshape(1536, 1920, 2)
    y = uyvy[:, :, 1].astype(np.float32)
    u = np.repeat(uyvy[:, 0::2, 0].astype(np.float32) - 128.0, 2, axis=1)
    v = np.repeat(uyvy[:, 1::2, 0].astype(np.float32) - 128.0, 2, axis=1)
    rgb = np.stack((y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u), axis=-1)
    rgb_u8 = np.clip(rgb + 0.5, 0.0, 255.0).astype(np.uint8)
    return cv2.resize(rgb_u8, (960, 768), interpolation=cv2.INTER_AREA)


def make_4col_scaled(inp: np.ndarray, s4: np.ndarray, hq: np.ndarray, tb: np.ndarray, tag: str, tile_w: int = 480) -> np.ndarray:
    h, w = inp.shape[:2]
    tile_h = int(round(tile_w * h / w))
    tile_h -= tile_h % 2

    def _tile(im, label, col):
        rs = cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        return add_banner_rgb(rs, label, bar_h=32, color=col)

    c0 = _tile(inp, f"{tag} | Input", (225, 230, 235))
    c1 = _tile(s4, "V1+Step4 (Old Baseline)", (255, 195, 105))
    c2 = _tile(hq, "V1-V262Color (HQ 151.7K)", (135, 210, 255))
    c3 = _tile(tb, "V1-V262Color-Turbo (Car 11FPS)", (115, 245, 145))
    return np.concatenate([c0, c1, c2, c3], axis=1)


def make_2col_full(inp: np.ndarray, tb: np.ndarray, tag: str) -> np.ndarray:
    c0 = add_banner_rgb(inp, f"{tag} | Original Input", bar_h=36, color=(225, 230, 235))
    c1 = add_banner_rgb(tb, "MobileIE V1-V262Color-Turbo (SA8295P Car Deployed 174.4K)", bar_h=36, color=(115, 245, 145))
    return np.concatenate([c0, c1], axis=1)


def quick_seq_metrics(inps: list[np.ndarray], preds: list[np.ndarray]) -> dict:
    ys_in, ys_pr, greens = [], [], []
    for x, p in zip(inps, preds):
        xf, pf = x.astype(np.float32), p.astype(np.float32)
        yx = 0.299 * xf[..., 0] + 0.587 * xf[..., 1] + 0.114 * xf[..., 2]
        yp = 0.299 * pf[..., 0] + 0.587 * pf[..., 1] + 0.114 * pf[..., 2]
        ys_in.append(float(yx.mean()))
        ys_pr.append(float(yp.mean()))
        sel = yx <= 35.0
        if sel.any():
            g_exc = pf[..., 1][sel] - 0.5 * (pf[..., 0][sel] + pf[..., 2][sel])
            greens.append(float(g_exc.mean()))
    return {
        "frames": len(inps),
        "input_mean_y": round(float(np.mean(ys_in)), 2),
        "output_mean_y": round(float(np.mean(ys_pr)), 2),
        "dark35_green_dn": round(float(np.mean(greens)), 2) if greens else 0.0,
    }


def build_4cam_quad_video(
    cam_order: list[str],
    cam_inps: dict[str, list[np.ndarray]],
    cam_hq: dict[str, list[np.ndarray]],
    cam_tb: dict[str, list[np.ndarray]],
    out_2way_mp4: Path,
    out_3way_mp4: Path,
    title_prefix: str,
    fps: float,
    tile_wh: tuple[int, int] = (480, 384),
    keyframe_out: Path | None = None,
):
    tw, th = tile_wh
    n_min = min(len(cam_inps[c]) for c in cam_order if c in cam_inps and len(cam_inps[c]) > 0)
    if n_min == 0:
        return
    w2 = FFmpegWriter(out_2way_mp4, tw * 4, th * 2 + 36, fps=fps, crf=16)
    tw3, th3 = 320, int(round(320 * th / tw))
    th3 -= th3 % 2
    w3 = FFmpegWriter(out_3way_mp4, tw3 * 6, th3 * 2 + 34, fps=fps, crf=16)

    kf_idx = n_min // 2
    for i in range(n_min):
        t_in, t_tb = [], []
        t3_in, t3_hq, t3_tb = [], [], []
        for c in cam_order:
            short = c.split("_")[0]
            im_i = cam_inps[c][i]
            im_h = cam_hq[c][i]
            im_t = cam_tb[c][i]

            ri = cv2.resize(im_i, (tw, th), interpolation=cv2.INTER_AREA)
            rt = cv2.resize(im_t, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.putText(ri, short, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2, cv2.LINE_AA)
            cv2.putText(rt, short, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (115, 245, 145), 2, cv2.LINE_AA)
            t_in.append(ri)
            t_tb.append(rt)

            r3i = cv2.resize(im_i, (tw3, th3), interpolation=cv2.INTER_AREA)
            r3h = cv2.resize(im_h, (tw3, th3), interpolation=cv2.INTER_AREA)
            r3t = cv2.resize(im_t, (tw3, th3), interpolation=cv2.INTER_AREA)
            cv2.putText(r3i, short, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 2, cv2.LINE_AA)
            cv2.putText(r3h, short, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (135, 210, 255), 2, cv2.LINE_AA)
            cv2.putText(r3t, short, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (115, 245, 145), 2, cv2.LINE_AA)
            t3_in.append(r3i)
            t3_hq.append(r3h)
            t3_tb.append(r3t)

        qi = add_banner_rgb(np.vstack([np.hstack(t_in[:2]), np.hstack(t_in[2:])]), f"{title_prefix} f{i:03d} | 4-Cam Original Input")
        qt = add_banner_rgb(
            np.vstack([np.hstack(t_tb[:2]), np.hstack(t_tb[2:])]),
            f"{title_prefix} f{i:03d} | 4-Cam V1-V262Color-Turbo (SA8295P 11FPS)",
            color=(115, 245, 145),
        )
        frame2 = np.hstack([qi, qt])
        w2.write(frame2)

        q3i = add_banner_rgb(np.vstack([np.hstack(t3_in[:2]), np.hstack(t3_in[2:])]), f"{title_prefix} f{i:03d} | Input", bar_h=34)
        q3h = add_banner_rgb(
            np.vstack([np.hstack(t3_hq[:2]), np.hstack(t3_hq[2:])]),
            "V1-V262Color (HQ 151.7K)",
            bar_h=34,
            color=(135, 210, 255),
        )
        q3t = add_banner_rgb(
            np.vstack([np.hstack(t3_tb[:2]), np.hstack(t3_tb[2:])]),
            "V1-V262Color-Turbo (Car 11FPS 174.4K)",
            bar_h=34,
            color=(115, 245, 145),
        )
        frame3 = np.hstack([q3i, q3h, q3t])
        w3.write(frame3)

        if keyframe_out is not None and i == kf_idx:
            keyframe_out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame2).save(keyframe_out)

    w2.close()
    w3.close()


def run_et_datasets(device: torch.device) -> dict:
    t0 = time.time()
    net_s4, net_hq, net_tb = load_all_models(device)
    report = {}

    # --- 1. ET Green Charger Floodlit Garage (session_20261222_174412: 4 cams x 24f = 96f) ---
    d1 = DATA / "et_avm_uyvy_capture/session_20261222_174412_bt601_full_png"
    o1 = OUT_BASE / "01_et_green_garage_20261222_174412"
    (o1 / "keyframes").mkdir(parents=True, exist_ok=True)
    cams_174412 = ["front_video52", "right_video54", "left_video53", "rear_video51"]
    c_in, c_hq, c_tb, s1_stat = {}, {}, {}, {}
    for cam in cams_174412:
        files = sorted(glob.glob(str(d1 / cam / "*.png")))
        if not files:
            continue
        def _load_960x768(fp: str) -> np.ndarray:
            arr = np.asarray(Image.open(fp).convert("RGB"))
            if arr.shape[0] != 768 or arr.shape[1] != 960:
                arr = cv2.resize(arr, (960, 768), interpolation=cv2.INTER_AREA)
            return arr

        inps = [_load_960x768(fp) for fp in files]
        s4s = infer_batch_fp32(net_s4, inps, device)
        hqs = infer_batch_fp32(net_hq, inps, device)
        tbs = infer_batch_fp32(net_tb, inps, device)
        cmp4 = [make_4col_scaled(i, s, h, t, f"174412/{cam[:5]}/f{k:02d}") for k, (i, s, h, t) in enumerate(zip(inps, s4s, hqs, tbs))]
        cmp2 = [make_2col_full(i, t, f"174412/{cam}/{Path(fp).stem}") for fp, i, t in zip(files, inps, tbs)]
        encode_list_mp4(cmp4, o1 / f"{cam}_compare4.mp4", fps=4.0)
        encode_list_mp4(cmp2, o1 / f"{cam}_input_vs_turbo.mp4", fps=4.0)
        encode_list_mp4(tbs, o1 / f"{cam}_turbo_clean.mp4", fps=4.0)
        kf = 4 if "left" in cam else min(20, len(cmp4) - 1)
        Image.fromarray(cmp4[kf]).save(o1 / "keyframes" / f"{cam}_f{kf:02d}_compare4.png")
        c_in[cam], c_hq[cam], c_tb[cam] = inps, hqs, tbs
        s1_stat[cam] = {"hq": quick_seq_metrics(inps, hqs), "turbo": quick_seq_metrics(inps, tbs)}
    build_4cam_quad_video(
        cams_174412,
        c_in,
        c_hq,
        c_tb,
        o1 / "et_174412_4cam_quad_input_vs_turbo.mp4",
        o1 / "et_174412_4cam_quad_3way_hq_vs_turbo.mp4",
        "ET 174412 Green-Garage",
        fps=4.0,
        keyframe_out=o1 / "keyframes" / "et_174412_4cam_quad_mid.png",
    )
    report["01_et_green_garage_20261222_174412"] = s1_stat
    print("[ET 1/4] Finished session_20261222_174412 (96f)", flush=True)

    # --- 2. ET Dynamic Underground Garage Driving (captured_avm_data_261130: 4 cams x 168f @ 10 FPS) ---
    d2 = DATA / "captured_avm_data_261130"
    o2 = OUT_BASE / "02_et_garage_dynamic_driving_261130"
    (o2 / "keyframes").mkdir(parents=True, exist_ok=True)
    sides = ["front", "right", "left", "back"]
    c_in, c_hq, c_tb, s2_stat = {}, {}, {}, {}
    for side in sides:
        files = sorted(glob.glob(str(d2 / side / "*.jpg")))
        if not files:
            continue
        def _load_960x768(fp: str) -> np.ndarray:
            arr = np.asarray(Image.open(fp).convert("RGB"))
            if arr.shape[0] != 768 or arr.shape[1] != 960:
                arr = cv2.resize(arr, (960, 768), interpolation=cv2.INTER_AREA)
            return arr

        inps = [_load_960x768(fp) for fp in files]
        s4s = infer_batch_fp32(net_s4, inps, device)
        hqs = infer_batch_fp32(net_hq, inps, device)
        tbs = infer_batch_fp32(net_tb, inps, device)
        cmp4 = [make_4col_scaled(i, s, h, t, f"GarageDrive/{side}/f{k:03d}") for k, (i, s, h, t) in enumerate(zip(inps, s4s, hqs, tbs))]
        cmp2 = [make_2col_full(i, t, f"GarageDrive/{side}/f{k:03d}") for k, (i, t) in enumerate(zip(inps, tbs))]
        encode_list_mp4(cmp4, o2 / f"garage_{side}_compare4.mp4", fps=10.0)
        encode_list_mp4(cmp2, o2 / f"garage_{side}_input_vs_turbo.mp4", fps=10.0)
        encode_list_mp4(tbs, o2 / f"garage_{side}_turbo_clean.mp4", fps=10.0)
        Image.fromarray(cmp4[len(cmp4) // 2]).save(o2 / "keyframes" / f"garage_{side}_mid_compare4.png")
        c_in[side], c_hq[side], c_tb[side] = inps, hqs, tbs
        s2_stat[side] = {"hq": quick_seq_metrics(inps, hqs), "turbo": quick_seq_metrics(inps, tbs)}
    build_4cam_quad_video(
        sides,
        c_in,
        c_hq,
        c_tb,
        o2 / "garage_261130_4cam_quad_input_vs_turbo.mp4",
        o2 / "garage_261130_4cam_quad_3way_hq_vs_turbo.mp4",
        "ET Garage Dynamic Driving",
        fps=10.0,
        keyframe_out=o2 / "keyframes" / "garage_261130_4cam_quad_mid.png",
    )
    report["02_et_garage_dynamic_driving_261130"] = s2_stat
    print("[ET 2/4] Finished captured_avm_data_261130 (672f @ 10 FPS)", flush=True)

    # --- 3. ET session_20261209_153049 (60 UYVY frames, exact BT.601 Full-Range) ---
    d3 = DATA / "et_avm_uyvy_capture/session_20261209_153049"
    o3 = OUT_BASE / "03_et_session_20261209_153049"
    (o3 / "keyframes").mkdir(parents=True, exist_ok=True)
    all_cmp4, s3_stat = [], {}
    for cam in cams_174412:
        files = sorted(glob.glob(str(d3 / cam / "*.uyvy")))
        if not files:
            continue
        inps = [decode_et_uyvy_bt601_full_960x768(fp) for fp in files]
        s4s = infer_batch_fp32(net_s4, inps, device)
        hqs = infer_batch_fp32(net_hq, inps, device)
        tbs = infer_batch_fp32(net_tb, inps, device)
        cmp4 = [make_4col_scaled(i, s, h, t, f"153049/{cam[:5]}/{Path(fp).stem.split('_')[0]}") for fp, i, s, h, t in zip(files, inps, s4s, hqs, tbs)]
        encode_list_mp4(cmp4, o3 / f"{cam}_compare4.mp4", fps=2.0)
        encode_list_mp4(tbs, o3 / f"{cam}_turbo_clean.mp4", fps=2.0)
        Image.fromarray(cmp4[len(cmp4) // 2]).save(o3 / "keyframes" / f"{cam}_mid_compare4.png")
        all_cmp4.extend(cmp4)
        s3_stat[cam] = {"hq": quick_seq_metrics(inps, hqs), "turbo": quick_seq_metrics(inps, tbs)}
    encode_list_mp4(all_cmp4, o3 / "session_20261209_153049_all60_compare4.mp4", fps=2.0)
    report["03_et_session_20261209_153049"] = s3_stat
    print("[ET 3/4] Finished session_20261209_153049 (60f)", flush=True)

    # --- 4. ET Night Road Dynamic Driving (session_20261209_175808: 115 UYVY frames @ 3 FPS) ---
    d4 = DATA / "et_avm_uyvy_capture/session_20261209_175808"
    o4 = OUT_BASE / "04_et_night_road_20261209_175808"
    (o4 / "keyframes").mkdir(parents=True, exist_ok=True)
    all_n_cmp4, s4_stat = [], {}
    for cam in cams_174412:
        files = sorted(glob.glob(str(d4 / cam / "*.uyvy")))
        if not files:
            continue
        inps = [decode_et_uyvy_bt601_full_960x768(fp) for fp in files]
        s4s = infer_batch_fp32(net_s4, inps, device)
        hqs = infer_batch_fp32(net_hq, inps, device)
        tbs = infer_batch_fp32(net_tb, inps, device)
        cmp4 = [make_4col_scaled(i, s, h, t, f"Night175808/{cam[:5]}/{Path(fp).stem.split('_')[0]}") for fp, i, s, h, t in zip(files, inps, s4s, hqs, tbs)]
        encode_list_mp4(cmp4, o4 / f"{cam}_compare4.mp4", fps=3.0)
        encode_list_mp4(tbs, o4 / f"{cam}_turbo_clean.mp4", fps=3.0)
        Image.fromarray(cmp4[len(cmp4) // 2]).save(o4 / "keyframes" / f"{cam}_mid_compare4.png")
        all_n_cmp4.extend(cmp4)
        s4_stat[cam] = {"hq": quick_seq_metrics(inps, hqs), "turbo": quick_seq_metrics(inps, tbs)}
    encode_list_mp4(all_n_cmp4, o4 / "session_20261209_175808_all115_compare4.mp4", fps=3.0)
    report["04_et_night_road_20261209_175808"] = s4_stat
    report["et_elapsed_sec"] = round(time.time() - t0, 1)
    print(f"[ET 4/4] Finished session_20261209_175808 (115f) in {report['et_elapsed_sec']}s", flush=True)
    return report


def export_lijing_suite(take_dir: Path, out_dir: Path, label: str, n_frames: int, net_s4: nn.Module, net_hq: nn.Module, net_tb: nn.Module, device: torch.device, shift_13: bool = False) -> dict:
    (out_dir / "keyframes").mkdir(parents=True, exist_ok=True)
    cam_inps, cam_hq, cam_tb, stats = {}, {}, {}, {}
    cam_keys = [f"cam{c}" for c in range(4)]

    for c in range(4):
        ckey = f"cam{c}"
        yp = take_dir / f"video{c}.yuyv"
        raw = np.memmap(yp, mode="r", dtype=np.uint8).reshape(n_frames, 1080, 960, 4)
        inps = [decode_lijing_yuyv_frame_960x540(raw[i]) for i in range(n_frames)]
        s4s = infer_batch_fp32(net_s4, inps, device, batch_size=16)
        hqs = infer_batch_fp32(net_hq, inps, device, batch_size=16)
        tbs = infer_batch_fp32(net_tb, inps, device, batch_size=16)

        tile_w = 480
        tile_h = int(round(tile_w * 540 / 960))
        tile_h -= tile_h % 2
        w_cmp4 = FFmpegWriter(out_dir / f"video{c}_compare4.mp4", tile_w * 4, tile_h + 32, fps=30.0, crf=16)
        w_tb = FFmpegWriter(out_dir / f"video{c}_turbo_clean.mp4", 960, 540, fps=30.0, crf=16)
        for idx, (inp, s4, hq, tb) in enumerate(zip(inps, s4s, hqs, tbs)):
            c4 = make_4col_scaled(inp, s4, hq, tb, f"{label}/cam{c}/f{idx:03d}", tile_w=tile_w)
            w_cmp4.write(c4)
            w_tb.write(tb)
            if idx == n_frames // 2:
                Image.fromarray(c4).save(out_dir / "keyframes" / f"video{c}_mid_compare4.png")
        w_cmp4.close()
        w_tb.close()

        if shift_13 and c in (1, 3):
            cam_inps[ckey] = inps[1:]
            cam_hq[ckey] = hqs[1:]
            cam_tb[ckey] = tbs[1:]
        else:
            n_keep = (n_frames - 1) if shift_13 else n_frames
            cam_inps[ckey] = inps[:n_keep]
            cam_hq[ckey] = hqs[:n_keep]
            cam_tb[ckey] = tbs[:n_keep]

        stats[f"video{c}"] = {"hq": quick_seq_metrics(inps, hqs), "turbo": quick_seq_metrics(inps, tbs)}
        print(f"[{label}] Exported video{c}: {n_frames} frames @ 30 FPS", flush=True)

    build_4cam_quad_video(
        cam_keys,
        cam_inps,
        cam_hq,
        cam_tb,
        out_dir / f"{label.lower()}_4cam_quad_input_vs_turbo.mp4",
        out_dir / f"{label.lower()}_4cam_quad_3way_hq_vs_turbo.mp4",
        label,
        fps=30.0,
        tile_wh=(480, 270),
        keyframe_out=out_dir / "keyframes" / f"{label.lower()}_4cam_quad_mid.png",
    )
    return stats


def run_lijing_datasets(device: torch.device) -> dict:
    t0 = time.time()
    # Load Lijing Step4 baseline + current V1-V262Color HQ & Turbo models
    s4_lj_p = ROOT / "experiments/mobileie_6ch_v1_opt_20261222/step4_lijing/best_slim.pth"
    _, net_hq, net_tb = load_all_models(device)
    ck4 = torch.load(s4_lj_p, map_location="cpu", weights_only=True)
    net_s4_lj = MobileIE6ChV1OptSlim(*ck4["cfg"]).to(device).eval()
    net_s4_lj.load_state_dict(ck4["params"], strict=True)

    report = {}
    t_ext = ROOT / "datasets/lijing_0lc009b2_validation_20261219/val_20261219_003307_192f"
    if t_ext.is_dir():
        report["05_lijing_extreme_dark_20261219_192f"] = export_lijing_suite(
            t_ext,
            OUT_BASE / "05_lijing_extreme_dark_20261219_192f",
            "LijingExtreme192f",
            192,
            net_s4_lj,
            net_hq,
            net_tb,
            device,
            shift_13=True,
        )

    t_amb = ROOT / "datasets/lijing_0lc009b2_validation_20261218/val_20261218_001053_15s2"
    if t_amb.is_dir():
        report["06_lijing_ambient_lab_20261218_450f"] = export_lijing_suite(
            t_amb,
            OUT_BASE / "06_lijing_ambient_lab_20261218_450f",
            "LijingLab15s",
            450,
            net_s4_lj,
            net_hq,
            net_tb,
            device,
            shift_13=False,
        )

    report["lijing_elapsed_sec"] = round(time.time() - t0, 1)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=["et", "lijing", "all"], default="all")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    OUT_BASE.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    if args.job == "et":
        rep = run_et_datasets(device)
        with open(OUT_BASE / "summary_et.json", "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
    elif args.job == "lijing":
        rep = run_lijing_datasets(device)
        with open(OUT_BASE / "summary_lijing.json", "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
    else:
        rep_et = run_et_datasets(device)
        rep_lj = run_lijing_datasets(device)
        full = {**rep_et, **rep_lj}
        with open(OUT_BASE / "summary_all_videos.json", "w", encoding="utf-8") as f:
            json.dump(full, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
