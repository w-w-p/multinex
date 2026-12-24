#!/usr/bin/env python3
"""Dual-GPU Full Video & UYVY Session Exporter for MobileIE-6Ch V1+Step4 vs V1 Stage4.

Job `avm` (GPU 0):
  1. `/data/wwp/data/et_avm_uyvy_capture/session_20261209_153049` (all 60 UYVY frames across 4 cams:
     full 960x768 PNGs, 1:1 3-col compare PNGs, per-camera MP4s, all-60 MP4, and 41-group 4-way grid MP4)
  2. `/data/wwp/data/captured_avm_data_261130` (4 cams x 168 frames = 672 frames of mean-Y~5.7 DN
     extreme-dark dynamic underground garage driving @ 10 FPS: per-cam 3-col MP4s, clean Step4 MP4s,
     and synchronized 4-cam quad Input-vs-Step4 MP4)
  3. `/data/wwp/data/et_avm_uyvy_capture/session_20261209_175808` (all 115 nighttime driving UYVY frames)

Job `lijing` (GPU 1):
  4. `datasets/lijing_0lc009b2_validation_20261219/val_20261219_003307_192f` (4 cams x 192f @ 30 FPS
     extreme-dark lights-off lab full videos + aligned 4-cam quad MP4)
  5. `datasets/lijing_0lc009b2_validation_20261218/val_20261218_001053_15s2` (4 cams x 450f = 15s @ 30 FPS
     full lab videos + 4-cam quad MP4)
  6. `/tmp/v262l_lab_136.yuyv` (136f @ 30 FPS dynamic person walking + direct flashlight glare test)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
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
OUT_BASE = ROOT / "video_outputs/step4_full_videos_20261222"

for p in (str(THIS_DIR), str(ROOT / "tools/mobileie_6ch")):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_mobileie_6ch import MobileIE6ChSlim
from arch_mobileie_6ch_v1_opt import MobileIE6ChV1OptSlim


def load_models(domain: str, device: torch.device):
    v1_p = ROOT / f"experiments/mobileie_6ch_20261221/{'avm' if domain == 'avm_sa8255' else 'lijing'}_stage4/best_slim_101k.pth"
    net_v1 = MobileIE6ChSlim().to(device).eval()
    net_v1.load_state_dict(torch.load(v1_p, map_location="cpu", weights_only=True)["params"], strict=True)

    s4_p = ROOT / f"experiments/mobileie_6ch_v1_opt_20261222/step4_{domain}/best_slim.pth"
    ck4 = torch.load(s4_p, map_location="cpu", weights_only=True)
    net_s4 = MobileIE6ChV1OptSlim(*ck4["cfg"]).to(device).eval()
    net_s4.load_state_dict(ck4["params"], strict=True)
    return net_v1, net_s4


@torch.inference_mode()
def infer_batch(net: nn.Module, frames_rgb_u8: list[np.ndarray], device: torch.device, batch_size: int = 12) -> list[np.ndarray]:
    if not frames_rgb_u8:
        return []
    h, w = frames_rgb_u8[0].shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    outs = []
    for i in range(0, len(frames_rgb_u8), batch_size):
        chunk = frames_rgb_u8[i : i + batch_size]
        if ph or pw:
            chunk_p = [cv2.copyMakeBorder(im, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) for im in chunk]
        else:
            chunk_p = chunk
        arr = np.stack(chunk_p, axis=0).astype(np.float32) / 255.0
        t = torch.from_numpy(arr.transpose(0, 3, 1, 2)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pr = net(t)
        pr_np = (pr[:, :, :h, :w].float().clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        outs.extend([pr_np[j] for j in range(pr_np.shape[0])])
    return outs


def decode_et_uyvy_960x768(uyvy_path: str) -> np.ndarray:
    """Exact Limited-Range UYVY -> RGB -> 960x768 BOX downsample (verified 0.0 MAE vs session PNGs)."""
    raw = np.fromfile(uyvy_path, dtype=np.uint8).reshape(1536, 1920, 2)
    rgb = cv2.cvtColor(raw, cv2.COLOR_YUV2RGB_UYVY)
    return cv2.resize(rgb, (960, 768), interpolation=cv2.INTER_AREA)


def decode_lijing_yuyv_frame_960x540(raw_frame_1080x960x4: np.ndarray) -> np.ndarray:
    """Exact Full-Range BT.601 YUYV -> RGB -> 960x540 INTER_AREA matching Lijing benchmark protocol."""
    y = raw_frame_1080x960x4[:, :, ::2].reshape(1080, 1920).astype(np.float32)
    uv = raw_frame_1080x960x4[:, :, 1::2]
    u, v = (uv.repeat(2, axis=1).astype(np.float32) - 128.0).transpose(2, 0, 1)
    rgb = np.stack((y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u), axis=-1)
    return np.clip(cv2.resize(rgb.clip(0.0, 255.0), (960, 540), interpolation=cv2.INTER_AREA) + 0.5, 0.0, 255.0).astype(np.uint8)


def add_banner_rgb(img_rgb: np.ndarray, text: str, bar_h: int = 36, color=(235, 242, 250)) -> np.ndarray:
    out = cv2.copyMakeBorder(img_rgb, bar_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(18, 22, 28))
    cv2.putText(out, text, (12, int(bar_h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    return out


def make_3col_frame(inp: np.ndarray, v1: np.ndarray, s4: np.ndarray, tag: str) -> np.ndarray:
    c0 = add_banner_rgb(inp, f"{tag} | Input (Original)", color=(220, 225, 230))
    c1 = add_banner_rgb(v1, "MobileIE-6Ch V1 (Stage4 101.6K)", color=(255, 200, 110))
    c2 = add_banner_rgb(s4, "MobileIE-6Ch V1+Step4 (Ours 151.7K)", color=(120, 240, 145))
    return np.concatenate([c0, c1, c2], axis=1)


class FFmpegWriter:
    def __init__(self, out_mp4: Path, width: int, height: int, fps: float, crf: int = 16):
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        assert width % 2 == 0 and height % 2 == 0, f"Odd dims: {width}x{height}"
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-crf",
                str(crf),
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, rgb_u8: np.ndarray):
        self.proc.stdin.write(np.ascontiguousarray(rgb_u8).tobytes())

    def close(self):
        self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with {rc}")


def encode_list_mp4(frames_rgb: list[np.ndarray], out_mp4: Path, fps: float, crf: int = 16):
    if not frames_rgb:
        return
    h, w = frames_rgb[0].shape[:2]
    w_ev = w - (w % 2)
    h_ev = h - (h % 2)
    wr = FFmpegWriter(out_mp4, w_ev, h_ev, fps=fps, crf=crf)
    for f in frames_rgb:
        wr.write(f[:h_ev, :w_ev])
    wr.close()


def seq_stats(inps: list[np.ndarray], v1s: list[np.ndarray], s4s: list[np.ndarray], check_flicker: bool = False) -> dict:
    def _m(arrs):
        ys = [float((0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).mean()) for a in arrs]
        res = {"frames": len(arrs), "mean_y": round(float(np.mean(ys)), 2)}
        if check_flicker and len(arrs) > 2:
            diffs = []
            for a, b in zip(arrs[:-1], arrs[1:]):
                ya = 0.299 * a[..., 0].astype(np.float32) + 0.587 * a[..., 1].astype(np.float32) + 0.114 * a[..., 2].astype(np.float32)
                yb = 0.299 * b[..., 0].astype(np.float32) + 0.587 * b[..., 1].astype(np.float32) + 0.114 * b[..., 2].astype(np.float32)
                diffs.append(float(np.abs(ya - yb).mean()))
            res["temporal_mad_dn"] = round(float(np.mean(diffs)), 3)
        return res

    return {"input": _m(inps), "v1_stage4": _m(v1s), "step4": _m(s4s)}


# ===========================================================================
# JOB 1: ET Vehicle (session_20261209_153049 + Garage Dynamic Driving + Night 175808)
# ===========================================================================
def run_avm_job(device: torch.device):
    t0 = time.time()
    net_v1, net_s4 = load_models("avm_sa8255", device)
    summary = {}

    # --- A. session_20261209_153049 (User's explicit request!) ---
    s1_dir = DATA / "et_avm_uyvy_capture/session_20261209_153049"
    o1_dir = OUT_BASE / "01_session_20261209_153049"
    cams_order = ["front_video52", "left_video53", "right_video54", "rear_video51"]
    all_cmp3 = []
    all_s4 = []
    group_map = {}  # group_id -> {cam: (inp, s4)}
    cam_stats = {}

    for cam in cams_order:
        files = sorted(glob.glob(str(s1_dir / cam / "*.uyvy")))
        if not files:
            continue
        inps = [decode_et_uyvy_960x768(fp) for fp in files]
        v1s = infer_batch(net_v1, inps, device)
        s4s = infer_batch(net_s4, inps, device)
        cam_cmp3 = []
        (o1_dir / "frames_step4" / cam).mkdir(parents=True, exist_ok=True)
        (o1_dir / "frames_compare_3col" / cam).mkdir(parents=True, exist_ok=True)

        for fp, inp, v1, s4 in zip(files, inps, v1s, s4s):
            stem = Path(fp).stem
            gid = stem.split("_")[0]
            Image.fromarray(s4).save(o1_dir / "frames_step4" / cam / f"{stem}.png")
            c3 = make_3col_frame(inp, v1, s4, f"153049/{cam[:5]}/{gid}")
            Image.fromarray(c3).save(o1_dir / "frames_compare_3col" / cam / f"{stem}_compare3.png")
            cam_cmp3.append(c3)
            all_cmp3.append(c3)
            all_s4.append(add_banner_rgb(s4, f"session_20261209_153049 | {cam} | {stem} | Step4", color=(120, 240, 145)))
            group_map.setdefault(gid, {})[cam] = (inp, s4)

        encode_list_mp4(cam_cmp3, o1_dir / f"{cam}_compare3.mp4", fps=2.0)
        encode_list_mp4(s4s, o1_dir / f"{cam}_step4.mp4", fps=2.0)
        cam_stats[cam] = seq_stats(inps, v1s, s4s)
        print(f"[153049] Exported {cam}: {len(files)} frames", flush=True)

    encode_list_mp4(all_cmp3, o1_dir / "session_20261209_153049_all60_compare3.mp4", fps=2.0)
    encode_list_mp4(all_s4, o1_dir / "session_20261209_153049_all60_step4.mp4", fps=2.0)

    # Build 4-way timestamp-grouped grid video (Left 2x2 Input vs Right 2x2 Step4)
    quad_frames = []
    blank = np.zeros((384, 480, 3), dtype=np.uint8)
    for gid in sorted(group_map.keys()):
        g = group_map[gid]
        in_tiles, s4_tiles = [], []
        for cam in ("front_video52", "right_video54", "left_video53", "rear_video51"):
            if cam in g:
                ti = cv2.resize(g[cam][0], (480, 384), interpolation=cv2.INTER_AREA)
                ts = cv2.resize(g[cam][1], (480, 384), interpolation=cv2.INTER_AREA)
                cv2.putText(ti, f"{cam[:5]}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2, cv2.LINE_AA)
                cv2.putText(ts, f"{cam[:5]}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 240, 145), 2, cv2.LINE_AA)
            else:
                ti, ts = blank.copy(), blank.copy()
                cv2.putText(ti, f"{cam[:5]} (N/A)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 100), 1, cv2.LINE_AA)
                cv2.putText(ts, f"{cam[:5]} (N/A)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 100), 1, cv2.LINE_AA)
            in_tiles.append(ti)
            s4_tiles.append(ts)
        q_in = add_banner_rgb(
            np.vstack([np.hstack(in_tiles[:2]), np.hstack(in_tiles[2:])]),
            f"session_20261209_153049 Group {gid} | 4-Cam Input",
        )
        q_s4 = add_banner_rgb(
            np.vstack([np.hstack(s4_tiles[:2]), np.hstack(s4_tiles[2:])]),
            f"session_20261209_153049 Group {gid} | 4-Cam V1+Step4",
            color=(120, 240, 145),
        )
        quad_frames.append(np.hstack([q_in, q_s4]))
    encode_list_mp4(quad_frames, o1_dir / "session_20261209_153049_4cam_grid_input_vs_step4.mp4", fps=2.0)
    summary["session_20261209_153049"] = cam_stats

    # --- B. ET Dynamic Underground Garage Driving (captured_avm_data_261130: 4 cams x 168f @ 10 FPS) ---
    g_dir = DATA / "captured_avm_data_261130"
    o2_dir = OUT_BASE / "02_et_garage_dynamic_driving_261130"
    (o2_dir / "keyframes").mkdir(parents=True, exist_ok=True)
    g_cams = {}
    g_stats = {}
    for side in ("front", "back", "left", "right"):
        files = sorted(glob.glob(str(g_dir / side / "*.jpg")))
        inps = [np.asarray(Image.open(fp).convert("RGB")) for fp in files]
        v1s = infer_batch(net_v1, inps, device)
        s4s = infer_batch(net_s4, inps, device)
        cmp3 = [make_3col_frame(inp, v1, s4, f"GarageDrive/{side}/f{idx:03d}") for idx, (inp, v1, s4) in enumerate(zip(inps, v1s, s4s))]
        encode_list_mp4(cmp3, o2_dir / f"garage_{side}_compare3.mp4", fps=10.0)
        encode_list_mp4(s4s, o2_dir / f"garage_{side}_step4.mp4", fps=10.0)
        for kf in (0, 55, 110, 160):
            if kf < len(cmp3):
                Image.fromarray(cmp3[kf]).save(o2_dir / "keyframes" / f"garage_{side}_f{kf:03d}_compare3.png")
        g_cams[side] = (inps, s4s)
        g_stats[side] = seq_stats(inps, v1s, s4s)
        print(f"[GarageDynamic] Exported {side}: {len(files)} frames @ 10 FPS", flush=True)

    n_min = min(len(g_cams[s][0]) for s in ("front", "back", "left", "right"))
    quad_g = []
    for i in range(n_min):
        in_t, s4_t = [], []
        for s in ("front", "right", "left", "back"):
            ti = cv2.resize(g_cams[s][0][i], (480, 384), interpolation=cv2.INTER_AREA)
            ts = cv2.resize(g_cams[s][1][i], (480, 384), interpolation=cv2.INTER_AREA)
            cv2.putText(ti, s, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2, cv2.LINE_AA)
            cv2.putText(ts, s, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 240, 145), 2, cv2.LINE_AA)
            in_t.append(ti)
            s4_t.append(ts)
        qi = add_banner_rgb(np.vstack([np.hstack(in_t[:2]), np.hstack(in_t[2:])]), f"ET Garage Dynamic Driving f{i:03d} | 4-Cam Input")
        qs = add_banner_rgb(
            np.vstack([np.hstack(s4_t[:2]), np.hstack(s4_t[2:])]),
            f"ET Garage Dynamic Driving f{i:03d} | 4-Cam V1+Step4",
            color=(120, 240, 145),
        )
        quad_g.append(np.hstack([qi, qs]))
    encode_list_mp4(quad_g, o2_dir / "garage_4cam_quad_input_vs_step4.mp4", fps=10.0)
    summary["et_garage_dynamic_261130"] = g_stats

    # --- C. ET Night Road Dynamic Driving (session_20261209_175808: 115 UYVY frames) ---
    s3_dir = DATA / "et_avm_uyvy_capture/session_20261209_175808"
    o3_dir = OUT_BASE / "03_et_night_road_session_175808"
    (o3_dir / "keyframes").mkdir(parents=True, exist_ok=True)
    all_n_cmp = []
    n_stats = {}
    for cam in cams_order:
        files = sorted(glob.glob(str(s3_dir / cam / "*.uyvy")))
        if not files:
            continue
        inps = [decode_et_uyvy_960x768(fp) for fp in files]
        v1s = infer_batch(net_v1, inps, device)
        s4s = infer_batch(net_s4, inps, device)
        cmp3 = [make_3col_frame(inp, v1, s4, f"Night175808/{cam[:5]}/{Path(fp).stem.split('_')[0]}") for fp, inp, v1, s4 in zip(files, inps, v1s, s4s)]
        encode_list_mp4(cmp3, o3_dir / f"{cam}_compare3.mp4", fps=3.0)
        encode_list_mp4(s4s, o3_dir / f"{cam}_step4.mp4", fps=3.0)
        if cmp3:
            Image.fromarray(cmp3[len(cmp3) // 2]).save(o3_dir / "keyframes" / f"{cam}_mid_compare3.png")
        all_n_cmp.extend(cmp3)
        n_stats[cam] = seq_stats(inps, v1s, s4s)
    encode_list_mp4(all_n_cmp, o3_dir / "session_20261209_175808_all115_compare3.mp4", fps=3.0)
    summary["session_20261209_175808"] = n_stats
    summary["avm_elapsed_sec"] = round(time.time() - t0, 1)

    with open(OUT_BASE / "summary_avm.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[DONE AVM Videos] elapsed={summary['avm_elapsed_sec']}s", flush=True)


# ===========================================================================
# JOB 2: Lijing Lab Full Videos (Extreme-Dark 192f + Ambient 15s 450f + Walking/Flashlight 136f)
# ===========================================================================
def export_lijing_4cam_take(take_dir: Path, out_dir: Path, label: str, n_frames: int, net_v1: nn.Module, net_s4: nn.Module, device: torch.device, shift_13: bool = False):
    (out_dir / "keyframes").mkdir(parents=True, exist_ok=True)
    cam_inps, cam_s4s, stats = {}, {}, {}
    for cam in range(4):
        yp = take_dir / f"video{cam}.yuyv"
        raw = np.memmap(yp, mode="r", dtype=np.uint8).reshape(n_frames, 1080, 960, 4)
        inps = [decode_lijing_yuyv_frame_960x540(raw[i]) for i in range(n_frames)]
        v1s = infer_batch(net_v1, inps, device, batch_size=16)
        s4s = infer_batch(net_s4, inps, device, batch_size=16)

        w_cmp = FFmpegWriter(out_dir / f"video{cam}_compare3.mp4", 960 * 3, 540 + 36, fps=30.0, crf=16)
        w_s4 = FFmpegWriter(out_dir / f"video{cam}_step4.mp4", 960, 540, fps=30.0, crf=16)
        for idx, (inp, v1, s4) in enumerate(zip(inps, v1s, s4s)):
            c3 = make_3col_frame(inp, v1, s4, f"{label}/cam{cam}/f{idx:03d}")
            w_cmp.write(c3)
            w_s4.write(s4)
            if idx in (5, n_frames // 2):
                Image.fromarray(c3).save(out_dir / "keyframes" / f"video{cam}_f{idx:03d}_compare3.png")
        w_cmp.close()
        w_s4.close()
        cam_inps[cam] = inps
        cam_s4s[cam] = s4s
        stats[f"video{cam}"] = seq_stats(inps, v1s, s4s, check_flicker=True)
        print(f"[{label}] Exported video{cam}: {n_frames} frames @ 30 FPS", flush=True)

    # Synchronized 4-camera Quad Video (Left 2x2 Input vs Right 2x2 Step4, 1920x576)
    n_sync = (n_frames - 1) if shift_13 else n_frames
    w_quad = FFmpegWriter(out_dir / f"{label.lower()}_4cam_quad_input_vs_step4.mp4", 1920, 540 + 36, fps=30.0, crf=16)
    for k in range(n_sync):
        idxs = [k, k + 1, k, k + 1] if shift_13 else [k, k, k, k]
        in_t, s4_t = [], []
        for cam, fi in enumerate(idxs):
            ti = cv2.resize(cam_inps[cam][fi], (480, 270), interpolation=cv2.INTER_AREA)
            ts = cv2.resize(cam_s4s[cam][fi], (480, 270), interpolation=cv2.INTER_AREA)
            cv2.putText(ti, f"cam{cam}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 2, cv2.LINE_AA)
            cv2.putText(ts, f"cam{cam}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 240, 145), 2, cv2.LINE_AA)
            in_t.append(ti)
            s4_t.append(ts)
        qi = add_banner_rgb(np.vstack([np.hstack(in_t[:2]), np.hstack(in_t[2:])]), f"{label} f{k:03d} | 4-Cam Input")
        qs = add_banner_rgb(
            np.vstack([np.hstack(s4_t[:2]), np.hstack(s4_t[2:])]),
            f"{label} f{k:03d} | 4-Cam V1+Step4",
            color=(120, 240, 145),
        )
        w_quad.write(np.hstack([qi, qs]))
    w_quad.close()
    return stats


def run_lijing_job(device: torch.device):
    t0 = time.time()
    net_v1, net_s4 = load_models("lijing", device)
    summary = {}

    # --- D. Lijing Extreme-Dark Full 4-Cam Video (20261219, 192f x 4 = 768f @ 30 FPS) ---
    t_ext = ROOT / "datasets/lijing_0lc009b2_validation_20261219/val_20261219_003307_192f"
    o_ext = OUT_BASE / "04_lijing_extreme_dark_20261219_192f"
    summary["lijing_extreme_20261219_192f"] = export_lijing_4cam_take(
        t_ext, o_ext, "LijingExtreme", 192, net_v1, net_s4, device, shift_13=True
    )

    # --- E. Lijing Ambient Night Full 15s 4-Cam Video (20261218, 450f x 4 = 1,800f @ 30 FPS) ---
    t_amb = ROOT / "datasets/lijing_0lc009b2_validation_20261218/val_20261218_001053_15s2"
    o_amb = OUT_BASE / "05_lijing_ambient_lab_20261218_450f"
    summary["lijing_ambient_20261218_450f"] = export_lijing_4cam_take(
        t_amb, o_amb, "Lijing15s", 450, net_v1, net_s4, device, shift_13=False
    )

    # --- F. Lijing Dynamic Person Walking + Direct Flashlight Glare Video (/tmp/v262l_lab_136.yuyv) ---
    p_walk = Path("/tmp/v262l_lab_136.yuyv")
    if p_walk.is_file():
        o_walk = OUT_BASE / "06_lijing_dynamic_walking_flashlight_136f"
        (o_walk / "keyframes").mkdir(parents=True, exist_ok=True)
        raw_w = np.memmap(p_walk, mode="r", dtype=np.uint8).reshape(136, 1080, 960, 4)
        inps = [decode_lijing_yuyv_frame_960x540(raw_w[i]) for i in range(136)]
        v1s = infer_batch(net_v1, inps, device, batch_size=16)
        s4s = infer_batch(net_s4, inps, device, batch_size=16)
        seg_names = ["WalkNear", "DarkWalk", "FlashlightGlare", "WalkAway"]
        cmp3 = [
            make_3col_frame(inp, v1, s4, f"LijingMotion/{seg_names[idx // 34]}/f{idx:03d}")
            for idx, (inp, v1, s4) in enumerate(zip(inps, v1s, s4s))
        ]
        encode_list_mp4(cmp3, o_walk / "lijing_walking_flashlight_compare3.mp4", fps=15.0)
        encode_list_mp4(s4s, o_walk / "lijing_walking_flashlight_step4.mp4", fps=15.0)
        for si, sname in enumerate(seg_names):
            kf = si * 34 + 17
            Image.fromarray(cmp3[kf]).save(o_walk / "keyframes" / f"seg{si}_{sname}_f{kf:03d}_compare3.png")
        summary["lijing_walking_flashlight_136f"] = seq_stats(inps, v1s, s4s, check_flicker=False)
        print("[LijingMotion] Exported 136 walking & flashlight frames", flush=True)

    summary["lijing_elapsed_sec"] = round(time.time() - t0, 1)
    with open(OUT_BASE / "summary_lijing.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[DONE Lijing Videos] elapsed={summary['lijing_elapsed_sec']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=["avm", "lijing"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    OUT_BASE.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    if args.job == "avm":
        run_avm_job(device)
    else:
        run_lijing_job(device)


if __name__ == "__main__":
    main()
