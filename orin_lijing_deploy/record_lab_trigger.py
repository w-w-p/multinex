#!/usr/bin/env python3
"""Auto-Armed Lights-Off Triggered Raw 1080P YUYV Lab Test Recorder for Orin.

Watches /dev/video0 (1920x1080 lossless YUYV via V4L2 CAP_PROP_CONVERT_RGB=0):
  1. Measures baseline room brightness and buffers 1.0s (30 frames) pre-trigger in RAM.
  2. Automatically triggers when room lights turn off (meanY drops >= 8 DN or <= 78% baseline),
     OR if room is already dark (base_y < 25) when walking motion appears, OR when
     /tmp/start_lab_rec is touched.
  3. Continuously records 15.0 seconds (~450 lossless raw 1080P YUYV frames) + exact timestamps.
  4. Immediately writes raw_preview.mp4 + keyframe preview PNGs (bright, dark, peak motion, peak flashlight).
"""

import argparse
import csv
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

from v25_native1080p_mf import unpack_yuyv_planes, yuv422_planes_to_rgb


def fast_y_stats(raw_frame):
    """Fast subsampled luma stats (<0.5ms on Orin ARM CPU) from (1080, 1920, 2) YUYV."""
    # Byte 0 of every pixel in (H, W, 2) YUYV IS the exact Y plane!
    y_sub = raw_frame[::4, ::4, 0].astype(np.float32)
    return float(y_sub.mean()), float(np.percentile(y_sub, 99.5)), y_sub


def raw_to_bgr_full(raw_frame):
    y, cb, cr = unpack_yuyv_planes(raw_frame, w=1920, h=1080, pixfmt="YUYV")
    rgb = yuv422_planes_to_rgb(y, cb, cr, range_mode="full", chroma_interp="linear")
    return np.ascontiguousarray(np.clip(rgb[..., ::-1] + 0.5, 0, 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=0, help="V4L2 video device index (0 = /dev/video0)")
    ap.add_argument("--out_dir", default="lab_test_live")
    ap.add_argument("--pre_frames", type=int, default=30, help="Pre-trigger ring buffer frames (~1s)")
    ap.add_argument("--rec_seconds", type=float, default=15.0, help="Duration to record after trigger")
    ap.add_argument("--arm_timeout", type=float, default=300.0, help="Max wait seconds for trigger")
    ap.add_argument("--trigger_file", default="/tmp/start_lab_rec")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if os.path.exists(args.trigger_file):
        try:
            os.remove(args.trigger_file)
        except OSError:
            pass

    cap = cv2.VideoCapture(args.dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    if not cap.isOpened():
        raise RuntimeError("Failed to open /dev/video%d" % args.dev)

    # Warmup 5 frames + baseline 15 frames
    for _ in range(5):
        cap.read()

    base_ys = []
    bg_sub = None
    last_raw = None
    for _ in range(15):
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        my, _, y_sub = fast_y_stats(fr)
        base_ys.append(my)
        bg_sub = y_sub if bg_sub is None else (0.85 * bg_sub + 0.15 * y_sub)
        last_raw = fr.copy()

    base_y = float(np.median(base_ys))
    already_dark = base_y < 25.0
    cv2.imwrite(os.path.join(args.out_dir, "00_armed_preview.png"), raw_to_bgr_full(last_raw))

    print(
        "[ARMED] /dev/video%d ready | base_y=%.2f | mode=%s | waiting up to %.0fs for lights-off/motion..."
        % (args.dev, base_y, "dark_motion" if already_dark else "lights_off", args.arm_timeout),
        flush=True,
    )

    pre_buf = deque(maxlen=args.pre_frames)
    t_arm = time.monotonic()
    triggered = False
    trigger_reason = ""
    consec_hits = 0

    while (time.monotonic() - t_arm) < args.arm_timeout:
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        ts = time.monotonic()
        my, p995, y_sub = fast_y_stats(fr)
        mdiff = float(np.mean(np.abs(y_sub - bg_sub))) if bg_sub is not None else 0.0
        pre_buf.append((ts, my, p995, mdiff, fr.copy()))

        if os.path.exists(args.trigger_file):
            triggered = True
            trigger_reason = "manual_trigger_file"
            break

        if not already_dark:
            hit = (my < base_y - 8.0) or (my < base_y * 0.78)
            if hit:
                consec_hits += 1
                if consec_hits >= 2:
                    triggered = True
                    trigger_reason = "lights_off (Y: %.1f -> %.1f)" % (base_y, my)
                    break
            else:
                consec_hits = 0
                bg_sub = 0.95 * bg_sub + 0.05 * y_sub
        else:
            hit = (mdiff > 2.0) or (p995 > base_y + 60.0)
            if hit:
                consec_hits += 1
                if consec_hits >= 2:
                    triggered = True
                    trigger_reason = "dark_motion_or_light (mdiff=%.2f, p995=%.1f)" % (mdiff, p995)
                    break
            else:
                consec_hits = 0
                bg_sub = 0.95 * bg_sub + 0.05 * y_sub

    if not triggered:
        cap.release()
        print("[TIMEOUT] No lights-off/motion trigger within %.0fs." % args.arm_timeout, flush=True)
        sys.exit(2)

    print("[TRIGGERED] %s | Recording %.1fs raw 1080P YUYV..." % (trigger_reason, args.rec_seconds), flush=True)

    yuyv_path = os.path.join(args.out_dir, "video%d_lab_test.yuyv" % args.dev)
    csv_path = os.path.join(args.out_dir, "video%d_lab_test.csv" % args.dev)

    # Record pre-trigger + post-trigger directly to NVMe
    meta_rows = []
    t_rec_start = time.monotonic()
    prev_sub = None
    idx = 0

    with open(yuyv_path, "wb") as f_raw:
        # Flush pre-trigger ring buffer
        for ts, my, p995, mdiff, fr in pre_buf:
            f_raw.write(fr.tobytes())
            meta_rows.append({
                "frame_idx": idx,
                "phase": "pre",
                "t_rel_s": round(ts - t_rec_start, 4),
                "mean_y": round(my, 2),
                "p995_y": round(p995, 1),
                "step_motion": round(mdiff, 3),
            })
            prev_sub = fr[::4, ::4, 0].astype(np.float32)
            idx += 1

        # Record continuous post-trigger stream
        while (time.monotonic() - t_rec_start) < args.rec_seconds:
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            ts = time.monotonic()
            my, p995, y_sub = fast_y_stats(fr)
            step_m = float(np.mean(np.abs(y_sub - prev_sub))) if prev_sub is not None else 0.0
            prev_sub = y_sub
            f_raw.write(fr.tobytes())
            meta_rows.append({
                "frame_idx": idx,
                "phase": "rec",
                "t_rel_s": round(ts - t_rec_start, 4),
                "mean_y": round(my, 2),
                "p995_y": round(p995, 1),
                "step_motion": round(step_m, 3),
            })
            idx += 1

    cap.release()
    total_frames = len(meta_rows)
    elapsed_rec = meta_rows[-1]["t_rel_s"] if total_frames > 0 else 0.0
    print("[RECORDED] %d frames (%.1fs post-trigger) -> %s" % (total_frames, elapsed_rec, yuyv_path), flush=True)

    with open(csv_path, "w", newline="") as f_csv:
        w = csv.DictWriter(f_csv, fieldnames=["frame_idx", "phase", "t_rel_s", "mean_y", "p995_y", "step_motion"])
        w.writeheader()
        w.writerows(meta_rows)

    # Select key preview frames + write quick MP4 preview
    pre_idx = 0
    rec_rows = [r for r in meta_rows if r["phase"] == "rec"]
    # Dark frames after initial 1.0s settle
    dark_rows = [r for r in rec_rows if r["t_rel_s"] >= 1.0] or rec_rows
    dark_start_idx = dark_rows[0]["frame_idx"]
    peak_motion_idx = max(dark_rows, key=lambda r: r["step_motion"])["frame_idx"]
    peak_glare_idx = max(dark_rows, key=lambda r: r["p995_y"])["frame_idx"]

    fsz = 1920 * 1080 * 2
    mp4_path = os.path.join(args.out_dir, "raw_preview.mp4")
    vw = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (960, 540))

    key_targets = {
        pre_idx: "preview_01_before_lights_off.png",
        dark_start_idx: "preview_02_dark_settled.png",
        peak_motion_idx: "preview_03_peak_motion.png",
        peak_glare_idx: "preview_04_peak_flashlight.png",
    }

    with open(yuyv_path, "rb") as f_raw:
        for i in range(total_frames):
            buf = f_raw.read(fsz)
            if len(buf) < fsz:
                break
            raw_u8 = np.frombuffer(buf, dtype=np.uint8)
            bgr_1080 = raw_to_bgr_full(raw_u8)
            r = meta_rows[i]
            if i in key_targets:
                out_p = os.path.join(args.out_dir, key_targets[i])
                cv2.imwrite(out_p, bgr_1080)
                print("[PREVIEW] frame %d -> %s (Y=%.1f, p995=%.1f, motion=%.2f)" % (
                    i, key_targets[i], r["mean_y"], r["p995_y"], r["step_motion"]
                ), flush=True)
            sm = cv2.resize(bgr_1080, (960, 540), interpolation=cv2.INTER_AREA)
            cv2.rectangle(sm, (0, 0), (540, 28), (0, 0, 0), -1)
            cv2.putText(
                sm,
                "Raw f=%03d t=%+.2fs Y=%.1f p99.5=%.0f mot=%.2f" % (
                    i, r["t_rel_s"], r["mean_y"], r["p995_y"], r["step_motion"]
                ),
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2,
            )
            vw.write(sm)
    vw.release()
    print("[DONE] Raw video + 4 keyframe previews ready in %s" % args.out_dir, flush=True)


if __name__ == "__main__":
    main()
