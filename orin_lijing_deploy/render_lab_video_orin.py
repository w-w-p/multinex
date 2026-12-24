#!/usr/bin/env python3
"""Render synchronized 3-column Orin TRT FP16 comparison video & keyframe 1:1 sheets from recorded YUYV.

Runs 100% on Orin TensorRT FP16 (lijing_v25_core_960x544_fp16.engine + v23_c48) on consecutive 30fps
raw 1920x1080 YUYV segments, producing:
  1. lab_test_orin_v25_3col.mp4 : [Raw 1080P | V25 1080P 1f | V25 1080P 5f ConfFusion] (1920x360 or 2880x540 @ 30fps)
  2. Keyframe full + 1:1 crop sheets comparing Raw, 5f NaiveAvg (ghosting), V25 1f, V25 5f, V23-c48.
  3. lab_test_orin_metrics.json : Per-segment Orin TRT latency, n_eff, hard_reject%, brightness stats.
"""

import argparse
import json
import os
import time

import cv2
import numpy as np

from infer_orin_v25 import TensorRTRunner, draw_banner
from v25_native1080p_mf import (
    Native1080P5FrameFusion,
    fuse_naive_5f_yuyv,
    unpack_yuyv_planes,
    yuv422_planes_to_rgb,
)


def read_frame_at(f_raw, idx, fsz=1920 * 1080 * 2):
    f_raw.seek(idx * fsz)
    buf = f_raw.read(fsz)
    return np.frombuffer(buf, dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yuyv", default="lab_test_live/video0_lab_test.yuyv")
    ap.add_argument("--v25_engine", default="models/lijing_v25_core_960x544_fp16.engine")
    ap.add_argument("--v23_engine", default="models/lijing_0lc009b2_v23_c48_960x544_fp16.engine")
    ap.add_argument("--out_dir", default="lab_test_live")
    ap.add_argument("--segments", default="10:100,250:370", help="Comma-separated start:end consecutive 30fps ranges")
    ap.add_argument("--keyframes", default="59,272,351", help="Comma-separated frame indices for 5-way sheets")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    fsz = 1920 * 1080 * 2
    n_total = os.path.getsize(args.yuyv) // fsz
    print("[Input] %s (%d frames)" % (args.yuyv, n_total), flush=True)

    v25_trt = TensorRTRunner(args.v25_engine)
    v23_trt = TensorRTRunner(args.v23_engine) if os.path.isfile(args.v23_engine) else None
    dummy = np.zeros((1080, 1920, 3), dtype=np.float32)
    for _ in range(3):
        v25_trt.infer_rgb_f32(dummy)

    fusion = Native1080P5FrameFusion(flow_preset="ultrafast", fast_orin=True)

    segs = []
    for part in args.segments.split(","):
        a, b = [int(x) for x in part.strip().split(":")]
        segs.append((max(0, a), min(n_total, b)))
    kf_set = set(int(x) for x in args.keyframes.split(",") if x.strip())

    # 3-column MP4: 3 x (640x360) = 1920x360 @ 30fps (clean crisp playback, small file!)
    mp4_path = os.path.join(args.out_dir, "lab_test_orin_v25_3col.mp4")
    vw = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1920, 360))

    gpu_ms_list, fus_ms_list, neff_list, hrej_list = [], [], [], []
    kf_reports = {}

    with open(args.yuyv, "rb") as f_raw:
        for s_idx, (a, b) in enumerate(segs):
            fusion.reset()
            print("[Segment %d] Rendering frames %d..%d (%d frames)..." % (s_idx, a, b - 1, b - a), flush=True)
            t_seg = time.perf_counter()
            for fi in range(a, b):
                raw_u8 = read_frame_at(f_raw, fi, fsz)
                y, cb, cr = unpack_yuyv_planes(raw_u8)
                rgb_1f = yuv422_planes_to_rgb(y, cb, cr)

                out_1f, _ = v25_trt.infer_rgb_f32(rgb_1f)
                fused_rgb, info = fusion.step_yuyv(raw_u8, timestamp_s=(fi - a) / 30.0)
                out_5f, gms = v25_trt.infer_rgb_f32(fused_rgb)

                if fi >= a + 4:
                    gpu_ms_list.append(gms)
                    fus_ms_list.append(info["elapsed_ms"])
                    neff_list.append(info["n_eff_mean"])
                    hrej_list.append(info["hard_reject_pct"])

                y_raw = float((0.299 * rgb_1f[..., 0] + 0.587 * rgb_1f[..., 1] + 0.114 * rgb_1f[..., 2]).mean())
                y_1f = float((0.299 * out_1f[..., 0] + 0.587 * out_1f[..., 1] + 0.114 * out_1f[..., 2]).mean())
                y_5f = float((0.299 * out_5f[..., 0] + 0.587 * out_5f[..., 1] + 0.114 * out_5f[..., 2]).mean())

                c1 = draw_banner(cv2.resize(rgb_1f, (640, 360), interpolation=cv2.INTER_AREA),
                                 "f=%03d Raw 1080P (Y=%.1f)" % (fi, y_raw), (0, 255, 255))
                c2 = draw_banner(cv2.resize(out_1f, (640, 360), interpolation=cv2.INTER_AREA),
                                 "V25 1080P 1f (Y=%.1f)" % y_1f, (0, 220, 255))
                c3 = draw_banner(cv2.resize(out_5f, (640, 360), interpolation=cv2.INTER_AREA),
                                 "V25 5f (Y=%.1f Neff=%.2f Rej=%.1f%%)" % (y_5f, info["n_eff_mean"], info["hard_reject_pct"]),
                                 (80, 255, 120))
                vw.write(np.concatenate([c1, c2, c3], axis=1))

                if fi in kf_set and fi >= 4:
                    # Also build 5f NaiveAvg + V23-c48 for exact ghosting & sharpness comparison!
                    burst5 = [read_frame_at(f_raw, fi - 4 + k, fsz) for k in range(5)]
                    rgb_naive = fuse_naive_5f_yuyv(burst5)
                    out_naive, _ = v25_trt.infer_rgb_f32(rgb_naive)
                    if v23_trt is not None:
                        o23, _ = v23_trt.infer_rgb_f32(fused_rgb)
                        out_v23 = cv2.resize(o23, (1920, 1080), interpolation=cv2.INTER_LINEAR)
                    else:
                        out_v23 = out_1f

                    # Save full-frame 3-col high-res preview (2880x540)
                    f_raw_t = draw_banner(cv2.resize(rgb_1f, (960, 540), interpolation=cv2.INTER_AREA),
                                          "f=%03d Raw 1080P Input (Y=%.1f)" % (fi, y_raw), (0, 255, 255))
                    f_1f_t = draw_banner(cv2.resize(out_1f, (960, 540), interpolation=cv2.INTER_AREA),
                                         "V25 1080P 1f (Y=%.1f)" % y_1f, (0, 220, 255))
                    f_5f_t = draw_banner(cv2.resize(out_5f, (960, 540), interpolation=cv2.INTER_AREA),
                                         "V25 1080P 5f ConfFusion (Y=%.1f Neff=%.2f Rej=%.1f%%)" % (
                                             y_5f, info["n_eff_mean"], info["hard_reject_pct"]
                                         ), (80, 255, 120))
                    p_full = os.path.join(args.out_dir, "kf_%03d_3col_full.png" % fi)
                    cv2.imwrite(p_full, np.concatenate([f_raw_t, f_1f_t, f_5f_t], axis=1))

                    # Save 1:1 1080P crop on active person/flashlight region (5 cols: Raw | 5f NaiveAvg | V25 1f | V25 5f | V23-c48)
                    if fi == 272:
                        cx, cy, cw, ch = 1040, 120, 560, 520  # person + oblique flashlight close-up on right
                    elif fi == 351:
                        cx, cy, cw, ch = 660, 160, 520, 540   # walking person center-left
                    else:
                        cx, cy, cw, ch = 720, 60, 560, 520    # walking person + flashlight center
                    crops = [
                        draw_banner(rgb_1f[cy:cy+ch, cx:cx+cw], "Raw 1f (1:1 1080P)", (0, 255, 255)),
                        draw_banner(out_naive[cy:cy+ch, cx:cx+cw], "5f NaiveAvg (Ghost!)", (80, 80, 255)),
                        draw_banner(out_1f[cy:cy+ch, cx:cx+cw], "V25 1080P 1f (1:1)", (0, 220, 255)),
                        draw_banner(out_5f[cy:cy+ch, cx:cx+cw], "V25 1080P 5f (1:1)", (80, 255, 120)),
                        draw_banner(out_v23[cy:cy+ch, cx:cx+cw], "5f + V23-c48", (255, 180, 180)),
                    ]
                    p_crop = os.path.join(args.out_dir, "kf_%03d_5way_1to1_crop.png" % fi)
                    cv2.imwrite(p_crop, np.concatenate(crops, axis=1))

                    # Measure ghost diff between 5f and 1f on person ROI vs NaiveAvg
                    y_o1 = 0.299 * out_1f[cy:cy+ch, cx:cx+cw, 0] + 0.587 * out_1f[cy:cy+ch, cx:cx+cw, 1] + 0.114 * out_1f[cy:cy+ch, cx:cx+cw, 2]
                    y_on = 0.299 * out_naive[cy:cy+ch, cx:cx+cw, 0] + 0.587 * out_naive[cy:cy+ch, cx:cx+cw, 1] + 0.114 * out_naive[cy:cy+ch, cx:cx+cw, 2]
                    y_o5 = 0.299 * out_5f[cy:cy+ch, cx:cx+cw, 0] + 0.587 * out_5f[cy:cy+ch, cx:cx+cw, 1] + 0.114 * out_5f[cy:cy+ch, cx:cx+cw, 2]
                    kf_reports[str(fi)] = {
                        "raw_mean_y": round(y_raw, 2),
                        "v25_1f_mean_y": round(y_1f, 2),
                        "v25_5f_mean_y": round(y_5f, 2),
                        "n_eff_mean": round(float(info["n_eff_mean"]), 2),
                        "hard_reject_pct": round(float(info["hard_reject_pct"]), 2),
                        "roi_p99_diff_naive_vs_1f": round(float(np.percentile(np.abs(y_on - y_o1), 99)), 2),
                        "roi_p99_diff_v25_5f_vs_1f": round(float(np.percentile(np.abs(y_o5 - y_o1), 99)), 2),
                    }
                    print("[KF %03d] saved full + 5-way crop | %s" % (fi, kf_reports[str(fi)]), flush=True)

            print("[Segment %d] done in %.1fs" % (s_idx, time.perf_counter() - t_seg), flush=True)

    vw.release()
    summary = {
        "mp4": mp4_path,
        "frames_rendered": sum(b - a for a, b in segs),
        "orin_v25_trt_gpu_ms_mean": round(float(np.mean(gpu_ms_list)), 2),
        "orin_v25_trt_gpu_fps": round(1000.0 / float(np.mean(gpu_ms_list)), 1),
        "orin_fusion_cpu_ms_mean": round(float(np.mean(fus_ms_list)), 1),
        "mean_n_eff": round(float(np.mean(neff_list)), 2),
        "mean_hard_reject_pct": round(float(np.mean(hrej_list)), 2),
        "keyframes": kf_reports,
    }
    p_json = os.path.join(args.out_dir, "lab_test_orin_metrics.json")
    with open(p_json, "w") as f:
        json.dump(summary, f, indent=2)
    print("[DONE] %s" % json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
