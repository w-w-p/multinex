#!/usr/bin/env python3
"""NVIDIA Orin TensorRT FP16 Runner for V25 Native 1080P 5-Frame Low-Light Enhancement.

Zero-Torch / Zero-PyCUDA: runs out-of-the-box on JetPack 5 (R35.4.1, TRT 8.5, CUDA 11.4, numpy 1.17)
and JetPack 6 (R36.x, TRT 8.6/10.x, CUDA 12.x).

Modes:
  - compare : Replays a raw 1920x1080 YUYV file OR captures N live V4L2 frames from /dev/videoX,
              runs V25-5f, V25-1f, V24-hf50 (540P), and V23-c48 (540P) via TRT FP16, reports
              exact latency/FPS & fallback gate verification on Orin, and saves visual sheets.
  - stream  : Continuous live/offline V25-5f (or V25-1f) inference with optional MP4 / PNG output.
"""

import argparse
import ctypes
import json
import os
import subprocess
import time

import cv2
import numpy as np

from v25_native1080p_mf import (
    Native1080P5FrameFusion,
    unpack_yuyv_planes,
    yuv422_planes_to_rgb,
)


class _CudaRT(object):
    H2D = 1
    D2H = 2

    def __init__(self):
        lib = None
        for cand in (
            "/usr/local/cuda/lib64/libcudart.so",
            "/usr/local/cuda/lib64/libcudart.so.11.0",
            "/usr/local/cuda/lib64/libcudart.so.12",
            "libcudart.so",
            "libcudart.so.11.0",
            "libcudart.so.12",
        ):
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("Could not load libcudart.so")
        self.lib = lib
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMalloc.restype = ctypes.c_int
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaFree.restype = ctypes.c_int
        self.lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        ]
        self.lib.cudaMemcpyAsync.restype = ctypes.c_int
        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamCreate.restype = ctypes.c_int
        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamSynchronize.restype = ctypes.c_int
        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamDestroy.restype = ctypes.c_int

    def check(self, err, msg):
        if err != 0:
            raise RuntimeError("CUDA error %d during %s" % (err, msg))

    def malloc(self, nbytes):
        ptr = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(ptr), nbytes), "cudaMalloc")
        return ptr

    def free(self, ptr):
        if ptr and ptr.value:
            self.lib.cudaFree(ptr)

    def create_stream(self):
        s = ctypes.c_void_p()
        self.check(self.lib.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
        return s

    def sync_stream(self, s):
        self.check(self.lib.cudaStreamSynchronize(s), "cudaStreamSynchronize")

    def memcpy_async(self, dst, src, nbytes, kind, stream):
        self.check(self.lib.cudaMemcpyAsync(dst, src, nbytes, kind, stream), "cudaMemcpyAsync")


class TensorRTRunner(object):
    """Zero-Torch TensorRT FP16 engine runner compatible with TRT 8.5 / 8.6 / 10.x."""

    def __init__(self, engine_path):
        import tensorrt as trt

        self.cudart = _CudaRT()
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine: %s" % engine_path)
        self.context = self.engine.create_execution_context()
        self.stream = self.cudart.create_stream()

        self.use_v3 = hasattr(self.engine, "num_io_tensors") and hasattr(self.context, "execute_async_v3")
        self.outputs = []
        if self.use_v3:
            n_io = int(self.engine.num_io_tensors)
            self.in_name = self.engine.get_tensor_name(0)
            self.in_shape = tuple(self.engine.get_tensor_shape(self.in_name))
            self.in_dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(self.in_name)))
            for idx in range(1, n_io):
                name = self.engine.get_tensor_name(idx)
                shape = tuple(self.engine.get_tensor_shape(name))
                dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
                h_buf = np.empty(shape, dtype=dtype)
                d_buf = self.cudart.malloc(h_buf.nbytes)
                self.outputs.append((name, shape, dtype, h_buf, d_buf))
        else:
            n_io = int(self.engine.num_bindings)
            self.in_shape = tuple(self.engine.get_binding_shape(0))
            self.in_dtype = np.dtype(trt.nptype(self.engine.get_binding_dtype(0)))
            for idx in range(1, n_io):
                name = self.engine.get_binding_name(idx)
                shape = tuple(self.engine.get_binding_shape(idx))
                dtype = np.dtype(trt.nptype(self.engine.get_binding_dtype(idx)))
                h_buf = np.empty(shape, dtype=dtype)
                d_buf = self.cudart.malloc(h_buf.nbytes)
                self.outputs.append((name, shape, dtype, h_buf, d_buf))

        self.h_in = np.empty(self.in_shape, dtype=self.in_dtype)
        self.d_in = self.cudart.malloc(self.h_in.nbytes)
        out_desc = ", ".join(["%s%s" % (o[0], o[1]) for o in self.outputs])
        print("[TRT] Loaded %s | v3=%s | in=%s(%s) outs=[%s]" % (
            os.path.basename(engine_path), self.use_v3, self.in_shape, self.in_dtype, out_desc
        ))

    def _exec_raw(self, inp_img):
        t0 = time.perf_counter()
        inp = np.ascontiguousarray((inp_img * (1.0 / 255.0)).transpose(2, 0, 1)[None, ...], dtype=self.in_dtype)
        np.copyto(self.h_in, inp)
        self.cudart.memcpy_async(self.d_in, self.h_in.ctypes.data, self.h_in.nbytes, _CudaRT.H2D, self.stream)
        if self.use_v3:
            self.context.set_tensor_address(self.in_name, int(self.d_in.value))
            for name, _, _, _, d_buf in self.outputs:
                self.context.set_tensor_address(name, int(d_buf.value))
            ok = self.context.execute_async_v3(stream_handle=int(self.stream.value))
        else:
            bindings = [int(self.d_in.value)] + [int(o[4].value) for o in self.outputs]
            ok = self.context.execute_async_v2(bindings=bindings, stream_handle=int(self.stream.value))
        if not ok:
            raise RuntimeError("TensorRT execute_async failed")
        for _, _, _, h_buf, d_buf in self.outputs:
            self.cudart.memcpy_async(h_buf.ctypes.data, d_buf, h_buf.nbytes, _CudaRT.D2H, self.stream)
        self.cudart.sync_stream(self.stream)
        gpu_ms = (time.perf_counter() - t0) * 1000.0
        arrs = {o[0]: o[3][0].astype(np.float32).transpose(1, 2, 0) for o in self.outputs}
        return arrs, gpu_ms

    def infer_rgb_f32(self, rgb_f32, detail_gain_1080=0.85, tau_hf_dn=1.6, detail_clip=0.16, shoulder_start=0.90):
        """Run inference on float32 RGB [H,W,3] in [0,255].

        For 2-output V25 Core engines (out_540, gain_540), applies exact native 1080P Wiener
        luma detail injection + highlight shoulder (bit-equivalent to V25Native1080PRecon).
        """
        eh, ew = self.in_shape[2], self.in_shape[3]
        h, w = rgb_f32.shape[:2]

        if len(self.outputs) >= 2 and eh == 544 and ew == 960 and h == 1080 and w == 1920:
            x_540 = cv2.resize(rgb_f32, (960, 540), interpolation=cv2.INTER_AREA)
            x_540_pad = cv2.copyMakeBorder(x_540, 0, 4, 0, 0, cv2.BORDER_REPLICATE)
            arrs, gpu_ms = self._exec_raw(x_540_pad)
            out_540 = np.clip(arrs["out_540"][:540, :960], 0.0, 1.0)
            gain_540 = arrs["gain_540"][:540, :960]

            base_1080 = cv2.resize(out_540, (1920, 1080), interpolation=cv2.INTER_LINEAR)
            gain_y_540 = 0.299 * gain_540[..., 0] + 0.587 * gain_540[..., 1] + 0.114 * gain_540[..., 2]
            gain_y_1080 = cv2.resize(gain_y_540, (1920, 1080), interpolation=cv2.INTER_LINEAR)

            y_1080 = (0.299 * rgb_f32[..., 0] + 0.587 * rgb_f32[..., 1] + 0.114 * rgb_f32[..., 2]) * (1.0 / 255.0)
            y_540 = (0.299 * x_540[..., 0] + 0.587 * x_540[..., 1] + 0.114 * x_540[..., 2]) * (1.0 / 255.0)
            y_low_1080 = cv2.resize(y_540, (1920, 1080), interpolation=cv2.INTER_LINEAR)
            hf_y = y_1080 - y_low_1080

            tau_sq = (tau_hf_dn / 255.0) ** 2
            hf_sq = hf_y * hf_y
            w_wiener = hf_sq / (hf_sq + tau_sq)
            hl_guard = np.clip((0.95 - y_low_1080) * 5.0, 0.0, 1.0)
            detail_y = np.clip(detail_gain_1080 * gain_y_1080 * hl_guard * w_wiener * hf_y, -detail_clip, detail_clip)

            out_lin = base_1080 + detail_y[..., None]
            s0 = float(shoulder_start)
            span = 1.0 - s0
            excess = np.maximum(0.0, out_lin - s0)
            out = np.minimum(out_lin, s0) + span * (excess / (excess + span))
            return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.float32), gpu_ms

        if h == eh and w == ew:
            inp_img = rgb_f32
            crop_h, crop_w = h, w
        elif eh == 544 and ew == 960:
            img_540 = cv2.resize(rgb_f32, (960, 540), interpolation=cv2.INTER_AREA) if (h != 540 or w != 960) else rgb_f32
            inp_img = cv2.copyMakeBorder(img_540, 0, 4, 0, 0, cv2.BORDER_REFLECT_101)
            crop_h, crop_w = 540, 960
        else:
            inp_img = cv2.resize(rgb_f32, (ew, eh), interpolation=cv2.INTER_AREA)
            crop_h, crop_w = eh, ew

        arrs, gpu_ms = self._exec_raw(inp_img)
        first_arr = next(iter(arrs.values()))
        out = np.clip(first_arr[:crop_h, :crop_w], 0.0, 1.0) * 255.0
        return out.astype(np.float32), gpu_ms

    def __del__(self):
        try:
            self.cudart.free(self.d_in)
            for o in self.outputs:
                self.cudart.free(o[4])
            self.cudart.lib.cudaStreamDestroy(self.stream)
        except Exception:
            pass


def capture_raw_yuyv_burst(dev_path, n_frames=16, w=1920, h=1080, tmp_yuyv="/tmp/orin_v25_live_burst.yuyv"):
    """Capture exact raw lossless YUYV burst from V4L2 device via v4l2-ctl (zero hidden CSC)."""
    cmd = [
        "v4l2-ctl",
        "-d", dev_path,
        "--set-fmt-video=width=%d,height=%d,pixelformat=YUYV" % (w, h),
        "--stream-mmap",
        "--stream-skip=3",
        "--stream-count=%d" % n_frames,
        "--stream-to=%s" % tmp_yuyv,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
    fsz = w * h * 2
    raw = np.fromfile(tmp_yuyv, dtype=np.uint8)
    n_got = raw.size // fsz
    if n_got < 1:
        raise RuntimeError("Captured 0 frames from %s" % dev_path)
    return raw[: n_got * fsz].reshape(n_got, fsz)


def load_raw_yuyv_file(path, max_frames=32, w=1920, h=1080):
    fsz = w * h * 2
    n_avail = os.path.getsize(path) // fsz
    n_use = min(max_frames, n_avail)
    raw = np.fromfile(path, dtype=np.uint8, count=n_use * fsz).reshape(n_use, fsz)
    return raw


def draw_banner(img_rgb_f32, text, color_bgr=(0, 255, 255)):
    bgr = np.ascontiguousarray(np.clip(img_rgb_f32[..., ::-1] + 0.5, 0, 255).astype(np.uint8))
    cv2.rectangle(bgr, (0, 0), (min(bgr.shape[1], len(text) * 11 + 18), 32), (0, 0, 0), -1)
    cv2.putText(bgr, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color_bgr, 2)
    return bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="/dev/videoX or path to .yuyv burst file")
    ap.add_argument("--v25_engine", default="models/lijing_v25_core_960x544_fp16.engine")
    ap.add_argument("--v24_engine", default="models/lijing_v24_c24_hf050_960x544_fp16.engine")
    ap.add_argument("--v23_engine", default="models/lijing_0lc009b2_v23_c48_960x544_fp16.engine")
    ap.add_argument("--mode", default="compare", choices=["compare", "v25_5f", "v25_1f"])
    ap.add_argument("--n_frames", type=int, default=16, help="Number of frames to capture/replay")
    ap.add_argument("--flow_preset", default="ultrafast", choices=["ultrafast", "fast", "medium"])
    ap.add_argument("--fast_orin", action="store_true", help="Half-scale weight estimation + native 1080P blending (much faster on Orin CPU)")
    ap.add_argument("--pixfmt", default="YUYV", choices=["YUYV", "UYVY"])
    ap.add_argument("--out_dir", default="outputs_v25_orin")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.source.startswith("/dev/video"):
        print("[Capture] Capturing %d raw 1920x1080 %s frames from %s..." % (args.n_frames, args.pixfmt, args.source))
        raw_frames = capture_raw_yuyv_burst(args.source, n_frames=args.n_frames)
    else:
        print("[Load] Reading up to %d frames from %s..." % (args.n_frames, args.source))
        raw_frames = load_raw_yuyv_file(args.source, max_frames=args.n_frames)
    n_frames = raw_frames.shape[0]
    print("[Data] Loaded %d frames of shape 1920x1080 (%s)" % (n_frames, args.pixfmt))

    v25_trt = TensorRTRunner(args.v25_engine)
    v24_trt = TensorRTRunner(args.v24_engine) if (args.mode == "compare" and os.path.isfile(args.v24_engine)) else None
    v23_trt = TensorRTRunner(args.v23_engine) if (args.mode == "compare" and os.path.isfile(args.v23_engine)) else None

    # Warmup TRT engine
    dummy_rgb = np.zeros((1080, 1920, 3), dtype=np.float32)
    for _ in range(5):
        v25_trt.infer_rgb_f32(dummy_rgb)

    fusion = Native1080P5FrameFusion(flow_preset=args.flow_preset, fast_orin=args.fast_orin)
    v25_gpu_ms_list = []
    fusion_ms_list = []
    neff_list = []

    last_raw_rgb = None
    last_v25_1f = None
    last_v25_5f = None
    last_v24_540 = None
    last_v23_540 = None
    last_info = None

    # Verify fallback gate directly on Orin TRT FP16!
    y0, cb0, cr0 = unpack_yuyv_planes(raw_frames[0], pixfmt=args.pixfmt)
    rgb0 = yuv422_planes_to_rgb(y0, cb0, cr0)
    out0_1f, _ = v25_trt.infer_rgb_f32(rgb0)

    fusion.reset()
    v25_gpu_ms_list = []
    fusion_ms_list = []
    neff_list = []
    first_frame_diff = None
    v24_ms = 0.0
    v23_ms = 0.0

    for i in range(n_frames):
        raw_i = raw_frames[i]
        yi, cbi, cri = unpack_yuyv_planes(raw_i, pixfmt=args.pixfmt)
        rgb_1f = yuv422_planes_to_rgb(yi, cbi, cri)

        if args.mode == "v25_1f":
            out_1f, gms = v25_trt.infer_rgb_f32(rgb_1f)
            v25_gpu_ms_list.append(gms)
            last_raw_rgb, last_v25_1f, last_v25_5f = rgb_1f, out_1f, out_1f
            continue

        fused_rgb, info = fusion.step_yuyv(raw_i, pixfmt=args.pixfmt, timestamp_s=i / 30.0)
        out_5f, gms = v25_trt.infer_rgb_f32(fused_rgb)

        if i == 0:
            first_frame_diff = float(np.max(np.abs(out_5f - out0_1f)))
        if i >= 4:
            fusion_ms_list.append(info["elapsed_ms"])
            v25_gpu_ms_list.append(gms)
            neff_list.append(info["n_eff_mean"])

        if i == n_frames - 1:
            last_raw_rgb = rgb_1f
            last_v25_5f = out_5f
            last_info = info
            last_v25_1f, _ = v25_trt.infer_rgb_f32(rgb_1f)
            if v24_trt is not None:
                o24, g24 = v24_trt.infer_rgb_f32(rgb_1f)
                last_v24_540 = cv2.resize(o24, (1920, 1080), interpolation=cv2.INTER_LINEAR)
                v24_ms = g24
            else:
                v24_ms = 0.0
            if v23_trt is not None:
                o23, g23 = v23_trt.infer_rgb_f32(rgb_1f)
                last_v23_540 = cv2.resize(o23, (1920, 1080), interpolation=cv2.INTER_LINEAR)
                v23_ms = g23
            else:
                v23_ms = 0.0

    # Also test force_reject fallback on final frame
    rgb_rej, _ = fusion.step_yuyv(raw_frames[-1], pixfmt=args.pixfmt, timestamp_s=n_frames / 30.0, force_reject=True)
    out_rej, _ = v25_trt.infer_rgb_f32(rgb_rej)
    force_reject_diff = float(np.max(np.abs(out_rej - last_v25_1f)))

    def mean_y(rgb):
        return float((0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).mean())

    # Save visual outputs
    tag = os.path.basename(args.source).replace(".", "_")
    cv2.imwrite(os.path.join(args.out_dir, "%s_v25_5f_1080p.png" % tag),
                np.clip(last_v25_5f[..., ::-1] + 0.5, 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(args.out_dir, "%s_v25_1f_1080p.png" % tag),
                np.clip(last_v25_1f[..., ::-1] + 0.5, 0, 255).astype(np.uint8))

    # 3-column full-frame comparison (each 960x540): Raw 1f | V25 1f | V25 5f
    t_raw = draw_banner(cv2.resize(last_raw_rgb, (960, 540), interpolation=cv2.INTER_AREA),
                        "Raw 1080P Input (Y=%.1f)" % mean_y(last_raw_rgb), (0, 255, 255))
    t_1f = draw_banner(cv2.resize(last_v25_1f, (960, 540), interpolation=cv2.INTER_AREA),
                       "V25 1080P 1f (Y=%.1f)" % mean_y(last_v25_1f), (0, 220, 255))
    t_5f = draw_banner(cv2.resize(last_v25_5f, (960, 540), interpolation=cv2.INTER_AREA),
                       "V25 1080P 5f Fusion (Y=%.1f, Neff=%.2f)" % (mean_y(last_v25_5f), last_info["n_eff_mean"] if last_info else 1.0),
                       (80, 255, 120))
    grid3 = np.concatenate([t_raw, t_1f, t_5f], axis=1)
    p_grid3 = os.path.join(args.out_dir, "%s_3col_raw_v25_1f_5f.png" % tag)
    cv2.imwrite(p_grid3, grid3)

    # Center 1:1 1080P crop comparison across Raw | V24-hf50 | V23-c48 | V25-1f | V25-5f
    cx, cy, cw, ch = 640, 340, 640, 400
    crop_tiles = [
        draw_banner(np.clip(last_raw_rgb[cy:cy+ch, cx:cx+cw] * 4.0, 0, 255), "Raw 1f *4x (1:1 1080P)", (0, 255, 255)),
        draw_banner(last_v25_1f[cy:cy+ch, cx:cx+cw], "V25 1080P 1f (1:1)", (0, 220, 255)),
        draw_banner(last_v25_5f[cy:cy+ch, cx:cx+cw], "V25 1080P 5f (1:1)", (80, 255, 120)),
    ]
    if last_v24_540 is not None:
        crop_tiles.append(draw_banner(last_v24_540[cy:cy+ch, cx:cx+cw], "V24-hf50 540P->1080P", (255, 220, 120)))
    if last_v23_540 is not None:
        crop_tiles.append(draw_banner(last_v23_540[cy:cy+ch, cx:cx+cw], "V23-c48 540P->1080P", (255, 180, 180)))
    p_crop = os.path.join(args.out_dir, "%s_center_1to1_crops.png" % tag)
    cv2.imwrite(p_crop, np.concatenate(crop_tiles, axis=1))

    report = {
        "source": args.source,
        "n_frames": int(n_frames),
        "flow_preset": args.flow_preset,
        "v25_trt_gpu_ms_mean": round(float(np.mean(v25_gpu_ms_list)), 2) if v25_gpu_ms_list else 0.0,
        "v25_trt_gpu_fps": round(1000.0 / float(np.mean(v25_gpu_ms_list)), 1) if v25_gpu_ms_list else 0.0,
        "fusion_5f_cpu_ms_mean": round(float(np.mean(fusion_ms_list)), 2) if fusion_ms_list else 0.0,
        "total_v25_5f_ms_mean": round(float(np.mean(v25_gpu_ms_list) + np.mean(fusion_ms_list)), 2) if (v25_gpu_ms_list and fusion_ms_list) else 0.0,
        "v24_540p_trt_ms": round(float(v24_ms), 2) if args.mode == "compare" else 0.0,
        "v23_540p_trt_ms": round(float(v23_ms), 2) if args.mode == "compare" else 0.0,
        "mean_n_eff": round(float(np.mean(neff_list)), 2) if neff_list else 1.0,
        "raw_mean_y": round(mean_y(last_raw_rgb), 2),
        "v25_1f_mean_y": round(mean_y(last_v25_1f), 2),
        "v25_5f_mean_y": round(mean_y(last_v25_5f), 2),
        "orin_first_frame_max_diff_dn": round(first_frame_diff, 4) if first_frame_diff is not None else 0.0,
        "orin_force_reject_max_diff_dn": round(force_reject_diff, 4),
        "outputs": {"grid3": p_grid3, "crops": p_crop},
    }
    p_json = os.path.join(args.out_dir, "%s_orin_bench.json" % tag)
    with open(p_json, "w") as f:
        json.dump(report, f, indent=2)
    print("[Orin Report] %s" % json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
