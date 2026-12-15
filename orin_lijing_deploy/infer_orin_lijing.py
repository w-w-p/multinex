#!/usr/bin/env python3
"""NVIDIA Orin real-time & offline inference for Lijing 0LC009B2 (ISX031 + MAX9295A, FOV 195°) low-light enhancement.

Zero-Torch / Zero-PyCUDA TensorRT FP16 Runner:
  Uses native JetPack `tensorrt` + `ctypes` (`libcudart.so`) + `cv2` + `numpy`, so it runs
  out-of-the-box on NVIDIA Orin JetPack 6 (R36.x, TensorRT 8.6/10.x) with zero extra pip packages!

Supports:
  - Backends : TensorRT FP16 (.engine, preferred on Orin) | optional PyTorch (.pth) fallback
  - Inputs   : Live V4L2 /dev/video0..3 (YUYV or UYVY, 1920x1080@30fps, Full-Range BT.601)
               Offline .yuyv / .uyvy raw burst files
               Image folder (.png / .jpg)
  - Auto 32x reflect padding (960x540 -> 960x544 -> 960x540) for 16:9 1080p streams.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import importlib.util
import os
import time
from typing import Tuple

import cv2
import numpy as np


def yuv422_to_rgb_bt601_full(raw_u8: np.ndarray, w: int, h: int, pixfmt: str = "YUYV") -> np.ndarray:
    """8-bit YUV 4:2:2 (YUYV or UYVY) -> BT.601 Full-Range [0, 255] float32 RGB."""
    buf = raw_u8.reshape(h, w // 2, 4).astype(np.float32)
    Y = np.empty((h, w), dtype=np.float32)
    if pixfmt.upper() == "YUYV":
        Y[:, 0::2] = buf[:, :, 0]
        Y[:, 1::2] = buf[:, :, 2]
        U = np.repeat(buf[:, :, 1], 2, axis=1) - 128.0
        V = np.repeat(buf[:, :, 3], 2, axis=1) - 128.0
    else:
        U = np.repeat(buf[:, :, 0], 2, axis=1) - 128.0
        Y[:, 0::2] = buf[:, :, 1]
        V = np.repeat(buf[:, :, 2], 2, axis=1) - 128.0
        Y[:, 1::2] = buf[:, :, 3]
    R = np.clip(Y + 1.402 * V, 0.0, 255.0)
    G = np.clip(Y - 0.344136 * U - 0.714136 * V, 0.0, 255.0)
    B = np.clip(Y + 1.772 * U, 0.0, 255.0)
    return np.stack([R, G, B], axis=-1)


def pad_to_mult32(img_f32: np.ndarray) -> Tuple[np.ndarray, int, int]:
    h, w = img_f32.shape[:2]
    ph = (32 - h % 32) % 32
    pw = (32 - w % 32) % 32
    if ph == 0 and pw == 0:
        return img_f32, h, w
    padded = cv2.copyMakeBorder(img_f32, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    return padded, h, w


class _CudaRT:
    """Minimal ctypes wrapper around libcudart.so for zero-dependency TensorRT execution on Orin."""

    H2D = 1
    D2H = 2

    def __init__(self):
        lib = None
        for cand in (
            "/usr/local/cuda/lib64/libcudart.so",
            "/usr/local/cuda/lib64/libcudart.so.12",
            "libcudart.so",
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

    def check(self, err: int, msg: str):
        if err != 0:
            raise RuntimeError(f"CUDA error {err} during {msg}")

    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(ptr), nbytes), "cudaMalloc")
        return ptr

    def free(self, ptr: ctypes.c_void_p):
        if ptr and ptr.value:
            self.lib.cudaFree(ptr)

    def create_stream(self) -> ctypes.c_void_p:
        s = ctypes.c_void_p()
        self.check(self.lib.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
        return s

    def sync_stream(self, s: ctypes.c_void_p):
        self.check(self.lib.cudaStreamSynchronize(s), "cudaStreamSynchronize")

    def memcpy_async(self, dst, src, nbytes: int, kind: int, stream: ctypes.c_void_p):
        self.check(self.lib.cudaMemcpyAsync(dst, src, nbytes, kind, stream), "cudaMemcpyAsync")


class TensorRTRunner:
    """Zero-Torch / Zero-PyCUDA TensorRT FP16 runner via ctypes libcudart (TRT 8.x & 10.x)."""

    def __init__(self, engine_path: str):
        import tensorrt as trt

        self.cudart = _CudaRT()
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = self.cudart.create_stream()

        self.use_v3 = hasattr(self.engine, "num_io_tensors") and hasattr(self.context, "execute_async_v3")
        if self.use_v3:
            self.in_name = self.engine.get_tensor_name(0)
            self.out_name = self.engine.get_tensor_name(1)
            self.in_shape = tuple(self.engine.get_tensor_shape(self.in_name))
            self.out_shape = tuple(self.engine.get_tensor_shape(self.out_name))
            self.in_dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(self.in_name)))
            self.out_dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(self.out_name)))
        else:
            self.in_shape = tuple(self.engine.get_binding_shape(0))
            self.out_shape = tuple(self.engine.get_binding_shape(1))
            self.in_dtype = np.dtype(trt.nptype(self.engine.get_binding_dtype(0)))
            self.out_dtype = np.dtype(trt.nptype(self.engine.get_binding_dtype(1)))

        self.h_in = np.empty(self.in_shape, dtype=self.in_dtype)
        self.h_out = np.empty(self.out_shape, dtype=self.out_dtype)
        self.d_in = self.cudart.malloc(self.h_in.nbytes)
        self.d_out = self.cudart.malloc(self.h_out.nbytes)
        print(
            f"[TRT] Loaded {engine_path} | v3={self.use_v3} | "
            f"in={self.in_shape}({self.in_dtype}) out={self.out_shape}({self.out_dtype})"
        )

    def infer(self, rgb_pad_f32: np.ndarray) -> np.ndarray:
        inp = np.ascontiguousarray((rgb_pad_f32 / 255.0).transpose(2, 0, 1)[None, ...], dtype=self.in_dtype)
        np.copyto(self.h_in, inp)
        self.cudart.memcpy_async(self.d_in, self.h_in.ctypes.data, self.h_in.nbytes, _CudaRT.H2D, self.stream)
        if self.use_v3:
            self.context.set_tensor_address(self.in_name, int(self.d_in.value))
            self.context.set_tensor_address(self.out_name, int(self.d_out.value))
            ok = self.context.execute_async_v3(stream_handle=int(self.stream.value))
        else:
            ok = self.context.execute_async_v2(
                bindings=[int(self.d_in.value), int(self.d_out.value)], stream_handle=int(self.stream.value)
            )
        if not ok:
            raise RuntimeError("TensorRT execute_async failed")
        self.cudart.memcpy_async(self.h_out.ctypes.data, self.d_out, self.h_out.nbytes, _CudaRT.D2H, self.stream)
        self.cudart.sync_stream(self.stream)
        out = np.clip(self.h_out[0].astype(np.float32), 0.0, 1.0).transpose(1, 2, 0) * 255.0
        return out

    def __del__(self):
        try:
            self.cudart.free(self.d_in)
            self.cudart.free(self.d_out)
            self.cudart.lib.cudaStreamDestroy(self.stream)
        except Exception:
            pass


class PyTorchRunner:
    """Optional PyTorch FP16/FP32 runner (fallback when running without TensorRT)."""

    def __init__(self, ckpt_path: str, arch_py: str, fp16: bool = True):
        import torch

        self.torch = torch
        spec = importlib.util.spec_from_file_location("MultinexV2_arch", arch_py)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = bool(fp16 and self.device.type == "cuda")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        arch = ckpt.get(
            "arch",
            "v24" if any(k.startswith("illum_head") or k.startswith("global_fc") for k in sd)
            else ("v23" if any(k.startswith("hf_in") or k.startswith("bot_ctx") for k in sd) else "v2"),
        ) if isinstance(ckpt, dict) else "v2"
        base_ch = int(ckpt.get("base_ch", sd["enc1_1.conv.weight"].shape[0])) if isinstance(ckpt, dict) else int(sd["enc1_1.conv.weight"].shape[0])

        model_cls = {"v2": mod.MultinexV2, "v23": mod.MultinexV23, "v24": mod.MultinexV24}[arch]
        model = model_cls(in_ch=3, out_ch=3, base_ch=base_ch)
        if ckpt.get("bn_folded", False):
            mod.fold_bn_into_conv(model)
        model.load_state_dict(sd, strict=True)
        model.eval()
        mod.fold_bn_into_conv(model)
        if self.use_fp16:
            model = model.half()
        self.model = model.to(self.device)
        print(f"[PyTorch] Loaded {model_cls.__name__}(base_ch={base_ch}) on {self.device} fp16={self.use_fp16}")

    def infer(self, rgb_pad_f32: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            t = torch.from_numpy((rgb_pad_f32 / 255.0).transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(self.device)
            if self.use_fp16:
                t = t.half()
            out = self.model(t)[0].float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0
        return out.astype(np.float32)


def make_side_by_side(inp_rgb: np.ndarray, out_rgb: np.ndarray, label_right: str) -> np.ndarray:
    a = np.ascontiguousarray(np.clip(inp_rgb + 0.5, 0, 255).astype(np.uint8))
    b = np.ascontiguousarray(np.clip(out_rgb + 0.5, 0, 255).astype(np.uint8))
    y_a = 0.299 * inp_rgb[..., 0] + 0.587 * inp_rgb[..., 1] + 0.114 * inp_rgb[..., 2]
    y_b = 0.299 * out_rgb[..., 0] + 0.587 * out_rgb[..., 1] + 0.114 * out_rgb[..., 2]
    cv2.rectangle(a, (0, 0), (300, 28), (0, 0, 0), -1)
    cv2.putText(a, f"Raw Input (Y={y_a.mean():.1f})", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.rectangle(b, (0, 0), (460, 28), (0, 0, 0), -1)
    cv2.putText(b, f"{label_right} (Y={y_b.mean():.1f})", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 255, 120), 2)
    return np.concatenate([a, b], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="", help="TensorRT FP16 .engine path (preferred on Orin)")
    ap.add_argument("--ckpt", default="", help="PyTorch .pth checkpoint (fallback if no .engine)")
    ap.add_argument("--arch_py", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "MultinexV2_arch.py"))
    ap.add_argument("--v4l2", default="", help="Live V4L2 device, e.g. /dev/video0")
    ap.add_argument("--yuyv", default="", help="Offline raw YUYV/UYVY file")
    ap.add_argument("--input_dir", default="", help="Offline PNG/JPG directory")
    ap.add_argument("--pixfmt", default="YUYV", choices=["YUYV", "UYVY"])
    ap.add_argument("--src_w", type=int, default=1920)
    ap.add_argument("--src_h", type=int, default=1080)
    ap.add_argument("--work_w", type=int, default=960)
    ap.add_argument("--work_h", type=int, default=540)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--out_video", default="", help="Optional side-by-side MP4 output path")
    ap.add_argument("--max_frames", type=int, default=50)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    if not args.label:
        args.label = os.path.splitext(os.path.basename(args.engine or args.ckpt))[0]

    if args.engine:
        runner = TensorRTRunner(args.engine)
    elif args.ckpt:
        arch_py = args.arch_py
        if not os.path.isfile(arch_py):
            arch_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "basicsr/models/archs/MultinexV2_arch.py")
        runner = PyTorchRunner(args.ckpt, arch_py, fp16=True)
    else:
        raise SystemExit("Must specify --engine or --ckpt")

    os.makedirs(args.out_dir, exist_ok=True)
    writer = None
    infer_times = []

    def process_frame(idx: int, rgb_src_f32: np.ndarray, stem: str):
        nonlocal writer
        if rgb_src_f32.shape[1] != args.work_w or rgb_src_f32.shape[0] != args.work_h:
            rgb_work = cv2.resize(rgb_src_f32, (args.work_w, args.work_h), interpolation=cv2.INTER_AREA)
        else:
            rgb_work = rgb_src_f32
        rgb_pad, oh, ow = pad_to_mult32(rgb_work)
        t0 = time.perf_counter()
        out_pad = runner.infer(rgb_pad)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out_rgb = out_pad[:oh, :ow]
        if idx > 0:
            infer_times.append(dt_ms)

        sbs = make_side_by_side(rgb_work, out_rgb, args.label)
        if args.out_video:
            if writer is None:
                os.makedirs(os.path.dirname(os.path.abspath(args.out_video)), exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.out_video, fourcc, 30.0, (sbs.shape[1], sbs.shape[0]))
            writer.write(cv2.cvtColor(sbs, cv2.COLOR_RGB2BGR))
        else:
            cv2.imwrite(
                os.path.join(args.out_dir, f"{stem}_enh.png"),
                cv2.cvtColor(np.clip(out_rgb + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
            )
            cv2.imwrite(
                os.path.join(args.out_dir, f"{stem}_compare.jpg"),
                cv2.cvtColor(sbs, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 94],
            )

    if args.yuyv:
        fsz = args.src_w * args.src_h * 2
        n_total = min(args.max_frames, os.path.getsize(args.yuyv) // fsz)
        with open(args.yuyv, "rb") as f:
            for idx in range(n_total):
                raw = np.frombuffer(f.read(fsz), dtype=np.uint8)
                rgb = yuv422_to_rgb_bt601_full(raw, args.src_w, args.src_h, args.pixfmt)
                process_frame(idx, rgb, f"frame_{idx:04d}")
    elif args.input_dir:
        files = sorted(glob.glob(os.path.join(args.input_dir, "*.png")) + glob.glob(os.path.join(args.input_dir, "*.jpg")))[: args.max_frames]
        if not files:
            raise SystemExit(f"No PNG/JPG inputs found in {args.input_dir}")
        for idx, p in enumerate(files):
            bgr = cv2.imread(p)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
            process_frame(idx, rgb, os.path.splitext(os.path.basename(p))[0])
    elif args.v4l2:
        cap = cv2.VideoCapture(args.v4l2, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.src_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.src_h)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.pixfmt))
        if not cap.isOpened():
            raise SystemExit(f"Failed to open V4L2 device {args.v4l2}")
        for idx in range(args.max_frames):
            ok, raw = cap.read()
            if not ok:
                break
            rgb = yuv422_to_rgb_bt601_full(raw.ravel(), args.src_w, args.src_h, args.pixfmt)
            process_frame(idx, rgb, f"v4l2_{idx:04d}")
        cap.release()
    else:
        raise SystemExit("Must specify --v4l2, --yuyv, or --input_dir")

    if writer is not None:
        writer.release()
    if infer_times:
        mean_ms = float(np.mean(infer_times))
        print(f"[Perf] Processed {len(infer_times)+1} frames | mean_infer={mean_ms:.2f} ms ({1000.0/mean_ms:.1f} FPS)")


if __name__ == "__main__":
    main()
