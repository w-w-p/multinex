#!/usr/bin/env python3
"""Benchmark Multinex & Multinex-Nano: Params, FLOPs/MACs, Latency/FPS, and NET GPU/CPU usage.

All GPU/CPU resource metrics explicitly subtract the pre-load / idle baseline
so startup/context overhead is never mixed into model usage.
"""
import argparse
import gc
import importlib.util
import os
import subprocess
import sys
import threading
import time
import types
import yaml
import torch
from torch.utils.flop_counter import FlopCounterMode

MNX_ROOT = os.path.dirname(os.path.abspath(__file__))


def load_module_from_file(mod_name, file_path):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_model(variant: str):
    archs_dir = os.path.join(MNX_ROOT, "basicsr/models/archs")
    if "mnx_pkg" not in sys.modules:
        pkg = types.ModuleType("mnx_pkg")
        pkg.__path__ = [archs_dir]
        sys.modules["mnx_pkg"] = pkg
    load_module_from_file("mnx_pkg.layers", os.path.join(archs_dir, "layers.py"))
    load_module_from_file("mnx_pkg.arch_util", os.path.join(archs_dir, "arch_util.py"))

    if variant == "multinex":
        arch_mod = load_module_from_file("mnx_pkg.Multinex", os.path.join(archs_dir, "Multinex_arch.py"))
        opt_path = os.path.join(MNX_ROOT, "Options/Multinex_LOL-v2-real.yaml")
        cls = arch_mod.Multinex
    elif variant == "multinex-nano":
        arch_mod = load_module_from_file("mnx_pkg.MultinexNano", os.path.join(archs_dir, "MultinexNano_arch.py"))
        opt_path = os.path.join(MNX_ROOT, "Options/Multinex-Nano_LOL-v2-real.yaml")
        cls = arch_mod.MultinexNano
    else:
        raise ValueError(f"Unknown variant: {variant}")

    with open(opt_path, "r") as f:
        cfg = yaml.safe_load(f)["network_g"]
    cfg.pop("type", None)
    cfg.pop("arch_module", None)

    # Suppress print during _fit_param_budget
    devnull = open(os.devnull, "w")
    old_stdout = sys.stdout
    sys.stdout = devnull
    try:
        model = cls(**cfg)
    finally:
        sys.stdout = old_stdout
        devnull.close()

    model.eval()
    return model


def get_rss_mb() -> float:
    """Current process RSS in MB from /proc/self/status."""
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def read_cpu_times():
    """Return (total, idle) jiffies from /proc/stat."""
    with open("/proc/stat", "r") as f:
        parts = f.readline().split()[1:]
    vals = [int(x) for x in parts]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return sum(vals), idle


def sample_system_cpu_pct(duration: float = 0.5) -> float:
    t1, i1 = read_cpu_times()
    time.sleep(duration)
    t2, i2 = read_cpu_times()
    dt = max(1, t2 - t1)
    di = i2 - i1
    return 100.0 * (1.0 - di / dt)


def query_nvml_or_smi(gpu_index: int = 0):
    """Return (vram_used_mb, gpu_util_pct) or (None, None)."""
    try:
        import pynvml  # type: ignore
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        return mem.used / (1024.0 ** 2), float(util.gpu)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode().strip()
        mem_s, util_s = [x.strip() for x in out.split(",")]
        return float(mem_s), float(util_s)
    except Exception:
        return None, None


class ResourceMonitor:
    """Background sampler for GPU util/VRAM and CPU util/RSS during inference."""

    def __init__(self, use_cuda: bool, gpu_index: int = 0, interval: float = 0.05):
        self.use_cuda = use_cuda
        self.gpu_index = gpu_index
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.gpu_utils = []
        self.gpu_mems = []
        self.cpu_utils = []
        self.rss_mbs = []

    def _run(self):
        t_prev, i_prev = read_cpu_times()
        while not self._stop.is_set():
            time.sleep(self.interval)
            t_cur, i_cur = read_cpu_times()
            dt = max(1, t_cur - t_prev)
            self.cpu_utils.append(100.0 * (1.0 - (i_cur - i_prev) / dt))
            t_prev, i_prev = t_cur, i_cur
            self.rss_mbs.append(get_rss_mb())
            if self.use_cuda:
                mem, util = query_nvml_or_smi(self.gpu_index)
                if mem is not None:
                    self.gpu_mems.append(mem)
                if util is not None:
                    self.gpu_utils.append(util)

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def measure_flops(model: torch.nn.Module, h: int, w: int):
    """Exact FLOPs using PyTorch FlopCounterMode (1 MAC = 2 FLOPs)."""
    x = torch.randn(1, 3, h, w)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            _ = model(x)
    total_flops = fc.get_total_flops()
    return total_flops


def benchmark_single(
    variant: str,
    resolutions,
    device: torch.device,
    use_fp16: bool,
    warmup: int,
    iters: int,
    min_seconds: float,
):
    use_cuda = device.type == "cuda"
    print(f"\n==================== {variant} ({device.type.upper()}{' FP16' if (use_cuda and use_fp16) else ' FP32'}) ====================")

    # 1. Measure clean baseline BEFORE loading model
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        base_alloc_mb = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
        base_resv_mb = torch.cuda.memory_reserved(device) / (1024.0 ** 2)
        base_nvml_mem, base_nvml_util = query_nvml_or_smi(device.index or 0)
    else:
        base_alloc_mb = base_resv_mb = 0.0
        base_nvml_mem = base_nvml_util = None

    base_rss_mb = get_rss_mb()
    base_cpu_pct = sample_system_cpu_pct(0.5)

    # 2. Load model and measure NET weight footprint
    model = build_model(variant)
    params = sum(p.numel() for p in model.parameters())
    if use_cuda:
        model = model.to(device)
        if use_fp16:
            model = model.half()
        torch.cuda.synchronize(device)
        after_load_alloc_mb = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
        net_weights_vram_mb = max(0.0, after_load_alloc_mb - base_alloc_mb)
    else:
        net_weights_vram_mb = 0.0

    net_weights_rss_mb = max(0.0, get_rss_mb() - base_rss_mb)

    print(f"Params: {params:,} ({params / 1e3:.2f} K) | "
          f"Baseline CPU: {base_cpu_pct:.1f}%, Baseline RSS: {base_rss_mb:.1f} MB"
          + (f", Baseline GPU VRAM(driver): {base_nvml_mem:.1f} MB, GPU Util: {base_nvml_util:.1f}%"
             if base_nvml_mem is not None else ""))
    if use_cuda:
        print(f"Net Model Weights VRAM: {net_weights_vram_mb:.3f} MB (excluding CUDA context baseline {base_alloc_mb:.2f} MB)")
    else:
        print(f"Net Model Weights RAM (RSS delta): {net_weights_rss_mb:.2f} MB")

    header = (
        f"{'Resolution':>11} | {'GFLOPs':>8} | {'GMACs':>8} | {'Latency(ms)':>11} | {'FPS':>8} | "
        f"{'Net Act VRAM(MB)':>16} | {'Net Total VRAM(MB)':>18} | {'Net GPU Util(%)':>15} | "
        f"{'Net CPU(%)':>10} | {'Net RAM(MB)':>11}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    cpu_model_for_flops = build_model(variant)

    for (w, h) in resolutions:
        # Exact FLOPs on CPU model
        flops = measure_flops(cpu_model_for_flops, h, w)
        gflops = flops / 1e9
        gmacs = gflops / 2.0

        # Prepare input tensor
        dtype = torch.float16 if (use_cuda and use_fp16) else torch.float32
        x = torch.randn(1, 3, h, w, device=device, dtype=dtype)

        # Warmup
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(x)
            if use_cuda:
                torch.cuda.synchronize(device)

        # Reset peak stats right before timed loop
        if use_cuda:
            torch.cuda.synchronize(device)
            pre_fwd_alloc_mb = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
            torch.cuda.reset_peak_memory_stats(device)
        else:
            pre_fwd_alloc_mb = 0.0

        mon = ResourceMonitor(use_cuda=use_cuda, gpu_index=(device.index or 0))
        mon.start()

        # Run at least `iters` iterations AND at least `min_seconds` so utilization sampling is stable
        n_runs = 0
        if use_cuda:
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            total_gpu_ms = 0.0
            t_wall0 = time.perf_counter()
            with torch.no_grad():
                while n_runs < iters or (time.perf_counter() - t_wall0) < min_seconds:
                    start_ev.record()
                    _ = model(x)
                    end_ev.record()
                    torch.cuda.synchronize(device)
                    total_gpu_ms += start_ev.elapsed_time(end_ev)
                    n_runs += 1
            avg_ms = total_gpu_ms / n_runs
        else:
            t0 = time.perf_counter()
            with torch.no_grad():
                while n_runs < iters or (time.perf_counter() - t0) < min_seconds:
                    _ = model(x)
                    n_runs += 1
            avg_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

        mon.stop()
        fps = 1000.0 / avg_ms

        if use_cuda:
            peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            net_act_vram_mb = max(0.0, peak_alloc_mb - pre_fwd_alloc_mb)
            net_total_vram_mb = max(0.0, peak_alloc_mb - base_alloc_mb)
            if mon.gpu_utils and base_nvml_util is not None:
                net_gpu_util = max(0.0, sum(mon.gpu_utils) / len(mon.gpu_utils) - base_nvml_util)
                gpu_util_str = f"{net_gpu_util:15.1f}"
            else:
                gpu_util_str = f"{'N/A':>15}"
        else:
            net_act_vram_mb = 0.0
            net_total_vram_mb = 0.0
            gpu_util_str = f"{'N/A':>15}"

        net_cpu_pct = max(0.0, (sum(mon.cpu_utils) / len(mon.cpu_utils) - base_cpu_pct)) if mon.cpu_utils else 0.0
        net_ram_mb = max(0.0, (max(mon.rss_mbs) - base_rss_mb)) if mon.rss_mbs else 0.0

        print(
            f"{f'{w}x{h}':>11} | {gflops:8.2f} | {gmacs:8.2f} | {avg_ms:11.2f} | {fps:8.1f} | "
            f"{net_act_vram_mb:16.2f} | {net_total_vram_mb:18.2f} | {gpu_util_str} | "
            f"{net_cpu_pct:10.1f} | {net_ram_mb:11.2f}"
        )

        del x
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    del model, cpu_model_for_flops
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--fp16", action="store_true", help="Benchmark FP16 on CUDA")
    parser.add_argument("--variants", nargs="+", default=["multinex", "multinex-nano"])
    parser.add_argument(
        "--resolutions",
        nargs="+",
        default=["256x256", "640x480", "960x768", "1280x720", "1920x1080"],
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--min-seconds", type=float, default=1.0)
    args = parser.parse_args()

    resolutions = []
    for r in args.resolutions:
        w, h = r.lower().split("x")
        resolutions.append((int(w), int(h)))

    if args.device == "auto":
        device = torch.device("cpu")
        if torch.cuda.is_available():
            try:
                _ = torch.zeros(1, device="cuda") + 1
                torch.cuda.synchronize()
                device = torch.device("cuda")
            except Exception as e:
                print(f"[WARN] CUDA detected ({torch.cuda.get_device_name(0)}), but kernel execution failed: {e}")
                print("[WARN] Falling back to CPU for runtime benchmark (FLOPs/MACs are hardware-independent).")
    else:
        device = torch.device(args.device)

    for v in args.variants:
        benchmark_single(
            variant=v,
            resolutions=resolutions,
            device=device,
            use_fp16=args.fp16,
            warmup=args.warmup,
            iters=args.iters,
            min_seconds=args.min_seconds,
        )


if __name__ == "__main__":
    main()
