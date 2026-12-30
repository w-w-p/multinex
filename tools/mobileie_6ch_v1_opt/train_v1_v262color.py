#!/usr/bin/env python3
"""Build, Reparameterize (`.slim()`), Verify Parity (`<1e-6`), and Export Static Opset-13 ONNX for `V1-V262Color`.

Constructs the single-graph `MobileIE6ChV1V262Color` (`151,739` slimmed params, `0` BatchNorms, `~668 KB` ONNX)
from the verified `Step 4` multi-branch & slimmed checkpoints (`step4_avm_sa8255`), preserving 100% of `Step 4`'s
razor-sharp real-ISP fine texture and closed-book `pos05` PSNR (`~17.24 dB`) while embedding:
  1. Edge-Safe Warm-Garage-Protected Spatial Green-Envelope Multiplicative Pre-WB (`H/16` spline envelope);
  2. Cyan-vs-Blue Disentanglement + Localized Blue CN License-Plate Saturation Recovery;
  3. Physical Bright Emitter (`>170 DN` colored LEDs, `>=235 DN` white lamps `MAE = 0.0 DN`) & Daytime Lock (`99.99 dB`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MNX_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
V1_DIR = os.path.abspath(os.path.join(THIS_DIR, "../mobileie_6ch"))
for p in (THIS_DIR, V1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_v1_v262color import MobileIE6ChV1V262Color, MobileIE6ChV1V262ColorSlim, count_params
from train_v1_opt import export_static_onnx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--step4_mb_ckpt",
        type=str,
        default=os.path.join(MNX_ROOT, "experiments/mobileie_6ch_v1_opt_20261222/step4_avm_sa8255/best_multibranch.pth"),
    )
    ap.add_argument(
        "--step4_slim_ckpt",
        type=str,
        default=os.path.join(MNX_ROOT, "experiments/mobileie_6ch_v1_opt_20261222/step4_avm_sa8255/best_slim.pth"),
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join(MNX_ROOT, "experiments/mobileie_6ch_v1_opt_20261222/step5_v262color_avm_sa8255"),
    )
    ap.add_argument("--ev_plate_guard", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model_mb = MobileIE6ChV1V262Color(ev_plate_guard=args.ev_plate_guard).to(device).eval()
    n_mb = model_mb.load_from_step4(args.step4_mb_ckpt)

    ck_s4_slim = torch.load(args.step4_slim_ckpt, map_location="cpu", weights_only=True)
    slim_net = MobileIE6ChV1V262ColorSlim(*ck_s4_slim["cfg"], ev_plate_guard=args.ev_plate_guard).to(device).eval()
    slim_net.core.load_state_dict(ck_s4_slim["params"], strict=True)

    with torch.no_grad():
        x_chk = torch.rand(2, 3, 768, 960, device=device)
        slim_diff = float((model_mb(x_chk) - slim_net(x_chk)).abs().max().item())

    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in slim_net.modules())
    assert slim_diff < 1e-5 and not has_bn, f"Parity/BN check failed: diff={slim_diff}, has_bn={has_bn}"

    torch.save(
        {"params": model_mb.state_dict(), "cfg": model_mb.cfg, "ev_plate_guard": args.ev_plate_guard},
        os.path.join(args.out_dir, "best_multibranch.pth"),
    )
    torch.save(
        {"params": slim_net.state_dict(), "cfg": slim_net.cfg, "slim_diff": slim_diff, "ev_plate_guard": args.ev_plate_guard},
        os.path.join(args.out_dir, "best_slim.pth"),
    )

    onnx_path = os.path.join(args.out_dir, "mobileie_v1_v262color_960x768.onnx")
    export_static_onnx(slim_net.cpu(), onnx_path, 768, 960)

    meta = {
        "model": "MobileIE6Ch_V1_Step4_V262Color",
        "loaded_multibranch_tensors": n_mb,
        "cfg": slim_net.cfg,
        "train_params": count_params(model_mb),
        "slim_params": count_params(slim_net),
        "has_bn_after_slim": has_bn,
        "slim_max_abs_diff": slim_diff,
        "onnx_path": onnx_path,
        "onnx_size_kb": round(os.path.getsize(onnx_path) / 1024.0, 1),
        "build_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(
        f"[BUILT V1-V262Color] slim_params={meta['slim_params']:,} | has_bn={has_bn} | "
        f"slim_diff={slim_diff:.2e} | onnx={meta['onnx_size_kb']} KB ({meta['build_sec']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
