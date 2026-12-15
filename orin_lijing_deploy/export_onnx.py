#!/usr/bin/env python3
"""Export MultinexV2 / V23 / V24 (BN-folded) to ONNX for NVIDIA Orin TensorRT FP16.

Usage:
  python export_onnx.py --ckpt ../pretrained_weights/avm/v23_c32.pth --out models/lijing_v23_c32_960x544.onnx --h 544 --w 960
  python export_onnx.py --ckpt ../pretrained_weights/avm/KD_v2_c16.pth --arch v2 --base_ch 16 --out models/baseline_kd_v2_c16_960x544.onnx
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import numpy as np
import torch

DEPLOY_DIR = os.path.dirname(os.path.abspath(__file__))
MNX_ROOT = os.path.dirname(DEPLOY_DIR)


def load_arch_module():
    arch_path = os.path.join(MNX_ROOT, "basicsr/models/archs/MultinexV2_arch.py")
    spec = importlib.util.spec_from_file_location("MultinexV2_arch", arch_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to PyTorch .pth checkpoint")
    ap.add_argument("--out", required=True, help="Output .onnx path")
    ap.add_argument("--arch", default="auto", choices=["auto", "v2", "v23", "v24"])
    ap.add_argument("--base_ch", type=int, default=0, help="0 = infer from checkpoint")
    ap.add_argument("--h", type=int, default=544, help="Input height (must be multiple of 8; 544 for 960x540, 1088 for 1920x1080)")
    ap.add_argument("--w", type=int, default=960, help="Input width (must be multiple of 8)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--dynamic_hw", action="store_true", help="Export with dynamic H/W axes")
    args = ap.parse_args()

    assert args.h % 8 == 0 and args.w % 8 == 0, f"H/W must be multiples of 8, got {args.h}x{args.w}"
    mod = load_arch_module()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
    sd = {k.replace("module.", ""): v for k, v in sd.items()}

    arch = args.arch
    if arch == "auto":
        if isinstance(ckpt, dict) and "arch" in ckpt:
            arch = ckpt["arch"]
        elif any(k.startswith("illum_head") or k.startswith("global_fc") for k in sd):
            arch = "v24"
        elif any(k.startswith("hf_in") or k.startswith("bot_ctx") for k in sd):
            arch = "v23"
        else:
            arch = "v2"

    base_ch = args.base_ch
    if base_ch <= 0:
        if isinstance(ckpt, dict) and "base_ch" in ckpt:
            base_ch = int(ckpt["base_ch"])
        else:
            # Infer from enc1_1.conv.weight shape: [base_ch, 12, 3, 3]
            base_ch = int(sd["enc1_1.conv.weight"].shape[0])

    model_cls = {"v2": mod.MultinexV2, "v23": mod.MultinexV23, "v24": mod.MultinexV24}[arch]
    model = model_cls(in_ch=3, out_ch=3, base_ch=base_ch)
    if ckpt.get("bn_folded", False):
        mod.fold_bn_into_conv(model)
    model.load_state_dict(sd, strict=True)
    model.eval()

    # Verify BN folding numerical equivalence before export
    dummy = torch.rand(1, 3, args.h, args.w)
    with torch.no_grad():
        y_ref = model(dummy)
    mod.fold_bn_into_conv(model)
    with torch.no_grad():
        y_fold = model(dummy)
    max_diff = float((y_ref - y_fold).abs().max().item())
    n_bn = sum(1 for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Export] {model_cls.__name__}(base_ch={base_ch}) | params={n_params:,} | remaining_BN={n_bn} | fold_max_diff={max_diff:.2e}")
    assert n_bn == 0, f"Expected 0 BatchNorm2d after fold_bn, found {n_bn}"
    assert max_diff < 1e-4, f"BN fold diff too large: {max_diff}"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    dynamic_axes = {"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}} if args.dynamic_hw else None
    import inspect
    export_kwargs = dict(
        input_names=["input"],
        output_names=["output"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamic_axes=dynamic_axes,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, args.out, **export_kwargs)
    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[Saved] {args.out} ({size_mb:.2f} MB) | shape=1x3x{args.h}x{args.w} | opset={args.opset}")


if __name__ == "__main__":
    main()
