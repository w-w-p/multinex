#!/usr/bin/env python3
"""Export HTP-friendly MultinexV2 ONNX for SA8295P V68 / SA8255P V73."""
import argparse
import os
import sys
try:
    import onnx
except ImportError:
    onnx = None
import torch

import importlib.util
MNX_ROOT = "/wwp/5090_remote/data/wwp/project/sa8255/multinex"
_spec = importlib.util.spec_from_file_location(
    "MultinexV2_arch", os.path.join(MNX_ROOT, "basicsr/models/archs/MultinexV2_arch.py")
)
_v2_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v2_mod)
MultinexV2 = _v2_mod.MultinexV2
fold_bn_into_conv = _v2_mod.fold_bn_into_conv
count_params = _v2_mod.count_params


def export_v2(ckpt_path: str, out_onnx: str, base_ch: int = 16, height: int = 768, width: int = 960, opset: int = 17):
    model = MultinexV2(in_ch=3, out_ch=3, base_ch=base_ch)
    if ckpt_path and os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
        if isinstance(ckpt, dict) and ckpt.get("bn_folded", False):
            fold_bn_into_conv(model)
        model.load_state_dict(state, strict=True)
        print(f"[Load] Loaded weights from {ckpt_path} (bn_folded={isinstance(ckpt, dict) and ckpt.get('bn_folded', False)})")
    else:
        print("[Load] No checkpoint provided; exporting random-init architecture for HTP latency/graph verification.")

    model.eval()
    dummy = torch.rand(1, 3, height, width, dtype=torch.float32)
    with torch.no_grad():
        ref_out = model(dummy)

    fold_bn_into_conv(model)
    with torch.no_grad():
        fold_out = model(dummy)
    diff = (ref_out - fold_out).abs().max().item()
    print(f"[BN Fold] max abs diff: {diff:.3e} | params: {count_params(model):,}")

    os.makedirs(os.path.dirname(os.path.abspath(out_onnx)), exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        out_onnx,
        opset_version=opset,
        export_params=True,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None,
    )
    if onnx is not None:
        om = onnx.load(out_onnx)
        onnx.checker.check_model(om)
        ops = sorted({n.op_type for n in om.graph.node})
        print(f"[ONNX] {out_onnx} | {os.path.getsize(out_onnx)/1024:.1f} KB | nodes={len(om.graph.node)} | ops={ops}")
    else:
        print(f"[ONNX] {out_onnx} | {os.path.getsize(out_onnx)/1024:.1f} KB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="Optional .pth checkpoint path")
    ap.add_argument("--out", default=os.path.join(MNX_ROOT, "export_sa8255/multinex_v2_c16_960x768.onnx"))
    ap.add_argument("--base_ch", type=int, default=16)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--width", type=int, default=960)
    args = ap.parse_args()
    export_v2(args.ckpt, args.out, base_ch=args.base_ch, height=args.height, width=args.width)


if __name__ == "__main__":
    main()
