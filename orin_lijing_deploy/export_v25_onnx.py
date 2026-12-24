#!/usr/bin/env python3
"""Export V25 Native 1080P Recon and V24-C24 (hf=0.50) BN-folded ONNX models for Orin TRT FP16.

Exports:
  1. models/lijing_v25_native1080p_recon.onnx     (1x3x1080x1920 -> 1x3x1080x1920)
  2. models/lijing_v24_c24_hf050_960x544.onnx     (1x3x544x960   -> 1x3x544x960)
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys

import torch

DEPLOY_DIR = os.path.dirname(os.path.abspath(__file__))
MNX_ROOT = os.path.dirname(DEPLOY_DIR)
sys.path.insert(0, DEPLOY_DIR)

from v25_recon_arch import V24HalfHF, _load_v2_arch, build_v25_recon_from_ckpt


def export_one(model: torch.nn.Module, dummy: torch.Tensor, out_path: str, opset: int = 17, output_names=None):
    model.eval()
    n_bn = sum(1 for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
    n_params = sum(p.numel() for p in model.parameters())
    assert n_bn == 0, f"Expected 0 BatchNorm2d after folding, found {n_bn}"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    kwargs = dict(
        input_names=["input"],
        output_names=output_names or ["output"],
        opset_version=opset,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(model, dummy, out_path, **kwargs)
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[Saved] {out_path} ({mb:.2f} MB) | params={n_params:,} | shape={tuple(dummy.shape)} | opset={opset}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v24_ckpt", default=os.path.join(MNX_ROOT, "experiments/lijing_0lc009b2_v24_c24/best.pth"))
    ap.add_argument("--out_dir", default=os.path.join(DEPLOY_DIR, "models"))
    ap.add_argument("--hf_scale", type=float, default=0.50)
    ap.add_argument("--detail_gain_1080", type=float, default=0.85)
    ap.add_argument("--tau_hf_dn", type=float, default=1.6)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    # 1. V25 Native 1080P Dual-Resolution Recon (1x3x1080x1920)
    v25_ref = build_v25_recon_from_ckpt(
        args.v24_ckpt,
        hf_scale_540=args.hf_scale,
        detail_gain_1080=args.detail_gain_1080,
        tau_hf_dn=args.tau_hf_dn,
        fold_bn=False,
    )
    v25_fold = build_v25_recon_from_ckpt(
        args.v24_ckpt,
        hf_scale_540=args.hf_scale,
        detail_gain_1080=args.detail_gain_1080,
        tau_hf_dn=args.tau_hf_dn,
        fold_bn=True,
    )
    dummy_1080 = torch.rand(1, 3, 1080, 1920)
    with torch.no_grad():
        diff_v25 = float((v25_ref(dummy_1080) - v25_fold(dummy_1080)).abs().max().item())
    print(f"[Verify V25] BN-fold max_diff={diff_v25:.2e}")
    assert diff_v25 < 1e-4
    export_one(v25_fold, dummy_1080, os.path.join(args.out_dir, "lijing_v25_native1080p_recon.onnx"), opset=args.opset)

    # 2. V24-C24 half-HF (1x3x544x960)
    mod = _load_v2_arch()
    ckpt = torch.load(args.v24_ckpt, map_location="cpu", weights_only=True)
    sd = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    v24_ref = mod.MultinexV24(in_ch=3, out_ch=3, base_ch=24)
    v24_ref.load_state_dict(sd, strict=True)
    v24_ref.eval()
    m_ref = V24HalfHF(v24_ref, hf_scale=args.hf_scale, return_gain=False).bake_hf_scale()

    v24_fold = mod.MultinexV24(in_ch=3, out_ch=3, base_ch=24)
    v24_fold.load_state_dict(sd, strict=True)
    v24_fold.eval()
    mod.fold_bn_into_conv(v24_fold)
    m_fold = V24HalfHF(v24_fold, hf_scale=args.hf_scale, return_gain=False).bake_hf_scale()

    dummy_544 = torch.rand(1, 3, 544, 960)
    with torch.no_grad():
        diff_v24 = float((m_ref(dummy_544) - m_fold(dummy_544)).abs().max().item())
    print(f"[Verify V24-hf50] BN-fold max_diff={diff_v24:.2e}")
    assert diff_v24 < 1e-4
    export_one(m_fold, dummy_544, os.path.join(args.out_dir, "lijing_v24_c24_hf050_960x544.onnx"), opset=args.opset)

    # 3. V25 Core Dual-Output (out_540 + gain_540 at 1x3x544x960 -> ultra-fast TRT 8.5 FP16 build!)
    v24_core = mod.MultinexV24(in_ch=3, out_ch=3, base_ch=24)
    v24_core.load_state_dict(sd, strict=True)
    v24_core.eval()
    mod.fold_bn_into_conv(v24_core)
    m_core = V24HalfHF(v24_core, hf_scale=args.hf_scale, return_gain=True).bake_hf_scale()
    export_one(
        m_core,
        dummy_544,
        os.path.join(args.out_dir, "lijing_v25_core_960x544.onnx"),
        opset=args.opset,
        output_names=["out_540", "gain_540"],
    )


if __name__ == "__main__":
    main()
