#!/usr/bin/env python3
"""Export HTP-friendly Multinex (LOLv2-Real) ONNX variants for SA8255 QAIRT 2.35.

Variants (all take [1, 3, 768, 960] -> [1, 3, 768, 960] for drop-in QNX sci_image_demo_qnx testing):
  1. multinex_full_960x768.onnx          : Full-res baseline (960x768 trunk)
  2. multinex_half480_960x768.onnx       : 480x384 residual trunk + bilinear upsample + full-res residual add (4x lighter)
  3. multinex_third320_960x768.onnx      : 320x256 residual trunk + bilinear upsample + full-res residual add (9x lighter)
  4. multinex_quarter240_960x768.onnx    : 240x192 residual trunk + bilinear upsample + full-res residual add (16x lighter)

Also exports:
  - SEBlock Linear -> 1x1 Conv2d (removes 48 Reshape nodes, mathematically identical)
  - BatchNorm2d folded into preceding pointwise Conv2d
  - Safe eps=1e-4 for FP16/INT16 stability
"""
import importlib.util
import os
import sys
import types
import yaml
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

MNX_ROOT = "/wwp/5090_remote/data/wwp/project/sa8255/multinex"
OUT_DIR = os.path.join(MNX_ROOT, "export_sa8255")


def load_module_from_file(mod_name, file_path):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_multinex_lolv2():
    if MNX_ROOT not in sys.path:
        sys.path.insert(0, MNX_ROOT)
    archs_dir = os.path.join(MNX_ROOT, "basicsr/models/archs")
    if "mnx_pkg" not in sys.modules:
        pkg = types.ModuleType("mnx_pkg")
        pkg.__path__ = [archs_dir]
        sys.modules["mnx_pkg"] = pkg
    load_module_from_file("mnx_pkg.layers", os.path.join(archs_dir, "layers.py"))
    load_module_from_file("mnx_pkg.arch_util", os.path.join(archs_dir, "arch_util.py"))
    arch_mod = load_module_from_file("mnx_pkg.Multinex", os.path.join(archs_dir, "Multinex_arch.py"))
    with open(os.path.join(MNX_ROOT, "Options/Multinex_LOL-v2-real.yaml")) as f:
        cfg = yaml.safe_load(f)["network_g"]
    cfg.pop("type", None)
    m = arch_mod.Multinex(**cfg)
    ckpt = torch.load(
        os.path.join(MNX_ROOT, "pretrained_weights/Multinex_LOL-v2-real.pth"),
        map_location="cpu",
        weights_only=False,
    )
    m.load_state_dict(ckpt["params"], strict=True)
    return m.eval()


class ConvSEBlock(nn.Module):
    """Drop-in replacement for SEBlock using 1x1 Conv2d instead of Reshape+Linear."""
    def __init__(self, orig_se):
        super().__init__()
        c_in = orig_se.fc1.in_features
        c_mid = orig_se.fc1.out_features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv1 = nn.Conv2d(c_in, c_mid, 1, bias=True)
        self.conv2 = nn.Conv2d(c_mid, c_in, 1, bias=True)
        with torch.no_grad():
            self.conv1.weight.copy_(orig_se.fc1.weight.view(c_mid, c_in, 1, 1))
            self.conv1.bias.copy_(orig_se.fc1.bias)
            self.conv2.weight.copy_(orig_se.fc2.weight.view(c_in, c_mid, 1, 1))
            self.conv2.bias.copy_(orig_se.fc2.bias)

    def forward(self, x):
        y = self.pool(x)
        y = F.relu(self.conv1(y))
        y = torch.tanh(self.conv2(y))
        return x * y


def optimize_graph_for_htp(m: nn.Module):
    """Mathematically equivalent graph cleanup for QAIRT HTP."""
    # 1. Safe eps for FP16/INT16
    m.illum_extractor.eps = 1e-4
    m.chroma_extractor.eps = 1e-4
    # 2. Replace SEBlock Linear with 1x1 Conv2d
    for mod in m.modules():
        if hasattr(mod, "se_attn") and hasattr(mod.se_attn, "fc1"):
            mod.se_attn = ConvSEBlock(mod.se_attn)
    # 3. Fold BatchNorm2d into DWSeparableConv.pw
    for mod in m.modules():
        if hasattr(mod, "pw") and hasattr(mod, "bn") and isinstance(mod.bn, nn.BatchNorm2d):
            pw = mod.pw
            bn = mod.bn
            new_pw = nn.Conv2d(pw.in_channels, pw.out_channels, 1, bias=True)
            with torch.no_grad():
                std = torch.sqrt(bn.running_var + bn.eps)
                scale = bn.weight / std
                new_pw.weight.copy_(pw.weight * scale.view(-1, 1, 1, 1))
                b_pw = pw.bias if pw.bias is not None else torch.zeros_like(bn.running_mean)
                new_pw.bias.copy_((b_pw - bn.running_mean) * scale + bn.bias)
            mod.pw = new_pw
            mod.bn = nn.Identity()
    return m.eval()


class MultinexFullWrapper(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, x):
        return torch.clamp(self.core(x), 0.0, 1.0)


class MultinexResidualScaleWrapper(nn.Module):
    """Runs Multinex trunk at (h_low, w_low), upsamples residual delta to full (768, 960)."""
    def __init__(self, core, h_low: int, w_low: int):
        super().__init__()
        self.core = core
        self.h_low = h_low
        self.w_low = w_low

    def forward(self, x):
        x_low = F.interpolate(x, size=(self.h_low, self.w_low), mode="bilinear", align_corners=False)
        out_low = self.core(x_low)
        delta_low = out_low - x_low
        delta_full = F.interpolate(delta_low, size=(768, 960), mode="bilinear", align_corners=False)
        return torch.clamp(x + delta_full, 0.0, 1.0)


def export_one(model, out_path, opset=17):
    dummy = torch.rand(1, 3, 768, 960, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        out_path,
        opset_version=opset,
        export_params=True,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None,
    )
    om = onnx.load(out_path)
    onnx.checker.check_model(om)
    ops = sorted({n.op_type for n in om.graph.node})
    print(f"[ONNX] {os.path.basename(out_path):32s} | {os.path.getsize(out_path)/1024:5.1f} KB | nodes={len(om.graph.node):3d} | ops={ops}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    orig = load_multinex_lolv2()
    opt = optimize_graph_for_htp(load_multinex_lolv2())

    # Sanity check equivalence
    x = torch.rand(1, 3, 256, 320)
    with torch.no_grad():
        diff = (orig(x) - opt(x)).abs().max().item()
    print(f"[Graph cleanup check] max abs diff vs original: {diff:.3e}")

    export_one(MultinexFullWrapper(opt).eval(), os.path.join(OUT_DIR, "multinex_full_960x768.onnx"))
    export_one(MultinexResidualScaleWrapper(opt, 384, 480).eval(), os.path.join(OUT_DIR, "multinex_half480_960x768.onnx"))
    export_one(MultinexResidualScaleWrapper(opt, 256, 320).eval(), os.path.join(OUT_DIR, "multinex_third320_960x768.onnx"))
    export_one(MultinexResidualScaleWrapper(opt, 192, 240).eval(), os.path.join(OUT_DIR, "multinex_quarter240_960x768.onnx"))


if __name__ == "__main__":
    main()
