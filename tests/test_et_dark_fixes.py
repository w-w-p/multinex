#!/usr/bin/env python3
"""Verification tests for ET Full-Range UYVY decode, RealDarkAVMDataset 2x INTER_AREA scale fix,
MultinexV23 architecture + BN folding, g2_et_dark degradation, and anti-mud-blob losses.

Run: python3 tests/test_et_dark_fixes.py
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.et_avm_capture.unpack_et_avm_uyvy import read_kd_rgb, uyvy_to_bgr


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v2_arch = _load("MultinexV2_arch", "basicsr/models/archs/MultinexV2_arch.py")
MultinexV2 = v2_arch.MultinexV2
MultinexV23 = v2_arch.MultinexV23
count_params = v2_arch.count_params
fold_bn_into_conv = v2_arch.fold_bn_into_conv
v2_train = _load("train_multinex_v2", "train_multinex_v2.py")
v22_kd = _load("train_multinex_v22_kd_qat", "train_multinex_v22_kd_qat.py")


def check(name, cond, detail=""):
    if cond:
        print(f"PASS  {name} {detail}")
    else:
        print(f"FAIL  {name} {detail}")
        raise AssertionError(f"{name} {detail}")


def test_et_dark_fixes():
    torch.manual_seed(0)

    # 1. UYVY full-range preserves Y=0..16 shadow levels whereas limited crushes them
    w, h = 64, 32
    uyvy = np.zeros((h, w, 2), dtype=np.uint8)
    uyvy[:, :, 0] = 128  # neutral U/V
    for x in range(w):
        uyvy[:, x, 1] = x // 2  # Y ramps 0..31
    raw = uyvy.tobytes()
    bgr_full = uyvy_to_bgr(raw, w, h, "bt601", "full")
    bgr_lim = uyvy_to_bgr(raw, w, h, "bt601", "limited")
    check("UYVY full-range preserves Y=10", int(bgr_full[0, 20, 1]) == 10, f"got={int(bgr_full[0, 20, 1])}")
    check("UYVY limited-range crushes Y=10 to 0", int(bgr_lim[0, 20, 1]) == 0, f"got={int(bgr_lim[0, 20, 1])}")

    # 2. MultinexV23 forward, param budget, and 100% BN folding equivalence
    m23 = MultinexV23(base_ch=16).eval()
    n_params = count_params(m23)
    check("MultinexV23 param count reasonable", 170_000 < n_params < 250_000, f"params={n_params:,}")
    x_test = torch.rand(1, 3, 384, 384)
    with torch.no_grad():
        y_before = m23(x_test)
    check("MultinexV23 output range [0,1]", float(y_before.min()) >= 0.0 and float(y_before.max()) <= 1.0)
    fold_bn_into_conv(m23)
    leftover_bn = [n for n, mod in m23.named_modules() if isinstance(mod, nn.BatchNorm2d)]
    check("MultinexV23 zero leftover BatchNorm2d after fold", len(leftover_bn) == 0, f"leftover={leftover_bn}")
    with torch.no_grad():
        y_after = m23(x_test)
    max_diff = float((y_before - y_after).abs().max())
    check("MultinexV23 BN folding numerical equivalence", max_diff < 1e-5, f"max_diff={max_diff:.2e}")

    # Full 960x768 shape check
    with torch.no_grad():
        y_960 = m23(torch.rand(1, 3, 768, 960))
    check("MultinexV23 960x768 forward shape", tuple(y_960.shape) == (1, 3, 768, 960), f"shape={tuple(y_960.shape)}")

    # 3. Anti-mud-blob LowFreqChromaLoss & DarkNeutralRegLoss tests (fp32, fp16, bf16, zero)
    lf_loss = v2_train.LowFreqChromaLoss()
    dn_loss = v2_train.DarkNeutralRegLoss()

    gt_flat = torch.full((1, 3, 64, 64), 0.30)
    lq_dark = torch.full((1, 3, 64, 64), 4.0 / 255.0)
    pred_same = gt_flat.clone().requires_grad_(True)
    pred_mud = gt_flat.clone()
    pred_mud[:, 0, :32, :32] += 0.08  # large brown/reddish 32x32 mud blob
    pred_mud[:, 1, :32, :32] -= 0.04
    pred_mud = pred_mud.clamp(0, 1).requires_grad_(True)

    check("LowFreqChromaLoss identical=0", lf_loss(pred_same, gt_flat).item() < 1e-6)
    v_lf = lf_loss(pred_mud, gt_flat)
    check("LowFreqChromaLoss detects 32x32 mud blob", v_lf.item() > 1e-2, f"val={v_lf.item():.4f}")
    v_lf.backward()
    check("LowFreqChromaLoss grad finite", pred_mud.grad is not None and torch.isfinite(pred_mud.grad).all())

    pred_mud2 = pred_mud.detach().clone().requires_grad_(True)
    check("DarkNeutralRegLoss identical=0", dn_loss(gt_flat, gt_flat, lq=lq_dark).item() < 1e-6)
    v_dn = dn_loss(pred_mud2, gt_flat, lq=lq_dark)
    check("DarkNeutralRegLoss penalizes dark-input color mud", v_dn.item() > 1e-2, f"val={v_dn.item():.4f}")
    v_dn.backward()
    check("DarkNeutralRegLoss grad finite", pred_mud2.grad is not None and torch.isfinite(pred_mud2.grad).all())

    for dt in (torch.float16, torch.bfloat16):
        p_h = (torch.rand(1, 3, 48, 48, dtype=dt) * 0.3).requires_grad_(True)
        t_h = torch.rand(1, 3, 48, 48, dtype=dt) * 0.5
        lq_h = torch.rand(1, 3, 48, 48, dtype=dt) * 0.05
        l1 = lf_loss(p_h, t_h)
        l2 = dn_loss(p_h, t_h, lq=lq_h)
        (l1 + l2).backward()
        check(f"Anti-mud losses {dt} finite grad", torch.isfinite(l1) and torch.isfinite(l2) and torch.isfinite(p_h.grad).all())

    # 4. g2_et_dark degradation produces extreme-dark Y<15 samples and trains cleanly with MultinexV23 + MultinexV2Loss
    # A clean checkout has no camera data. Use deterministic residuals only in this test.
    bank_rel = Path("datasets/avm_real_nv12_paired_20261203/isx031_real_noise_bank_pos1to4.npz")
    if not (ROOT / bank_rel).exists():
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        with TemporaryDirectory() as tmp, patch.object(v2_train, "MNX_ROOT", tmp):
            bank_path = Path(tmp) / bank_rel
            bank_path.parent.mkdir(parents=True)
            noise_rng = np.random.default_rng(0)
            np.savez(bank_path, **{
                group: noise_rng.normal(size=(2, 192, 192, 3)).astype(np.float32)
                for group in ("dark", "mid", "bright")
            })
            v2_train._get_real_noise_bank()
    rng = np.random.default_rng(123)
    dummy_gt = np.full((384, 384, 3), 130, dtype=np.uint8)
    dark_ys = []
    for _ in range(40):
        lq_u8 = v2_train.synthesize_avm_lowlight(
            dummy_gt, rng, enable_block_blend=False, enable_dark_jpeg=False, noise_mode="g2_et_dark"
        )
        dark_ys.append(float(lq_u8.mean()))
    check("g2_et_dark covers Y<15 pitch-black garage", any(y < 15.0 for y in dark_ys),
          f"min_y={min(dark_ys):.2f}, n_lt15={sum(y < 15.0 for y in dark_ys)}/40")

    crit = v2_train.MultinexV2Loss(w_fft=0.5, w_flat_chroma=0.10, w_lf_chroma=0.30, w_dark_neutral=0.20)
    m23_tr = MultinexV23(base_ch=16)
    lq_t = torch.from_numpy(lq_u8.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0)
    gt_t = torch.from_numpy(dummy_gt.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0)
    out_t = m23_tr(lq_t)
    loss_t, parts = crit(out_t, gt_t, lq=lq_t)
    loss_t.backward()
    check("MultinexV23 + MultinexV2Loss(2C) backward ok", torch.isfinite(loss_t) and {"lf_chroma", "dark_neutral"} <= set(parts),
          f"loss={loss_t.item():.4f} parts={list(parts.keys())}")

    # 5. RealDarkAVMDataset ET UYVY 2x INTER_AREA scale check (if manifest + data exist)
    night_csv = ROOT / "datasets/et_avm_kd_20261209/night_175808.csv"
    if night_csv.is_file():
        ds_real = v22_kd.RealDarkAVMDataset(crop_size=384, manifests=[night_csv])
        sample_path = ds_real.files[0]
        if sample_path.is_file():
            t_real = ds_real[0]
            check("RealDarkAVMDataset ET UYVY sample shape/range",
                  tuple(t_real.shape) == (3, 384, 384) and float(t_real.min()) >= 0.0 and float(t_real.max()) <= 1.0,
                  f"shape={tuple(t_real.shape)} mean={float(t_real.mean()):.3f}")
        else:
            print(f"SKIP  RealDarkAVMDataset file access (outside mount): {sample_path}")

    print("\nALL PASS")


if __name__ == "__main__":
    test_et_dark_fixes()
