#!/usr/bin/env python3
"""Unit tests for Lijing 0LC009B2 ISP degradation, mask-aware loss, and MultinexV23-c32 Orin export."""

import importlib.util
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_t_spec = importlib.util.spec_from_file_location("train_multinex_v2", os.path.join(ROOT, "train_multinex_v2.py"))
tm = importlib.util.module_from_spec(_t_spec)
_t_spec.loader.exec_module(tm)

_a_spec = importlib.util.spec_from_file_location("MultinexV2_arch", os.path.join(ROOT, "basicsr/models/archs/MultinexV2_arch.py"))
am = importlib.util.module_from_spec(_a_spec)
_a_spec.loader.exec_module(am)


def test_lijing_isp_degradation():
    rng = np.random.default_rng(123)
    # Neutral gray textured GT (should exhibit Lijing magenta/purple dark shift R/G > 1, B/G > 1)
    gt = np.full((384, 384, 3), 150, dtype=np.uint8)
    gt[100:280, 100:280] = 180
    rgs, bgs, ys = [], [], []
    for _ in range(25):
        lq = tm.synthesize_avm_lowlight(gt, rng, noise_mode="lijing_0lc009b2")
        assert lq.shape == (384, 384, 3) and lq.dtype == np.uint8
        y = 0.299 * lq[..., 0] + 0.587 * lq[..., 1] + 0.114 * lq[..., 2]
        if y.mean() < 35.0:
            ys.append(float(y.mean()))
            rgs.append(float(lq[..., 0].mean() / max(lq[..., 1].mean(), 1.0)))
            bgs.append(float(lq[..., 2].mean() / max(lq[..., 1].mean(), 1.0)))
    assert len(ys) >= 10, f"Expected dark samples, got {len(ys)}"
    assert np.mean(rgs) > 1.05, f"Expected Lijing magenta R/G > 1.05, got {np.mean(rgs):.3f}"
    assert np.mean(bgs) > 1.08, f"Expected Lijing magenta B/G > 1.08, got {np.mean(bgs):.3f}"
    print(f"[PASS] lijing_0lc009b2 ISP degradation: n_dark={len(ys)}, mean_Y={np.mean(ys):.1f}, R/G={np.mean(rgs):.3f}, B/G={np.mean(bgs):.3f}")


def test_mask_loss_and_v23_c32_grad_and_fold():
    model = am.MultinexV23(in_ch=3, out_ch=3, base_ch=32)
    n_params = am.count_params(model)
    assert 600_000 < n_params < 1_000_000, f"Unexpected param count {n_params}"

    crit = tm.MultinexV2Loss(w_snr_edge=0.25, w_fft=0.08, w_lf_chroma=0.35, w_dark_neutral=0.12)
    lq = torch.rand(2, 3, 128, 128) * 0.15
    gt = torch.rand(2, 3, 128, 128) * 0.6 + 0.2
    mask = torch.ones(2, 1, 128, 128)
    mask[:, :, :32, :32] = 0.0

    pred = model(lq)
    loss, parts = crit(pred, gt, lq=lq, mask=mask)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    assert grad_ok, "Found None or non-finite gradient in MultinexV23(base_ch=32)"

    # Verify BN fold numerical equivalence
    model.eval()
    x = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        y0 = model(x)
    am.fold_bn_into_conv(model)
    with torch.no_grad():
        y1 = model(x)
    diff = float((y0 - y1).abs().max().item())
    n_bn = sum(1 for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
    assert n_bn == 0 and diff < 1e-5, f"BN fold failed: n_bn={n_bn}, diff={diff}"
    print(f"[PASS] MultinexV23(base_ch=32) params={n_params:,} | loss={loss.item():.4f} | BN fold diff={diff:.2e}")


if __name__ == "__main__":
    test_lijing_isp_degradation()
    test_mask_loss_and_v23_c32_grad_and_fold()
    print("ALL LIJING PIPELINE TESTS PASSED.")
