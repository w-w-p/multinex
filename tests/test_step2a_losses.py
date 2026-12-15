#!/usr/bin/env python3
"""Unit checks for the 2A loss additions in train_multinex_v2.py.

Run: python -I tests/test_step2a_losses.py
"""
import importlib.util
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "train_multinex_v2", os.path.join(ROOT, "train_multinex_v2.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def check(name, cond, detail=""):
    if cond:
        print(f"PASS  {name} {detail}")
    else:
        print(f"FAIL  {name} {detail}")
        raise AssertionError(f"{name} {detail}")


def make(mode, h=32, w=32):
    base = torch.rand(1, 3, h, w)
    if mode == "same":
        return base.clone().requires_grad_(True), base.clone()
    if mode == "blur":
        t = base.clone()
        p = torch.nn.functional.avg_pool2d(base, 5, 1, 2)
        return p.requires_grad_(True), t
    if mode == "flat_noise":
        # Flat GT, chroma speckle only in the prediction: what the real floor case looks like
        t = torch.full((1, 3, h, w), 0.35)
        p = (t + torch.randn(1, 3, h, w) * 0.03).clamp(0, 1)
        return p.requires_grad_(True), t
    if mode == "shift":
        t = base.clone()
        p = torch.roll(base, 2, dims=-1)
        return p.requires_grad_(True), t
    raise ValueError(mode)


def test_step2a_losses():
    torch.manual_seed(0)
    # 1. zero loss on identical input, non-zero on a degraded prediction.
    # FlatChromaHFLoss only sees flat GT regions, so its failure mode is speckle, not blur.
    CHECKS = [
        ("SNRWeightedGradientLoss", mod.SNRWeightedGradientLoss, "blur"),
        ("FFTBandLoss", mod.FFTBandLoss, "blur"),
        ("FlatChromaHFLoss", mod.FlatChromaHFLoss, "flat_noise"),
    ]
    for cls_name, cls, bad_mode in CHECKS:
        f = cls()
        p, t = make("same")
        v_same = f(p, t).item()
        check(f"{cls_name} identical=0", abs(v_same) < 1e-5, f"value={v_same:.3e}")
        p, t = make(bad_mode)
        v_bad = f(p, t).item()
        check(f"{cls_name} {bad_mode}>0", v_bad > 1e-4, f"value={v_bad:.3e}")


    # 2. gradient flows back to pred
    for cls_name, cls, bad_mode in CHECKS:
        f = cls()
        p, t = make(bad_mode)
        v = f(p, t)
        v.backward()
        g = p.grad
        check(
            f"{cls_name} grad finite/nonzero",
            g is not None and torch.isfinite(g).all() and g.abs().sum() > 0,
            f"grad_sum={0.0 if g is None else float(g.abs().sum()):.3e}",
        )


    # 3. FlatChromaHFLoss mask selectivity: speckle on pixels the GT gradient excludes must
    #    score far below the same speckle placed in flat GT regions (blur leaks a little,
    #    so compare magnitudes rather than demand exact zero).
    f = mod.FlatChromaHFLoss()
    t_edge = torch.full((1, 3, 32, 32), 0.35)
    t_edge[:, 1, :, 16:] = 0.9  # vertical step edge at columns 15/16

    with torch.no_grad():
        ty, _, _ = mod._ycbcr(t_edge)
        gx = torch.nn.functional.conv2d(ty, f.kx, padding=1)
        gy = torch.nn.functional.conv2d(ty, f.ky, padding=1)
        g = torch.sqrt(gx * gx + gy * gy + 1e-8)
    mask_excluded = (g >= f.grad_thresh)
    mask_included = (~mask_excluded).expand(-1, 3, -1, -1)
    check("edge GT has excluded pixels", mask_excluded.sum() > 0, f"n={int(mask_excluded.sum())}")

    torch.manual_seed(7)
    n_exc = int(mask_excluded.sum()) * 3
    speckle_exc = torch.zeros_like(t_edge)
    speckle_exc[mask_excluded.expand_as(speckle_exc)] = (torch.rand(n_exc) - 0.5) * 0.6
    speckle_inc = torch.zeros_like(t_edge)
    speckle_inc[mask_included] = (torch.rand(int(mask_included.sum())) - 0.5) * 0.6
    v_exc = f((t_edge + speckle_exc).clamp(0, 1), t_edge).item()
    v_inc = f((t_edge + speckle_inc).clamp(0, 1), t_edge).item()
    check("FlatChromaHFLoss suppresses excluded-pixel speckle", v_exc < 0.2 * v_inc,
          f"excluded={v_exc:.5f} included={v_inc:.5f}")

    # 4. MultinexV2Loss wiring: zero weights reproduce baseline exactly
    crit0 = mod.MultinexV2Loss()
    crit1 = mod.MultinexV2Loss(w_snr_edge=0.1, w_fft=0.05, w_flat_chroma=0.1)
    p, t = make("blur")
    l0, parts0 = crit0(p, t)
    l1, parts1 = crit1(p, t)
    check("baseline parts keys", set(parts0) == {"charb", "edge", "chroma"}, str(sorted(parts0)))
    check("2A parts keys", {"snr_edge", "fft", "flat_chroma"} <= set(parts1), str(sorted(parts1)))
    expected = parts1["charb"] + 0.5 * parts1["edge"] + 0.25 * parts1["chroma"] \
        + 0.1 * parts1["snr_edge"] + 0.05 * parts1["fft"] + 0.1 * parts1["flat_chroma"]
    check("2A weighted sum matches parts", abs(l1.item() - expected) < 1e-4,
          f"loss={l1.item():.4f} expected={expected:.4f}")
    check("zero-weight loss equals baseline", abs(l0.item() - (parts0["charb"] + 0.5 * parts0["edge"] + 0.25 * parts0["chroma"])) < 1e-4)

    # 5. Forward with odd spatial size (ceil_mode) must not crash
    p_odd = torch.rand(1, 3, 33, 35, requires_grad=True)
    t_odd = torch.rand(1, 3, 33, 35)
    l, parts = crit1(p_odd, t_odd)
    l.backward()
    check("odd-size forward/backward", torch.isfinite(l) and torch.isfinite(p_odd.grad).all())

    # 6. Scale: SNR loss is a dimensionless ratio. Measured on synthetic pairs it is ~4x
    #    Charbonnier; on real g1_flat degraded batches the median is ~7x. At weight 0.25 its
    #    contribution dominates hard enough to collapse training (six runs reached one
    #    degenerate attractor, checkpoints identical byte-for-byte), so that boundary is
    #    asserted explicitly.
    charb = mod.CharbonnierLoss()
    snr = mod.SNRWeightedGradientLoss()
    img = torch.rand(2, 3, 96, 96) * 0.6
    pred = (img + torch.randn_like(img) * 0.02).clamp(0, 1)
    v_c = charb(pred, img).item()
    v_s = snr(pred, img).item()
    ratio = v_s / max(v_c, 1e-9)
    check("SNR ratio in 2-20x Charbonnier", 2.0 <= ratio <= 20.0, f"ratio={ratio:.1f}")
    check("SNR at w=0.02 is a minor term", 0.02 * ratio <= 0.5, f"weighted_ratio={0.02 * ratio:.2f}")
    check("SNR at w=0.25 is no longer a minor term", 0.25 * ratio > 0.5, f"weighted_ratio={0.25 * ratio:.2f}")

    # 7. Regression: under autocast the three losses must produce finite gradients.
    #    The fp16 sqrt(0)/abs(0) path previously yielded inf gradients, which drove six
    #    separate training runs to one identical degenerate checkpoint.
    # 7. Half-precision inputs must be handled by the three NEW losses: the fp16 sqrt(0) /
    #    abs(0) path previously produced inf gradients, which drove six separate runs to one
    #    degenerate checkpoint. (The pre-existing SobelEdgeLoss is left out: it does not cast,
    #    and in training autocast supplies matching weights.)
    NEW_LOSSES = [
        ("SNRWeightedGradientLoss", mod.SNRWeightedGradientLoss()),
        ("FFTBandLoss", mod.FFTBandLoss()),
        ("FlatChromaHFLoss", mod.FlatChromaHFLoss()),
    ]
    for dt in (torch.float16, torch.bfloat16):
        for lname, loss_mod in NEW_LOSSES:
            p_half = (torch.rand(1, 3, 64, 64, dtype=dt) * 0.3).requires_grad_(True)
            t_half = torch.rand(1, 3, 64, 64, dtype=dt) * 0.6
            l_half = loss_mod(p_half, t_half)
            l_half.backward()
            ok = p_half.grad is not None and bool(torch.isfinite(p_half.grad).all()) and bool(torch.isfinite(l_half))
            check(f"{lname} {dt} finite grad", ok,
                  f"loss={l_half.item():.4f} grad_none={p_half.grad is None}")

    # 8. Exact-zero input and target must not produce inf/nan gradients either.
    for lname, loss_mod in NEW_LOSSES:
        p_zero = torch.zeros(1, 3, 48, 48, requires_grad=True)
        t_zero = torch.zeros(1, 3, 48, 48)
        l_zero = loss_mod(p_zero, t_zero)
        l_zero.backward()
        check(f"{lname} all-zero finite grad",
              p_zero.grad is not None and bool(torch.isfinite(p_zero.grad).all()),
              f"loss={l_zero.item():.4f}")

    print("\nALL PASS")


if __name__ == "__main__":
    test_step2a_losses()
