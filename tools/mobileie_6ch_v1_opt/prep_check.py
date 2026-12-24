#!/usr/bin/env python3
"""Verify Lijing 64-frame dark-consistent clean target & check offline VGG19 + LOL-v2 Train."""
import glob
import os
import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.models as tvm

ROOT = "/data/wwp/project/sa8255/multinex"
OUT = os.path.join(ROOT, "experiments/mobileie_6ch_v1_opt_20261222/prep_check")
os.makedirs(OUT, exist_ok=True)


def build_lijing_dark_consistent_target(dark64_u8: np.ndarray, lit_gt_u8: np.ndarray) -> np.ndarray:
    """Build lighting-consistent, noise-free Lijing target from 64-frame dark average + coarse lit AWB/tone.

    Why this eliminates '黑色影子' (ink-black shadow blotches):
      - `lit_gt` has overhead ceiling lights ON -> harsh dark shadows under desks/chairs (Y~15) next to
        bright floor (Y~175) and glowing ceiling LED panels that are OFF in `dark_1f`.
      - `dark64` has the EXACT same lighting geometry as `dark_1f` with 8x lower temporal noise!
      - We map `dark64` luminance through a smooth monotonic regional exposure curve guided ONLY by
        very coarse (sigma=45 px) regional brightness of `lit_gt`, with a gentle dark shadow floor so
        unlit dark zones (<3 DN) lift smoothly to clean neutral dark-gray (~36-48 DN) instead of
        blotchy ink-black pits, and neutralize dark purple AWB bias using `lit_gt` chroma!
    """
    d = dark64_u8.astype(np.float32) / 255.0
    g = lit_gt_u8.astype(np.float32) / 255.0

    yd = 0.299 * d[..., 0] + 0.587 * d[..., 1] + 0.114 * d[..., 2]
    cbd = -0.168736 * d[..., 0] - 0.331264 * d[..., 1] + 0.5 * d[..., 2]
    crd = 0.5 * d[..., 0] - 0.418688 * d[..., 1] - 0.081312 * d[..., 2]

    yg = 0.299 * g[..., 0] + 0.587 * g[..., 1] + 0.114 * g[..., 2]
    cbg = -0.168736 * g[..., 0] - 0.331264 * g[..., 1] + 0.5 * g[..., 2]
    crg = 0.5 * g[..., 0] - 0.418688 * g[..., 1] - 0.081312 * g[..., 2]

    # Mild edge-preserving cleanup on 64f dark floor (< 6 DN) to remove any residual static fixed-pattern noise
    yd_dn = cv2.bilateralFilter(yd, d=5, sigmaColor=0.018, sigmaSpace=3.0)
    w_clean = np.clip(1.0 - yd / 0.06, 0.0, 1.0)
    yd_base = yd * (1.0 - 0.75 * w_clean) + yd_dn * (0.75 * w_clean)

    # Very coarse regional envelope (sigma=48) so NO sharp ceiling-light shadows leak from lit_gt!
    yd_env = cv2.GaussianBlur(yd_base, (0, 0), 48.0)
    yg_env = np.clip(cv2.GaussianBlur(yg, (0, 0), 48.0), 0.24, 0.68)

    # Smooth monotonic shadow-toe + rational exposure lift:
    #   - At yd_base = 0.008 (2 DN): lifts smoothly to ~0.16..0.20 (41..51 DN, zero ink-black puddle!)
    #   - At yd_base = 0.03..0.20 (8..50 DN): strong smooth contrast preserving all 64f real edges!
    #   - At yd_base > 0.75 (bright monitors/LEDs): smoothly compresses to [0.85..1.0] without clipping!
    gain_env = np.clip((yg_env - 0.12) / (yd_env + 0.032), 1.8, 11.5)
    y_lifted = (yd_base * gain_env) / (1.0 + 0.55 * np.maximum(yd_base * gain_env - 0.55, 0.0))
    toe = 0.135 * np.power(np.clip(1.0 - y_lifted * 1.6, 0.0, 1.0), 2.0)
    y_target = np.clip(y_lifted + toe, 0.0, 1.0)

    # Preserve bright self-emissive monitor colors from dark64 where yd > 0.22;
    # in dark room zones (yd < 0.12), use coarse neutral chroma from lit_gt (zero purple mud!)
    emissive_w = np.clip((yd - 0.10) / 0.18, 0.0, 1.0)
    cbg_smooth = cv2.GaussianBlur(cbg, (0, 0), 4.0) * 0.75
    crg_smooth = cv2.GaussianBlur(crg, (0, 0), 4.0) * 0.75
    cbd_smooth = cv2.GaussianBlur(cbd, (0, 0), 2.0)
    crd_smooth = cv2.GaussianBlur(crd, (0, 0), 2.0)

    cb_t = emissive_w * cbd_smooth + (1.0 - emissive_w) * cbg_smooth * np.clip(y_target * 2.2, 0.15, 1.0)
    cr_t = emissive_w * crd_smooth + (1.0 - emissive_w) * crg_smooth * np.clip(y_target * 2.2, 0.15, 1.0)

    r = y_target + 1.402 * cr_t
    g_out = y_target - 0.344136 * cb_t - 0.714136 * cr_t
    b = y_target + 1.772 * cb_t
    return np.clip(np.stack([r, g_out, b], axis=-1) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def main():
    vgg_p = "/data1/ld/software/vgg19-dcbb9e9d.pth"
    vgg = tvm.vgg19(weights=None)
    vgg.load_state_dict(torch.load(vgg_p, map_location="cpu", weights_only=True))
    print("[OK] Loaded VGG19 offline:", vgg_p)

    lol_tr = sorted(glob.glob("/data1/ld/data/low_high/LOL-v2/Real_captured/Train/Low/*.png"))
    if not lol_tr:
        lol_tr = sorted(glob.glob("/data1/ld/data/low_high/LOL-v2/Real_captured/Train/low/*.png"))
    print("[OK] LOL-v2 Real Train count:", len(lol_tr))

    tdir = os.path.join(ROOT, "datasets/lijing_0lc009b2_pairs_20261214/train")
    samples = [
        "office_02__pos02_20261212_195112_v0",
        "pos01_20261212_185533_v0",
        "pos05_20261212_190908_v3",
    ]
    for s in samples:
        p64 = os.path.join(tdir, "dark_mfnr", f"{s}_64f.png")
        pgt = os.path.join(tdir, "gt", f"{s}.png")
        if not os.path.isfile(p64):
            p64 = sorted(glob.glob(os.path.join(tdir, "dark_mfnr", "*_64f.png")))[0]
            s = os.path.basename(p64)[:-8]
            pgt = os.path.join(tdir, "gt", f"{s}.png")
        d64 = np.asarray(Image.open(p64).convert("RGB"))
        gt = np.asarray(Image.open(pgt).convert("RGB"))
        tgt = build_lijing_dark_consistent_target(d64, gt)
        Image.fromarray(tgt).save(os.path.join(OUT, f"{s}_target64.png"))
        print(f"[Saved] {s}_target64.png | mean={tgt.mean():.1f}")


if __name__ == "__main__":
    main()
