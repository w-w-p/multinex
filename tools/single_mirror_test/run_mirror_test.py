#!/usr/bin/env python3
"""Single-Image Scratch Overfitting + Temporal/Spatial Shift Mirror Test ("单图照妖镜测法").

Tests 100% non-pretrained (random initialization) V26.2-D (3.25M params) on:
  1. SID Sony RAW single scene: 10006 (wire fence + red/yellow bicycle + basketball)
  2. Lijing Fisheye single scene A: office_02__pos01_20261212_194653_v0 (01 办公室: blinds, chair mesh, yellow tape)
  3. Lijing Fisheye single scene B: pos04_20261212_190612_v1 (06 地面: marble floor, floor seam, glass reflection)

For each single-scene scratch model (trained ONLY on burst frames [0..4] -> GT for 3000 steps):
  - Probe 1 (Train [0..4]): Exact 5 frames seen during training.
  - Probe 2 (Unseen Time): Frames [30..34] on Lijing (independent shot noise); frame-order cyclic shift [2,3,4,0,1] on SID.
  - Probe 3 (Shift +32px Mirror): Unseen burst shifted right by +32 px (exact multiple of U-Net max stride 32),
    inferred, then shifted left by -32 px back to GT coordinates.
    -> Real input signal moves equivariantly with the image and stays sharp;
    -> Memorized coordinates / FPN / hallucinated lit reflections collapse!
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import study as sid
from model262 import V262, box, encode, sensor_safe, y as luma_t
from lab_model import Lab
from prepare_full import SOURCE, PAIRS, frames, source_file
from runtime import pack5
from score import read as read_img, to_y


EXP_DIR = Path("experiments/single_mirror_test")
OUT_DIR = Path("video_outputs/single_mirror_test")


def reinit_from_scratch(net: nn.Module, seed: int = 20261217):
    """Ensure 100% random initialization from scratch (no pretrained weights) with active gradient flow."""
    torch.manual_seed(seed)
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, a=0.1, mode="fan_out", nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    # Keep output residual heads small so initial activations don't saturate clamp(0,1), but non-zero for grad flow
    if hasattr(net, "core") and hasattr(net.core, "out"):
        nn.init.normal_(net.core.out.weight, 0.0, 0.01)
        nn.init.zeros_(net.core.out.bias)
    if hasattr(net, "core") and hasattr(net.core, "center") and hasattr(net.core.center, "bottle"):
        nn.init.normal_(net.core.center.bottle[-1].weight, 0.0, 0.01)
        nn.init.zeros_(net.core.center.bottle[-1].bias)
    if hasattr(net, "detail") and hasattr(net.detail, "feat"):
        nn.init.normal_(net.detail.feat[-1].weight, 0.0, 0.01)
        nn.init.zeros_(net.detail.feat[-1].bias)
    if hasattr(net, "align"):
        nn.init.normal_(net.align[-1].weight, 0.0, 0.002)
        with torch.no_grad():
            net.align[-1].bias.copy_(torch.tensor([0.0, 0.0, 2.4]))
    return net


def direct_gt_loss(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Unrestricted direct pixel + color + multi-scale high-frequency loss against GT."""
    eps = 1e-3
    m_mean = mask.mean().clamp_min(0.05)
    charb = (torch.sqrt((pred - gt).square() + eps * eps) * mask).mean() / m_mean

    py, gy = luma_t(pred), luma_t(gt)
    chroma_p, chroma_g = pred - py, gt - gy
    chroma_loss = (torch.sqrt((chroma_p - chroma_g).square() + eps * eps) * mask).mean() / m_mean

    hf_loss = 0.0
    for k, w in ((5, 1.0), (13, 0.6)):
        valid_k = 1.0 - F.max_pool2d(1.0 - mask, k, 1, k // 2)
        up = (py - box(py, k)) * valid_k
        ug = (gy - box(gy, k)) * valid_k
        l1_band = (up - ug).abs().mean() / valid_k.mean().clamp_min(0.05)
        p_pow = up.square().mean((2, 3))
        g_pow = ug.square().mean((2, 3))
        cov = (up * ug).mean((2, 3))
        corr_term = 1.0 - (cov + 1e-5) / ((p_pow + 1e-5) * (g_pow + 1e-5)).sqrt()
        hf_loss = hf_loss + w * (l1_band + 0.04 * corr_term.mean())

    return charb + 0.6 * chroma_loss + 1.2 * hf_loss


def compute_metrics_np(pred_u8_f: np.ndarray, gt_u8_f: np.ndarray, mask_bool: np.ndarray, border_px: int = 36):
    """Compute PSNR (RGB), chroma MAE (DN), and fine high-pass Pearson corr inside valid mask (excluding shift border)."""
    h, w, _ = gt_u8_f.shape
    valid = mask_bool.copy()
    valid[:border_px, :] = False
    valid[-border_px:, :] = False
    valid[:, :border_px] = False
    valid[:, -border_px:] = False

    p = np.clip(pred_u8_f, 0.0, 255.0)
    g = np.clip(gt_u8_f, 0.0, 255.0)
    mse = np.mean(((p - g)[valid]) ** 2)
    psnr = float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-8)))

    py = to_y(p)
    gy = to_y(g)
    p_chr = p - py[..., None]
    g_chr = g - gy[..., None]
    chroma_mae = float(np.mean(np.abs(p_chr - g_chr)[valid]))

    hp_p = py - cv2.blur(py, (5, 5))
    hp_g = gy - cv2.blur(gy, (5, 5))
    u = hp_p[valid] - hp_p[valid].mean()
    v = hp_g[valid] - hp_g[valid].mean()
    hp_corr = float((u @ v) / (np.sqrt((u @ u) * (v @ v)) + 1e-12))
    hp_scale = float(np.sqrt((u @ u) / (v @ v + 1e-12)))
    return dict(psnr=round(psnr, 3), hp_corr=round(hp_corr, 4), hp_scale=round(hp_scale, 4), chroma_mae_dn=round(chroma_mae, 3))


def compute_roi_corr(pred_u8_f: np.ndarray, gt_u8_f: np.ndarray, roi, medium: bool = False):
    x0, y0, x1, y1 = roi
    py = to_y(np.clip(pred_u8_f, 0, 255))[y0:y1, x0:x1]
    gy = to_y(np.clip(gt_u8_f, 0, 255))[y0:y1, x0:x1]
    if medium:
        py_s = cv2.resize(py, (py.shape[1] // 2, py.shape[0] // 2), interpolation=cv2.INTER_AREA)
        gy_s = cv2.resize(gy, (gy.shape[1] // 2, gy.shape[0] // 2), interpolation=cv2.INTER_AREA)
        u = py_s - cv2.blur(py_s, (7, 7))
        v = gy_s - cv2.blur(gy_s, (7, 7))
    else:
        u = py - cv2.blur(py, (5, 5))
        v = gy - cv2.blur(gy, (5, 5))
    u = u.ravel() - u.mean()
    v = v.ravel() - v.mean()
    corr = float((u @ v) / (np.sqrt((u @ u) * (v @ v)) + 1e-12))
    scale = float(np.sqrt((u @ u) / (v @ v + 1e-12)))
    return dict(corr=round(corr, 4), scale=round(scale, 4))


@torch.no_grad()
def infer_full_and_shifted(net: nn.Module, x_full: torch.Tensor, real_h: int, shift_px: int = 32):
    """Run standard full-frame inference and +shift_px right-shifted inference (shifted back -shift_px)."""
    net.eval()
    pad_h = (32 - (real_h % 32)) % 32
    _, _, h_in, w_in = x_full.shape
    if h_in == real_h and pad_h > 0:
        x_pad = F.pad(x_full, (0, 0, 0, pad_h), mode="replicate")
    else:
        x_pad = x_full
    pad_w = (32 - (w_in % 32)) % 32
    if pad_w > 0:
        x_pad = F.pad(x_pad, (0, pad_w, 0, 0), mode="replicate")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_normal = net(x_pad)[0][:, :, :real_h, :w_in].float().clamp(0, 1)

    # Shift right by +shift_px (replicate left border), infer, shift back left by -shift_px
    x_shifted = F.pad(x_pad[:, :, :, :-shift_px], (shift_px, 0, 0, 0), mode="replicate")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_sh_raw = net(x_shifted)[0].float().clamp(0, 1)
    out_unshifted = F.pad(out_sh_raw[:, :, :, shift_px:], (0, shift_px, 0, 0), mode="replicate")[:, :, :real_h, :w_in]
    return out_normal, out_unshifted


def train_single_image_scratch(
    net: nn.Module,
    x_train: torch.Tensor,
    gt_train: torch.Tensor,
    mask_train: torch.Tensor,
    steps: int = 3000,
    batch_size: int = 8,
    patch_size: int = 256,
    peak_lr: float = 5e-4,
    seed: int = 20261217,
    tag: str = "single",
):
    """Train non-pretrained model from scratch on a single image pair (x_train [1,15,H,W], gt_train [1,3,H,W])."""
    reinit_from_scratch(net, seed=seed)
    net = net.cuda().to(memory_format=torch.channels_last).train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=peak_lr, betas=(0.9, 0.99), weight_decay=1e-4, fused=True)
    _, _, H, W = gt_train.shape
    x_src = x_train[:, :, :H, :W].contiguous()
    g_src = gt_train.contiguous()
    m_src = mask_train.contiguous()

    rng = np.random.default_rng(seed)
    tops = torch.tensor(rng.integers(0, H - patch_size + 1, (steps, batch_size)), device="cuda")
    lefts = torch.tensor(rng.integers(0, W - patch_size + 1, (steps, batch_size)), device="cuda")
    flips = rng.integers(0, 4, steps)

    gy = torch.arange(patch_size, device="cuda")[:, None]
    gx = torch.arange(patch_size, device="cuda")[None, :]

    t0 = time.perf_counter()
    history = []
    for i in range(1, steps + 1):
        lr = peak_lr * min(1.0, i / 80.0) * (0.05 + 0.475 * (1.0 + math.cos(math.pi * i / steps)))
        opt.param_groups[0]["lr"] = lr

        rr = tops[i - 1][:, None, None] + gy[None]
        cc = lefts[i - 1][:, None, None] + gx[None]

        xb = x_src[0, :, rr, cc].permute(1, 0, 2, 3)
        gb = g_src[0, :, rr, cc].permute(1, 0, 2, 3)
        mb = m_src[0, :, rr, cc].permute(1, 0, 2, 3)

        f = int(flips[i - 1])
        if f & 1:
            xb, gb, mb = xb.flip(3), gb.flip(3), mb.flip(3)
        if f & 2:
            xb, gb, mb = xb.flip(2), gb.flip(2), mb.flip(2)

        xb = xb.contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(xb)[0]
        loss = direct_gt_loss(pred.float(), gb, mb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), max(0.03, 2.0 / (i + 2)))

        if i in (100, 500, 1000, 2000, steps):
            torch.cuda.synchronize()
            elapsed = round(time.perf_counter() - t0, 2)
            out_n, _ = infer_full_and_shifted(ema, x_train, H, shift_px=32)
            p_np = out_n[0].permute(1, 2, 0).cpu().numpy() * 255.0
            g_np = g_src[0].permute(1, 2, 0).cpu().numpy() * 255.0
            m_np = m_src[0, 0].cpu().numpy() > 0.5
            m_val = compute_metrics_np(p_np, g_np, m_np)
            rec = dict(step=i, seconds=elapsed, loss=round(float(loss.item()), 5), **m_val)
            history.append(rec)
            print(f"[{tag}] step={i} ({elapsed}s) loss={rec['loss']} psnr={rec['psnr']} hp_corr={rec['hp_corr']} chroma_mae={rec['chroma_mae_dn']}", flush=True)

    return ema, history


def save_rgb(path: Path, arr_255: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.rint(np.clip(arr_255, 0, 255)).astype(np.uint8)
    cv2.imwrite(str(path), u8[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])


def run_sid_case(steps: int):
    sid.initialize()
    scene = "10006"
    row = next(p for p in sid.PAIRS if p["scene"] == scene)
    wb = torch.tensor(json.loads((sid.CACHE / f"{scene}.json").read_text())["wb"], device="cuda").view(1, 3, 1, 1)
    ratio = torch.tensor([row["ratio"]], device="cuda").view(1, 1, 1, 1)

    t = sid.load(row)[None]  # [1, H, W, 18]
    raw_15, gt = sid.unpack(t)
    ref = t[:, :, :, 15:].permute(0, 3, 1, 2).float()
    valid = ((ref / wb).amax(1, keepdim=True) < 0.96).float()

    x_safe = sensor_safe(raw_15, wb, ratio)
    x_train = encode(x_safe, protect=True)  # [1, 15, 1424, 2128]

    # Cyclic frame permutation [2,3,4,0,1] as temporal-order probe on SID (since SID cache has 5 short frames)
    frames_5 = x_train.reshape(1, 5, 3, sid.H, sid.W)
    x_perm = frames_5[:, [2, 3, 4, 0, 1]].reshape_as(x_train).contiguous()

    net = V262("D")
    ema, hist = train_single_image_scratch(
        net, x_train, gt, valid, steps=steps, patch_size=256, peak_lr=5e-4, tag="SID_10006_scratch"
    )

    out_train, _ = infer_full_and_shifted(ema, x_train, sid.H, shift_px=32)
    out_perm, out_perm_shift32 = infer_full_and_shifted(ema, x_perm, sid.H, shift_px=32)

    # Load existing multi-scene pretrained V26.2-D for comparison
    pretrained_d = V262("D").cuda().eval()
    ck_d = torch.load("experiments/v262/D/best.pt", map_location="cpu", weights_only=True)
    pretrained_d.load_state_dict(ck_d["state"], strict=True)
    out_base_d, _ = infer_full_and_shifted(pretrained_d, x_train, sid.H, shift_px=32)

    gt_np = gt[0].permute(1, 2, 0).cpu().numpy() * 255.0
    m_bool = valid[0, 0].cpu().numpy() > 0.5
    roi_fence = (656, 345, 976, 585)  # 10006 铁丝网与自行车 320x240 ROI

    preds = {
        "pretrained_v262D": out_base_d[0].permute(1, 2, 0).cpu().numpy() * 255.0,
        "scratch_train_0to4": out_train[0].permute(1, 2, 0).cpu().numpy() * 255.0,
        "scratch_perm_burst": out_perm[0].permute(1, 2, 0).cpu().numpy() * 255.0,
        "scratch_shift32px": out_perm_shift32[0].permute(1, 2, 0).cpu().numpy() * 255.0,
    }

    d_out = OUT_DIR / "sid_10006"
    save_rgb(d_out / "gt.png", gt_np)
    mean_np = sid.render(raw_15.reshape(1, 5, 3, sid.H, sid.W).mean(1))[0].permute(1, 2, 0).cpu().numpy() * 255.0
    save_rgb(d_out / "mean5.png", mean_np)

    metrics_summary = {}
    for k, arr in preds.items():
        save_rgb(d_out / f"{k}.png", arr)
        m_full = compute_metrics_np(arr, gt_np, m_bool)
        m_roi = compute_roi_corr(arr, gt_np, roi_fence, medium=False)
        metrics_summary[k] = dict(**m_full, roi_fence_corr=m_roi["corr"], roi_fence_scale=m_roi["scale"])

    res = dict(scene="SID_10006", params=sum(p.numel() for p in ema.parameters()), history=hist, metrics=metrics_summary)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "sid_10006.json").write_text(json.dumps(res, indent=2))
    torch.save(ema.state_dict(), EXP_DIR / "sid_10006_scratch.pt")
    print("SID 10006 complete:", json.dumps(metrics_summary, indent=2), flush=True)


def run_lijing_case(key: str, short_name: str, rois: dict, steps: int):
    calib_all = json.loads(Path("experiments/v262_lijing/calibration.json").read_text())
    calib = {k: calib_all[k] for k in ("tail", "tolerance")}
    warps = json.loads(Path("video_outputs/isx031_static_check/registration.json").read_text())

    buf = frames(source_file(SOURCE, key, "off"))
    raw_0to4 = np.array(buf[0:5]).reshape(5, -1)
    raw_30to34 = np.array(buf[30:35]).reshape(5, -1)

    one_0, gain_0, x0_np = pack5(raw_0to4)
    one_30, gain_30, x30_np = pack5(raw_30to34)

    x_train = torch.from_numpy(x0_np).cuda().permute(2, 0, 1)[None].float() / 255.0  # [1, 15, 1088, 1920]
    x_unseen = torch.from_numpy(x30_np).cuda().permute(2, 0, 1)[None].float() / 255.0

    gt_np = read_img(Path("video_outputs/v261_texture") / key / "gt.png")  # [1080, 1920, 3] float [0..255]
    gt_t = torch.from_numpy(gt_np).cuda().permute(2, 0, 1)[None].float() / 255.0

    m = cv2.imread(str(PAIRS / "val/mask" / (key + ".png")), 0)
    m = cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    m = cv2.warpAffine(
        m,
        np.array(warps[key], dtype="f"),
        (1920, 1080),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    )
    m_bool = cv2.erode(m, np.ones((19, 19), "uint8")) > 127
    m_t = torch.from_numpy(m_bool.astype(np.float32)).cuda()[None, None]

    net = Lab(calib, compact=True)  # Same 3.25M compact V26.2-D topology
    ema, hist = train_single_image_scratch(
        net, x_train[:, :, :1080, :], gt_t, m_t, steps=steps, patch_size=256, peak_lr=5e-4, tag=f"Lijing_{short_name}_scratch"
    )

    out_train, _ = infer_full_and_shifted(ema, x_train, 1080, shift_px=32)
    out_unseen, out_unseen_shift32 = infer_full_and_shifted(ema, x_unseen, 1080, shift_px=32)

    # Existing multi-scene fine-tuned Lijing V26.2 B and Sharp
    base_b_np = read_img(Path("video_outputs/v262_lijing/full") / key / "B.png")
    base_sharp_np = read_img(Path("video_outputs/v262_lijing/full") / key / "Sharp.png")

    preds = {
        "pretrained_v262B": base_b_np,
        "pretrained_v262Sharp": base_sharp_np,
        "scratch_train_0to4": out_train[0].permute(1, 2, 0).cpu().numpy() * 255.0,
        "scratch_unseen_30to34": out_unseen[0].permute(1, 2, 0).cpu().numpy() * 255.0,
        "scratch_unseen_shift32px": out_unseen_shift32[0].permute(1, 2, 0).cpu().numpy() * 255.0,
    }

    d_out = OUT_DIR / short_name
    save_rgb(d_out / "raw_one.png", one_0)
    save_rgb(d_out / "gt.png", gt_np)

    metrics_summary = {}
    for k, arr in preds.items():
        save_rgb(d_out / f"{k}.png", arr)
        m_full = compute_metrics_np(arr, gt_np, m_bool)
        roi_stats = {}
        for rname, (coords, is_med) in rois.items():
            rc = compute_roi_corr(arr, gt_np, coords, medium=is_med)
            roi_stats[f"roi_{rname}_corr"] = rc["corr"]
            roi_stats[f"roi_{rname}_scale"] = rc["scale"]
        metrics_summary[k] = dict(**m_full, **roi_stats)

    res = dict(
        scene=key,
        short_name=short_name,
        params=sum(p.numel() for p in ema.parameters()),
        history=hist,
        metrics=metrics_summary,
    )
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / f"{short_name}.json").write_text(json.dumps(res, indent=2))
    torch.save(ema.state_dict(), EXP_DIR / f"{short_name}_scratch.pt")
    print(f"Lijing {short_name} complete:", json.dumps(metrics_summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=["sid", "lijing01", "lijing06", "lijing_all", "all"])
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()

    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True

    if args.target in ("sid", "all"):
        run_sid_case(args.steps)
    if args.target in ("lijing01", "lijing_all", "all"):
        run_lijing_case(
            "office_02__pos01_20261212_194653_v0",
            "lijing_01_office",
            rois={
                "blinds": ((140, 534, 208, 664), False),
                "chair_mesh": ((340, 536, 430, 610), False),
                "yellow_tape": ((720, 830, 960, 990), False),
            },
            steps=args.steps,
        )
    if args.target in ("lijing06", "lijing_all", "all"):
        run_lijing_case(
            "pos04_20261212_190612_v1",
            "lijing_06_floor",
            rois={
                "marble_floor": ((750, 795, 1150, 966), True),
                "floor_seam": ((1130, 732, 1516, 961), True),
            },
            steps=args.steps,
        )


if __name__ == "__main__":
    main()
