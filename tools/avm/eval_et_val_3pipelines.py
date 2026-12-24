#!/usr/bin/env python3
"""Evaluate Multinex (KD_v2), LED+Multinex, and Multinex+LPDM on the two cleaned
ET BT.601 full-range UYVY validation sets (indoor_153049: 60f, night_175808: 115f).

Auto-detects working CUDA kernels; on CPU runs Multinex + LED+Multinex on ALL 175
frames and runs LPDM (95.87M UNet) on stratified representative frames (--lpdm_per_ds,
default 6 per dataset on CPU, all frames on GPU).
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

MNX_ROOT = Path("/wwp/5090_remote/data/wwp/project/sa8255/multinex")
SA_ROOT = MNX_ROOT.parent
LED_ROOT = SA_ROOT / "quzao/LED"
LPDM_ROOT = SA_ROOT / "quzao/LPDM"
OUT_ROOT = MNX_ROOT / "video_outputs/et_val_20261209_compare"

sys.path.insert(0, str(MNX_ROOT))
sys.path.insert(0, str(LPDM_ROOT))

from tools.et_avm_capture.unpack_et_avm_uyvy import read_kd_rgb


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def detect_device():
    if torch.cuda.is_available():
        try:
            t = torch.zeros(1, 3, 8, 8, device="cuda")
            _ = F.pixel_unshuffle(t, 2)
            torch.cuda.synchronize()
            return torch.device("cuda")
        except Exception as e:
            print(f"[Warn] CUDA kernel probe failed ({e}); falling back to CPU.")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# 1. Load MultinexV2 (KD_v2), LED (Pretrain ELD RepNR), and LPDM (LOL)
# ---------------------------------------------------------------------------
def load_multinex_kdv2(device):
    mnx_mod = _load_mod("MultinexV2_arch", MNX_ROOT / "basicsr/models/archs/MultinexV2_arch.py")
    ckpt_path = MNX_ROOT / "experiments/v22b_c16_kd_qat_g1flat_v2/best_kd.pth"
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = ck["params"] if isinstance(ck, dict) and "params" in ck else ck
    base_ch = ck.get("base_ch", 16) if isinstance(ck, dict) else 16
    model = mnx_mod.MultinexV2(in_ch=3, out_ch=3, base_ch=base_ch)
    if isinstance(ck, dict) and ck.get("bn_folded", False):
        mnx_mod.fold_bn_into_conv(model)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    print(f"[Multinex] Loaded {ckpt_path.name} (base_ch={base_ch}, params={mnx_mod.count_params(model):,})")
    return model


def load_led_pretrain(device):
    _dummy_led = types.ModuleType("led")
    _dummy_utils = types.ModuleType("led.utils")
    _dummy_reg = types.ModuleType("led.utils.registry")

    class _DummyReg:
        def register(self):
            return lambda cls: cls

    _dummy_reg.ARCH_REGISTRY = _DummyReg()
    sys.modules["led"] = _dummy_led
    sys.modules["led.utils"] = _dummy_utils
    sys.modules["led.utils.registry"] = _dummy_reg

    unet_mod = _load_mod("led_unet_arch", LED_ROOT / "led/archs/unet_arch.py")
    repnr_mod = _load_mod("led_repnr_utils", LED_ROOT / "led/archs/repnr_utils.py")

    base = unet_mod.UNetArch(inchannels=4, outchannels=4, channels=32)
    net = repnr_mod.build_repnr_arch_from_base(
        base,
        dont_convert_module=["conv10_1"],
        branch_num=5,
        align_opts={"init_weight": 1.0, "init_bias": 0.0},
    )
    ckpt_path = LED_ROOT / "pretrained/LED_pretrain_UNet_ELD_1-200.pth"
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ck["params"].items()}
    net.load_state_dict(sd, strict=True)
    net.generalize()
    net = net.to(device).eval()
    print(f"[LED] Loaded {ckpt_path.name} (RepNR generalized)")
    return net


def load_lpdm(device):
    lpdm_mod = _load_mod("test_avm_lpdm", LPDM_ROOT / "test_avm_lpdm.py")
    return lpdm_mod.LPDMDenoiser(
        str(LPDM_ROOT / "checkpoints/lpdm_lol.ckpt"),
        str(LPDM_ROOT / "checkpoints/lpdm_lol.yaml"),
        device=str(device),
    )


# ---------------------------------------------------------------------------
# 2. Inference Functions
# ---------------------------------------------------------------------------
def srgb_to_linear(x):
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055)


@torch.no_grad()
def run_multinex(model, rgb_u8, device):
    x = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    y = model(x)[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8), ms


@torch.no_grad()
def run_led_plus_multinex(led_net, mnx_net, rgb_u8, device, ratio=30.0):
    lin = srgb_to_linear(rgb_u8.astype(np.float32) / 255.0)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    rgbg = np.stack([r, g, b, g], axis=0).astype(np.float32)
    x = torch.from_numpy(rgbg).unsqueeze(0).to(device)
    x_in = torch.clamp(x * float(ratio), 0.0, 1.0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    y = led_net(x_in, idx=-1).clamp(0.0, 1.0)
    y_ungained = y / float(ratio)
    sat_mask = (x * float(ratio) > 0.90).float()
    y_out = y_ungained * (1.0 - sat_mask) + x * sat_mask
    if device.type == "cuda":
        torch.cuda.synchronize()
    led_ms = (time.perf_counter() - t0) * 1000.0

    y_np = y_out[0].cpu().numpy()
    lin_out = np.stack([y_np[0], 0.5 * (y_np[1] + y_np[3]), y_np[2]], axis=-1)
    pre_u8 = np.clip(linear_to_srgb(lin_out) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_u8, mnx_ms = run_multinex(mnx_net, pre_u8, device)
    return out_u8, led_ms + mnx_ms


@torch.no_grad()
def run_lpdm_post(lpdm_model, enhanced_u8, dark_u8, device, phi=300, s=30):
    tile = max(dark_u8.shape[:2]) if device.type == "cuda" else 384
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_u8, _ = lpdm_model.denoise(enhanced_u8, dark_u8, phi=phi, s=s, tile=tile, overlap=64)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return out_u8, ms


# ---------------------------------------------------------------------------
# 3. Metrics & Visualization
# ---------------------------------------------------------------------------
def compute_metrics(rgb_u8, dark30_mask):
    f = rgb_u8.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b

    cb_hf = cb - cv2.GaussianBlur(cb, (5, 5), 1.2)
    cr_hf = cr - cv2.GaussianBlur(cr, (5, 5), 1.2)
    full_ch = float(0.5 * (cb_hf.std() + cr_hf.std()))
    if dark30_mask.sum() > 200:
        dark30_ch = float(0.5 * (cb_hf[dark30_mask].std() + cr_hf[dark30_mask].std()))
        dark_g_exc = float((g[dark30_mask] - 0.5 * (r[dark30_mask] + b[dark30_mask])).mean())
        cb_lf = cv2.GaussianBlur(cb, (0, 0), 12.0)
        cr_lf = cv2.GaussianBlur(cr, (0, 0), 12.0)
        dark_lf_mud = float(0.5 * (cb_lf[dark30_mask].std() + cr_lf[dark30_mask].std()))
    else:
        dark30_ch = full_ch
        dark_g_exc = float((g - 0.5 * (r + b)).mean())
        dark_lf_mud = 0.0

    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    sobel_p95 = float(np.percentile(np.hypot(gx, gy), 95))
    return {
        "Y_mean": round(float(y.mean()), 2),
        "dark_G_exc": round(dark_g_exc, 2),
        "full_ch": round(full_ch, 3),
        "dark30_ch": round(dark30_ch, 3),
        "dark_lf_mud": round(dark_lf_mud, 3),
        "sobel_p95": round(sobel_p95, 2),
    }


def make_tile(rgb_u8, title, subtitle="", size=(480, 384), title_color=(255, 255, 255)):
    im = cv2.resize(rgb_u8, size, interpolation=cv2.INTER_AREA)
    bar_h = 40 if subtitle else 24
    canvas = np.zeros((size[1] + bar_h, size[0], 3), dtype=np.uint8)
    canvas[:bar_h] = (18, 22, 30)
    canvas[bar_h:] = im
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    draw.text((8, 4), title, fill=title_color)
    if subtitle:
        draw.text((8, 21), subtitle, fill=(140, 215, 255))
    return np.asarray(pil)


def save_rgb_png(rgb_u8, path):
    cv2.imwrite(str(path), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])


def pick_stratified_stems(rows, k):
    """Select k diverse dark/representative frames covering all 4 cameras."""
    if k <= 0 or k >= len(rows):
        return {f"g{int(r['group']):03d}_{r['camera']}" for r in rows}
    ranked = sorted(rows, key=lambda r: float(r["mean_y"]))
    chosen = []
    seen_cam = set()
    # 1) Darkest frame from each camera (up to 4)
    for r in ranked:
        if r["camera"] not in seen_cam:
            seen_cam.add(r["camera"])
            chosen.append(r)
    # 2) Additional darkest + mid-dark frames across distinct groups
    used_groups = {int(r["group"]) for r in chosen}
    for q in (0.05, 0.20, 0.45, 0.70, 0.90):
        if len(chosen) >= k:
            break
        idx = int(q * (len(ranked) - 1))
        # pick nearest unused group
        for off in range(len(ranked)):
            cand = ranked[min(len(ranked) - 1, idx + off)]
            if cand not in chosen and int(cand["group"]) not in used_groups:
                chosen.append(cand)
                used_groups.add(int(cand["group"]))
                break
    for r in ranked:
        if len(chosen) >= k:
            break
        if r not in chosen:
            chosen.append(r)
    return {f"g{int(r['group']):03d}_{r['camera']}" for r in chosen[:k]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lpdm_per_ds", type=int, default=-1,
                    help="Max frames per dataset for LPDM (-1: auto 6 on CPU / all on GPU; 0: all)")
    args = ap.parse_args()

    device = detect_device()
    if device.type == "cpu":
        torch.set_num_threads(min(20, os.cpu_count() or 8))
    lpdm_limit = args.lpdm_per_ds if args.lpdm_per_ds >= 0 else (0 if device.type == "cuda" else 6)
    print(f"[Init] device={device} | threads={torch.get_num_threads()} | lpdm_per_ds={'ALL' if lpdm_limit == 0 else lpdm_limit}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    mnx = load_multinex_kdv2(device)
    led = load_led_pretrain(device)
    lpdm = load_lpdm(device)

    datasets = [
        ("indoor_153049", MNX_ROOT / "datasets/et_avm_kd_20261209/indoor_153049.csv"),
        ("night_175808", MNX_ROOT / "datasets/et_avm_kd_20261209/night_175808.csv"),
    ]

    all_rows = []
    summary = {"device": str(device), "lpdm_per_ds": "ALL" if lpdm_limit == 0 else lpdm_limit}
    dark_roi_samples = []

    for ds_name, csv_path in datasets:
        ds_out = OUT_ROOT / ds_name
        for sub in ("input", "multinex", "led_plus_multinex", "multinex_plus_lpdm", "compare_3col", "compare_4col"):
            (ds_out / sub).mkdir(parents=True, exist_ok=True)

        rows = [r for r in csv.DictReader(open(csv_path, newline="")) if int(r["keep"]) == 1]
        lpdm_stems = pick_stratified_stems(rows, lpdm_limit)
        print(f"\n=== Evaluating {ds_name}: {len(rows)} frames (LPDM on {len(lpdm_stems)} frames) ===", flush=True)

        agg_all = {m: [] for m in ("input", "multinex", "led_plus_multinex")}
        agg_lpdm_sub = {m: [] for m in ("input", "multinex", "led_plus_multinex", "multinex_plus_lpdm")}
        times = {m: [] for m in ("multinex", "led_plus_multinex", "multinex_plus_lpdm")}
        four_col_frames = []

        for idx, r in enumerate(rows, 1):
            uyvy_path = (csv_path.parent / r["path"]).resolve()
            rgb_full = read_kd_rgb(uyvy_path, int(r["width"]), int(r["height"]))
            inp = cv2.resize(rgb_full, (960, 768), interpolation=cv2.INTER_AREA)

            inp_y = 0.299 * inp[..., 0] + 0.587 * inp[..., 1] + 0.114 * inp[..., 2]
            dark30_mask = (inp_y >= 2.0) & (inp_y < 30.0)

            out_mnx, ms_mnx = run_multinex(mnx, inp, device)
            out_led_mnx, ms_led_mnx = run_led_plus_multinex(led, mnx, inp, device, ratio=30.0)

            stem = f"g{int(r['group']):03d}_{r['camera']}"
            save_rgb_png(inp, ds_out / "input" / f"{stem}.png")
            save_rgb_png(out_mnx, ds_out / "multinex" / f"{stem}.png")
            save_rgb_png(out_led_mnx, ds_out / "led_plus_multinex" / f"{stem}.png")

            m_inp = compute_metrics(inp, dark30_mask)
            m_mnx = compute_metrics(out_mnx, dark30_mask)
            m_led = compute_metrics(out_led_mnx, dark30_mask)

            agg_all["input"].append(m_inp)
            agg_all["multinex"].append(m_mnx)
            agg_all["led_plus_multinex"].append(m_led)
            times["multinex"].append(ms_mnx)
            times["led_plus_multinex"].append(ms_led_mnx)

            t_inp = make_tile(inp, f"Input ({stem})", f"Y={m_inp['Y_mean']:.1f} dCh={m_inp['dark30_ch']:.2f} G={m_inp['dark_G_exc']:+.1f}", title_color=(255, 230, 120))
            t_mnx = make_tile(out_mnx, f"Multinex KD_v2 ({ms_mnx:.0f}ms)", f"Y={m_mnx['Y_mean']:.1f} dCh={m_mnx['dark30_ch']:.2f} Sob={m_mnx['sobel_p95']:.0f} G={m_mnx['dark_G_exc']:+.1f}", title_color=(120, 255, 160))
            t_led = make_tile(out_led_mnx, f"LED+Multinex ({ms_led_mnx:.0f}ms)", f"Y={m_led['Y_mean']:.1f} dCh={m_led['dark30_ch']:.2f} Sob={m_led['sobel_p95']:.0f} G={m_led['dark_G_exc']:+.1f}", title_color=(140, 220, 255))
            save_rgb_png(np.hstack([t_inp, t_mnx, t_led]), ds_out / "compare_3col" / f"{stem}_3col.png")

            for method, md, ms_v in [
                ("input", m_inp, 0.0),
                ("multinex", m_mnx, ms_mnx),
                ("led_plus_multinex", m_led, ms_led_mnx),
            ]:
                all_rows.append({"dataset": ds_name, "frame": stem, "method": method, "ms": round(ms_v, 2), **md})

            if stem in lpdm_stems:
                out_mnx_lpdm, ms_lpdm = run_lpdm_post(lpdm, out_mnx, inp, device, phi=300, s=30)
                ms_mnx_lpdm = ms_mnx + ms_lpdm
                save_rgb_png(out_mnx_lpdm, ds_out / "multinex_plus_lpdm" / f"{stem}.png")
                m_lpdm = compute_metrics(out_mnx_lpdm, dark30_mask)
                times["multinex_plus_lpdm"].append(ms_mnx_lpdm)
                agg_lpdm_sub["input"].append(m_inp)
                agg_lpdm_sub["multinex"].append(m_mnx)
                agg_lpdm_sub["led_plus_multinex"].append(m_led)
                agg_lpdm_sub["multinex_plus_lpdm"].append(m_lpdm)
                all_rows.append({"dataset": ds_name, "frame": stem, "method": "multinex_plus_lpdm", "ms": round(ms_mnx_lpdm, 2), **m_lpdm})

                t_lpdm = make_tile(out_mnx_lpdm, f"Multinex+LPDM ({ms_mnx_lpdm/1000:.1f}s)", f"Y={m_lpdm['Y_mean']:.1f} dCh={m_lpdm['dark30_ch']:.2f} Sob={m_lpdm['sobel_p95']:.0f} G={m_lpdm['dark_G_exc']:+.1f}", title_color=(255, 175, 130))
                row4 = np.hstack([t_inp, t_mnx, t_led, t_lpdm])
                save_rgb_png(row4, ds_out / "compare_4col" / f"{stem}_4col.png")
                four_col_frames.append((m_inp["Y_mean"], stem, row4, inp, out_mnx, out_led_mnx, out_mnx_lpdm))
                print(f"  [{ds_name}] {idx:3d}/{len(rows)} {stem} (4-way LPDM done: {ms_lpdm/1000:.1f}s)", flush=True)
            elif idx % 20 == 0 or idx == len(rows):
                print(f"  [{ds_name}] {idx:3d}/{len(rows)} | ms(Mnx/LED+Mnx)={ms_mnx:.0f}/{ms_led_mnx:.0f}", flush=True)

        four_col_frames.sort(key=lambda x: x[0])
        chosen = four_col_frames[:6]
        sheet = np.vstack([c[2] for c in chosen])
        sheet_path = OUT_ROOT / f"summary_{ds_name}_compare.jpg"
        cv2.imwrite(str(sheet_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
        print(f"[Saved] {sheet_path}", flush=True)

        for item in chosen[:2]:
            dark_roi_samples.append((ds_name, item[1], item[3], item[4], item[5], item[6]))

        ds_sum = {
            "count_all": len(rows),
            "count_lpdm_matched": len(agg_lpdm_sub["multinex_plus_lpdm"]),
            "all_frames": {},
            "lpdm_matched_frames": {},
        }
        for m in ("input", "multinex", "led_plus_multinex"):
            ds_sum["all_frames"][m] = {k: round(float(np.mean([d[k] for d in agg_all[m]])), 3) for k in agg_all[m][0]}
            if m in times:
                ds_sum["all_frames"][m]["ms_mean"] = round(float(np.mean(times[m])), 1)
        for m in ("input", "multinex", "led_plus_multinex", "multinex_plus_lpdm"):
            ds_sum["lpdm_matched_frames"][m] = {k: round(float(np.mean([d[k] for d in agg_lpdm_sub[m]])), 3) for k in agg_lpdm_sub[m][0]}
            if m in times:
                ds_sum["lpdm_matched_frames"][m]["ms_mean"] = round(float(np.mean(times[m])), 1)
        summary[ds_name] = ds_sum

    # 2x dark ROI zoom comparison (4 rows = top-2 darkest from indoor + top-2 darkest from night)
    roi_rows = []
    for ds_name, stem, inp, mnx_u8, led_u8, lpdm_u8 in dark_roi_samples:
        x0, y0, rw, rh = 280, 360, 240, 180
        cells = []
        for label, img, col in [
            (f"{ds_name[:6]} {stem} Input(2x)", inp, (255, 230, 120)),
            ("Multinex KD_v2 (2x)", mnx_u8, (120, 255, 160)),
            ("LED+Multinex (2x)", led_u8, (140, 220, 255)),
            ("Multinex+LPDM (2x)", lpdm_u8, (255, 175, 130)),
        ]:
            crop = img[y0:y0 + rh, x0:x0 + rw]
            zoom = cv2.resize(crop, (rw * 2, rh * 2), interpolation=cv2.INTER_NEAREST)
            bar = np.zeros((28, rw * 2, 3), dtype=np.uint8)
            bar[:] = (18, 22, 30)
            tile = np.vstack([bar, zoom])
            pil = Image.fromarray(tile)
            ImageDraw.Draw(pil).text((8, 6), label, fill=col)
            cells.append(np.asarray(pil))
        roi_rows.append(np.hstack(cells))
    roi_sheet = np.vstack(roi_rows)
    roi_path = OUT_ROOT / "summary_dark_roi_zoom2x.jpg"
    cv2.imwrite(str(roi_path), cv2.cvtColor(roi_sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"[Saved] {roi_path}")

    csv_out = OUT_ROOT / "metrics_per_frame.csv"
    with open(csv_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    json_out = OUT_ROOT / "metrics_summary.json"
    json_out.write_text(json.dumps(summary, indent=2))
    print(f"[Saved] {csv_out} & {json_out}")
    print("\n=== AGGREGATE SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
