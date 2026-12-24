#!/usr/bin/env python3
"""4-Gate Closed-Book Evaluation, Red-Box Physics Decomposition & Visual Galleries for MobileIE-6Ch-V2."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
M6_V1_DIR = ROOT / "tools/mobileie_6ch"
SHOOTOUT_DIR = ROOT / "tools/model_shootout_20261221"
for p in (str(THIS_DIR), str(M6_V1_DIR), str(SHOOTOUT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_mobileie_6ch import MobileIE6Ch, MobileIE6ChSlim
from arch_mobileie_6ch_v2 import MobileIE6ChV2, MobileIE6ChV2Slim
import diagnose_shadow as diag
import roi_shadow as roi
import eval_retrain as er
import run_grand_benchmark as bench

EXP_V2 = ROOT / "experiments/mobileie_6ch_v2_20261222"
OUT_DIR = ROOT / "video_outputs/mobileie_6ch_v2_20261222"
LOL_TEST_DIR = Path("/data1/ld/data/low_high/LOL-v2/Real_captured/Test")
MNX_ROI_CACHE = ROOT / "video_outputs/mobileie_6ch_audit_20261222/multinex/lol"


def load_v2_pair(domain: str, device: torch.device):
    d_dir = EXP_V2 / f"{domain}_v2"
    mb_ckpt = torch.load(d_dir / "best_multibranch.pth", map_location="cpu", weights_only=True)
    sl_ckpt = torch.load(d_dir / "best_slim.pth", map_location="cpu", weights_only=True)
    cfg = tuple(sl_ckpt["cfg"])
    net_mb = MobileIE6ChV2(*cfg[:5], rep_scale=4, max_gain=cfg[5]).eval().to(device)
    net_sl = MobileIE6ChV2Slim(*cfg).eval().to(device)
    net_mb.load_state_dict(mb_ckpt["params"], strict=True)
    net_sl.load_state_dict(sl_ckpt["params"], strict=True)
    return net_mb, net_sl, d_dir


@torch.inference_mode()
def measure_v2_decomposition(net_mb: MobileIE6ChV2, net_sl: MobileIE6ChV2Slim, slim_path: Path, x: torch.Tensor, region, q, ref):
    """Exact Gate-1 decomposition on CPU FP32 matching diagnose_shadow.py protocol."""
    orig_m, orig_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        mb_cpu = net_mb.cpu().eval()
        sl_cpu = net_sl.cpu().eval()
        pred_mb = mb_cpu(x)
        pred_sl, gain_y_t, neg_blk_t, detail_delta_t, res_hp9_t, alpha_mf_t, alpha_hf_t, _ = sl_cpu.forward_decomposed(x)
        parity_err = float((pred_mb - pred_sl).abs().max().item())

        def to_roi_y255(t1: torch.Tensor) -> np.ndarray:
            if t1.shape[1] == 3:
                return diag.luma(t1[0].permute(1, 2, 0).numpy()[region] * 255.0)
            return (t1[0, 0].numpy()[region] * 255.0).astype(np.float32)

        y_in_t = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        channels = dict(
            input=q,
            multiplied=to_roi_y255(y_in_t * gain_y_t),
            pedestal=to_roi_y255(neg_blk_t),
            residual=to_roi_y255(detail_delta_t),
            residual_hp9=to_roi_y255(res_hp9_t),
            output=to_roi_y255(pred_sl),
        )
        channels["clip_delta"] = channels["output"] - (
            channels["multiplied"] + channels["pedestal"] + channels["residual"]
        )
        if ref is not None:
            channels["reference"] = ref

        gain_y = gain_y_t[0, 0].numpy()[region].astype(np.float32)
        alpha_mf = alpha_mf_t[0, 0].numpy()[region].astype(np.float32)
        summary = {**channels, "gain_y": gain_y, "eff_alpha_mf": alpha_mf}

        bins = {}
        for lo, hi in zip(diag.BOUNDS, diag.BOUNDS[1:]):
            mask = (q >= lo) & (q < hi)
            bins[f"{lo}-{hi}"] = dict(
                count=int(mask.sum()),
                pct=float(mask.mean() * 100.0),
                mean=diag.means(summary, mask) if mask.any() else None,
            )
        return dict(
            checkpoint=str(slim_path.relative_to(ROOT)),
            sha256=hashlib.sha256(slim_path.read_bytes()).hexdigest(),
            multibranch_vs_slim_max_abs_diff=parity_err,
            multibranch_vs_slim_max_abs_diff_dn=parity_err * 255.0,
            mean=diag.means(summary),
            std={k: float(v.std(dtype=np.float64)) for k, v in summary.items()},
            output_levels=diag.levels(channels["output"]),
            bins=bins,
            bands=diag.bands(channels),
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_m
        torch.backends.cudnn.allow_tf32 = orig_c


def verify_onnx_runtime(d_dir: Path, slim_cpu: nn.Module, h: int, w: int) -> dict:
    onnx_files = list(d_dir.glob("*.onnx"))
    assert len(onnx_files) == 1
    onnx_p = onnx_files[0]
    info = {
        "onnx_path": str(onnx_p.relative_to(ROOT)),
        "size_kb": round(onnx_p.stat().st_size / 1024.0, 2),
    }
    try:
        import onnx
        model_proto = onnx.load(str(onnx_p))
        onnx.checker.check_model(model_proto)
        op_types = sorted({n.op_type for n in model_proto.graph.node})
        info["opset"] = int(model_proto.opset_import[0].version)
        info["has_batchnorm"] = ("BatchNormalization" in op_types)
        info["op_types"] = op_types
    except Exception as e:
        info["onnx_checker"] = str(e)

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(2026)
        x_np = 0.15 * rng.random((1, 3, h, w), dtype=np.float32)
        with torch.no_grad():
            y_pt = slim_cpu(torch.from_numpy(x_np)).numpy()
        y_ort = sess.run(None, {"input_rgb": x_np})[0]
        diff = float(np.abs(y_pt - y_ort).max())
        info["ort_max_abs_diff"] = diff
        info["ort_max_abs_diff_dn"] = diff * 255.0
    except Exception as e:
        info["ort_note"] = str(e)
    return info


@torch.inference_mode()
def evaluate_lolv2_test(net_avm: nn.Module, net_lijing: nn.Module, device: torch.device) -> dict:
    low_paths = sorted(glob.glob(str(LOL_TEST_DIR / "low/*.png")))
    if not low_paths:
        low_paths = sorted(glob.glob(str(LOL_TEST_DIR / "Low/*.png")))
    res = {"count": len(low_paths)}
    for tag, net in (("avm_v2", net_avm), ("lijing_v2", net_lijing)):
        psnrs, ssims = [], []
        for lp in low_paths:
            name = os.path.basename(lp)
            hp_dir = Path(lp).parent.parent / ("high" if (Path(lp).parent.parent / "high").is_dir() else "Normal")
            hp = hp_dir / ("normal" + name[3:] if name.startswith("low") else name)
            if not hp.is_file():
                hp = hp_dir / name
            x = np.asarray(Image.open(lp).convert("RGB"), dtype=np.float32)
            gt = np.asarray(Image.open(hp).convert("RGB"), dtype=np.float32)
            out = er.infer_standard(net, x, device)
            psnrs.append(er.psnr_f32(out, gt))
            ssims.append(er.ssim_gray(out, gt))
        res[tag] = {
            "psnr": round(float(np.mean(psnrs)), 3),
            "ssim": round(float(np.mean(ssims)), 4),
        }
    return res


def get_fonts():
    try:
        return (
            ImageFont.truetype("DejaVuSans-Bold.ttf", 22),
            ImageFont.truetype("DejaVuSans.ttf", 17),
            ImageFont.truetype("DejaVuSans.ttf", 14),
        )
    except Exception:
        f = ImageFont.load_default()
        return f, f, f


def build_gallery_01_redbox(frames_dir: Path, mnx_avm_p: Path, mnx_lij_p: Path, roi_rep: dict, decomp: dict):
    """Gallery 01: User's 2 Exact Red-Box Scenes (Full Frame + Exact ROI Crops across 5 Models)."""
    f_title, f_sub, f_sm = get_fonts()
    cols = [
        ("input", "Input (Single Frame)"),
        ("stage4", "MobileIE-6Ch V1 (Stage4)"),
        ("retrained", "MobileIE-6Ch V1 (Retrain)"),
        ("multinex", "Multinex-Orig (LOLv2R)"),
        ("v2", "MobileIE-6Ch-V2 (Ours 97K)"),
    ]

    def load_m(scene: str, key: str) -> Image.Image:
        if key == "multinex":
            return Image.open(mnx_avm_p if scene.startswith("000165") else mnx_lij_p).convert("RGB")
        return Image.open(frames_dir / scene / f"{key}.png").convert("RGB")

    tile_w = 460
    gap = 12
    margin = 16
    W = margin * 2 + len(cols) * tile_w + (len(cols) - 1) * gap

    rows_img = []
    # Scene 1: ET 000165 Full Frame (with red box) + ROI [127, 440, 890, 705]
    et_name = "000165_1796801790726"
    et_box = (127, 440, 890, 705)
    et_full_h = int(round(tile_w * 768 / 960))
    et_crop_h = int(round(tile_w * (et_box[3] - et_box[1]) / (et_box[2] - et_box[0])))

    # Scene 2: Lijing extreme3 Full Frame (with red box) + 2x Nearest ROI [88, 260, 422, 420]
    lj_name = "extreme3"
    lj_box = (88, 260, 422, 420)
    lj_full_h = int(round(tile_w * 540 / 960))
    lj_crop_h = int(round(tile_w * (lj_box[3] - lj_box[1]) / (lj_box[2] - lj_box[0])))

    hdr_h = 54
    sub_h = 46
    H = margin * 2 + hdr_h + (sub_h + et_full_h + 10 + sub_h + et_crop_h + 22) + (sub_h + lj_full_h + 10 + sub_h + lj_crop_h)
    canvas = Image.new("RGB", (W, H), "#0f1419")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin + 8),
        "Gate 1 & Gate 2 Red-Box Audit: ET 000165 Garage Floor Mud-Blotch Test & Lijing Cam3 Vertical Cabinet Slats Test",
        font=f_title,
        fill="#f0f6fc",
    )

    y = margin + hdr_h
    # --- Render ET 000165 Full + Red-Box ROI ---
    for ci, (k, label) in enumerate(cols):
        x = margin + ci * (tile_w + gap)
        im = load_m(et_name, k)
        im_full = im.resize((tile_w, et_full_h), Image.Resampling.BILINEAR)
        d_im = ImageDraw.Draw(im_full)
        sx, sy = tile_w / 960.0, et_full_h / 768.0
        rbox = (int(et_box[0] * sx), int(et_box[1] * sy), int(et_box[2] * sx), int(et_box[3] * sy))
        d_im.rectangle(rbox, outline="#ff3b30", width=3)

        fm = roi_rep["floor"][k]
        draw.text((x, y + 4), label, font=f_sub, fill="#58a6ff" if k == "v2" else "#e6edf3")
        draw.text(
            (x, y + 25),
            f"ET 000165 | ROI Y={fm['mean_y']:.1f} blotch={fm['y_blotch']:.2f} ch_mud={fm['chroma_blotch']:.2f}",
            font=f_sm,
            fill="#9ecbff" if k == "v2" else "#8b949e",
        )
        canvas.paste(im_full, (x, y + sub_h))

        # ROI crop
        y_c = y + sub_h + et_full_h + 10
        crop = im.crop(et_box).resize((tile_w, et_crop_h), Image.Resampling.NEAREST)
        extra = ""
        if k in decomp["avm"]:
            dm = decomp["avm"][k]["mean"]
            extra = f" | Gain={dm['gain_y']:.2f}x Ped={dm['pedestal']:.1f}"
        draw.text(
            (x, y_c + 4),
            f"Floor Red-Box Crop | wire={fm['wire_dn']:.1f} board={fm['board_dn']:.1f}{extra}",
            font=f_sm,
            fill="#7ee787" if k == "v2" else "#c9d1d9",
        )
        draw.text((x, y_c + 23), f"13-patch grain={fm['y_grain']:.2f} DN  dark<=20={fm['dark_pct']:.1f}%", font=f_sm, fill="#8b949e")
        canvas.paste(crop, (x, y_c + sub_h))

    y = y + sub_h + et_full_h + 10 + sub_h + et_crop_h + 22
    # --- Render Lijing Cam 3 Full + 2x Nearest Red-Box ROI ---
    for ci, (k, label) in enumerate(cols):
        x = margin + ci * (tile_w + gap)
        im = load_m(lj_name, k)
        im_full = im.resize((tile_w, lj_full_h), Image.Resampling.BILINEAR)
        d_im = ImageDraw.Draw(im_full)
        sx, sy = tile_w / 960.0, lj_full_h / 540.0
        rbox = (int(lj_box[0] * sx), int(lj_box[1] * sy), int(lj_box[2] * sx), int(lj_box[3] * sy))
        d_im.rectangle(rbox, outline="#ff3b30", width=3)

        wm = roi_rep["wall"][k]
        draw.text((x, y + 4), label, font=f_sub, fill="#58a6ff" if k == "v2" else "#e6edf3")
        draw.text(
            (x, y + 25),
            f"Lijing Cam3 f05 | ROI Y={wm['mean_y']:.1f} mid_slat={wm['mid']['aligned_dn']:.2f} DN",
            font=f_sm,
            fill="#9ecbff" if k == "v2" else "#8b949e",
        )
        canvas.paste(im_full, (x, y + sub_h))

        y_c = y + sub_h + lj_full_h + 10
        crop = im.crop(lj_box).resize((tile_w, lj_crop_h), Image.Resampling.NEAREST)
        extra = ""
        if k in decomp["lijing"]:
            dm = decomp["lijing"][k]["mean"]
            extra = f" | Gain={dm['gain_y']:.2f}x Ped={dm['pedestal']:.1f}"
        draw.text(
            (x, y_c + 4),
            f"Cabinet Red-Box (Nearest) | NCC={wm['mid']['ncc']:.3f}{extra}",
            font=f_sm,
            fill="#7ee787" if k == "v2" else "#c9d1d9",
        )
        draw.text(
            (x, y_c + 23),
            f"Order inv={wm['order']['inversion_pct']:.2f}%  hf_aligned={wm['high']['aligned_dn']:.2f} DN",
            font=f_sm,
            fill="#8b949e",
        )
        canvas.paste(crop, (x, y_c + sub_h))

    out_p = OUT_DIR / "01_redbox_et000165_and_lijing_cam3.png"
    canvas.save(out_p)
    return out_p


def build_gallery_02_lijing(frames_dir: Path, all_rows: dict):
    """Gallery 02: Lijing Camera 0 Window-vs-Floor Brightness Order + Held-Out Lijing Val 12-Cam 2x ROIs."""
    f_title, f_sub, f_sm = get_fonts()
    cols = [
        ("input", "Input (1-Frame)"),
        ("stage4", "V1 (Stage4)"),
        ("retrained", "V1 (Retrained)"),
        ("v2", "MobileIE-6Ch-V2 (Ours)"),
        ("gt", "Lit Reference / Info"),
    ]
    tile_w = 430
    gap = 12
    margin = 16
    W = margin * 2 + len(cols) * tile_w + (len(cols) - 1) * gap

    cases = [
        ("extreme0", "Lijing Extreme Cam0 (Window vs Floor Order)", None),
        ("office_01__pos01_20261212_194840_v0", "Lijing Val Office01 (Chairs & Distant Cabinets)", (240, 150, 620, 364)),
        ("office_06__pos06_20261212_200230_v1", "Lijing Val Office06 (Marble Floor & Glass Frame)", (210, 220, 650, 468)),
        ("office_11__pos11_20261212_201800_v2", "Lijing Val Office11 (Heatsink Slats & Cables)", (280, 250, 720, 498)),
    ]
    # Fallback to actual available lijing val names if stems differ
    lijing_names = sorted(all_rows["lijing"].keys())
    resolved_cases = [cases[0]]
    for idx_fb, (_, cap, box) in enumerate(cases[1:]):
        name_pick = lijing_names[min(idx_fb * 4, len(lijing_names) - 1)]
        resolved_cases.append((name_pick, f"Lijing Val {name_pick[:20]}", box))

    tile_h = int(round(tile_w * 540 / 960))
    sub_h = 44
    hdr_h = 52
    H = margin * 2 + hdr_h + len(resolved_cases) * (sub_h + tile_h + 14)
    canvas = Image.new("RGB", (W, H), "#0f1419")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin + 8),
        "Lijing Lab Closed-Book Verification: Extreme Cam0 Window>Floor Monotonic Order & Unseen Val Set ROIs",
        font=f_title,
        fill="#f0f6fc",
    )

    y = margin + hdr_h
    for name, cap, zoom_box in resolved_cases:
        for ci, (k, label) in enumerate(cols):
            x = margin + ci * (tile_w + gap)
            if k == "gt":
                gt_p = er.LAB / "gt" / f"{name}.png"
                if gt_p.is_file():
                    im = Image.open(gt_p).convert("RGB")
                    if zoom_box is not None:
                        im = im.crop(zoom_box)
                    tile = im.resize((tile_w, tile_h), Image.Resampling.NEAREST if zoom_box else Image.Resampling.BILINEAR)
                    sub_txt = "Ceiling-Lit Reference (Different Lighting)"
                else:
                    tile = Image.new("RGB", (tile_w, tile_h), "#161b22")
                    d_t = ImageDraw.Draw(tile)
                    r0 = all_rows["extreme"]["extreme0"]
                    lines = [
                        "Extreme Cam0 Window vs Floor Y:",
                        f"Input:     win={r0['input']['window_y']:.1f}  flr={r0['input']['floor_y']:.1f}",
                        f"V1 Stage4: win={r0['stage4']['window_y']:.1f}  flr={r0['stage4']['floor_y']:.1f}",
                        f"V1 Retrn:  win={r0['retrained']['window_y']:.1f}  flr={r0['retrained']['floor_y']:.1f}",
                        f"V2 (Ours): win={r0['v2']['window_y']:.1f}  flr={r0['v2']['floor_y']:.1f}",
                        f"Order preserved: {r0['v2']['window_y'] > r0['v2']['floor_y']} (+{r0['v2']['window_y']-r0['v2']['floor_y']:.1f} DN)",
                    ]
                    for li, ln in enumerate(lines):
                        d_t.text((16, 22 + li * 32), ln, font=f_sm, fill="#7ee787" if "V2" in ln or "Order" in ln else "#c9d1d9")
                    sub_txt = "Physical Monotonic Order Check"
            else:
                im = Image.open(frames_dir / name / f"{k}.png").convert("RGB")
                if name == "extreme0":
                    tile = im.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
                    d_t = ImageDraw.Draw(tile)
                    sx, sy = tile_w / 960.0, tile_h / 540.0
                    d_t.rectangle((int(302 * sx), int(191 * sy), int(517 * sx), int(304 * sy)), outline="#3fb950", width=2)
                    d_t.rectangle((int(369 * sx), int(360 * sy), int(600 * sx), int(461 * sy)), outline="#ffa657", width=2)
                    r0 = all_rows["extreme"]["extreme0"][k]
                    sub_txt = f"Win={r0['window_y']:.1f} vs Flr={r0['floor_y']:.1f} DN"
                else:
                    crop = im.crop(zoom_box) if zoom_box else im
                    tile = crop.resize((tile_w, tile_h), Image.Resampling.NEAREST)
                    rl = all_rows["lijing"][name][k]
                    sub_txt = f"PSNR={rl.get('psnr', 0):.2f}dB mud_ch={rl.get('mud_ch', 0):.2f} hp_ncc={rl.get('hp_ncc', 0):.3f}"

            draw.text((x, y + 3), f"{label}", font=f_sub, fill="#58a6ff" if k == "v2" else "#e6edf3")
            draw.text((x, y + 24), f"{cap[:18]} | {sub_txt}"[:54], font=f_sm, fill="#9ecbff" if k == "v2" else "#8b949e")
            canvas.paste(tile, (x, y + sub_h))
        y += sub_h + tile_h + 14

    out_p = OUT_DIR / "02_lijing_cam0_order_and_val_rois.png"
    canvas.save(out_p)
    return out_p


def build_gallery_03_avm_safety(frames_dir: Path, all_rows: dict, roi_8f: dict):
    """Gallery 03: SA8255P pos05 Unseen ROIs ('左视' Text & Thin Wires) + Oncoming White Lamp + Daytime Identity."""
    f_title, f_sub, f_sm = get_fonts()
    cols = [
        ("input", "Input"),
        ("stage4", "V1 (Stage4)"),
        ("retrained", "V1 (Retrained)"),
        ("v2", "MobileIE-6Ch-V2 (Ours)"),
    ]
    tile_w = 460
    tile_h = 330
    gap = 14
    margin = 16
    W = margin * 2 + len(cols) * tile_w + (len(cols) - 1) * gap

    rows_spec = [
        ("pos05_cam2", "SA8255P pos05_cam2 3x ROI: Handwritten 'ZuoShi'", (400, 465, 510, 545), "text_zuoshi"),
        ("pos05_cam0", "SA8255P pos05_cam0 3x ROI: Thin Power Cables", (110, 260, 240, 380), "thin_cables"),
        ("lamp", "Oncoming Pure-White Headlight (255,255,255) Safety", (280, 170, 680, 470), None),
        ("day", "Daytime Street Scene Identity Check (6415817.jpg)", None, None),
    ]
    sub_h = 46
    hdr_h = 52
    H = margin * 2 + hdr_h + len(rows_spec) * (sub_h + tile_h + 14)
    canvas = Image.new("RGB", (W, H), "#0f1419")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin + 8),
        "Gate 3 Closed-Book Vehicle Verification: Unseen SA8255P pos05 Fine Text/Wires, Headlight & Daytime Safety",
        font=f_title,
        fill="#f0f6fc",
    )

    y = margin + hdr_h
    for name, cap, zbox, rkey in rows_spec:
        for ci, (k, label) in enumerate(cols):
            x = margin + ci * (tile_w + gap)
            im = Image.open(frames_dir / name / f"{k}.png").convert("RGB")
            if zbox is not None:
                tile = im.crop(zbox).resize((tile_w, tile_h), Image.Resampling.NEAREST)
            else:
                tile = im.resize((tile_w, tile_h), Image.Resampling.BILINEAR)

            if rkey is not None:
                rs = roi_8f[rkey][k]
                sub_txt = f"8f-LOO hp_ncc={rs['hp_ncc']:.3f}  aligned={rs['aligned_dn']:.2f} DN"
            elif name == "lamp":
                rl = all_rows["lamp"]["lamp"][k]
                sub_txt = f"Core min={rl['core_min']:.1f}  9x9 min={rl['core_min_9x9']:.1f} / 255"
            else:
                rd = all_rows["day"]["day"][k]
                sub_txt = f"Daytime Identity PSNR={rd['psnr']:.2f} dB  SSIM={rd['ssim']:.4f}"

            draw.text((x, y + 3), label, font=f_sub, fill="#58a6ff" if k == "v2" else "#e6edf3")
            draw.text((x, y + 24), f"{cap[:20]} | {sub_txt}"[:56], font=f_sm, fill="#7ee787" if k == "v2" else "#8b949e")
            canvas.paste(tile, (x, y + sub_h))
        y += sub_h + tile_h + 14

    out_p = OUT_DIR / "03_et_pos05_headlight_daytime_safety.png"
    canvas.save(out_p)
    return out_p


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames_dir = OUT_DIR / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load V1 baselines (stage4 & retrained) + our newly trained V2 models (avm_v2 & lijing_v2)
    models = {}
    v2_mb = {}
    onnx_verif = {}
    for domain in ("avm", "lijing"):
        v1_pair, _ = er.load_pair(domain)
        mb, sl, d_dir = load_v2_pair(domain, device)
        v2_mb[domain] = (mb, sl, d_dir / "best_slim.pth")
        models[domain] = {
            "stage4": v1_pair["stage4"],
            "retrained": v1_pair["retrained"],
            "v2": sl,
        }
        h_o, w_o = (768, 960) if domain == "avm" else (544, 960)
        cpu_sl = MobileIE6ChV2Slim(*mb.cfg).cpu().eval()
        cpu_sl.load_state_dict(sl.state_dict(), strict=True)
        onnx_verif[domain] = verify_onnx_runtime(d_dir, cpu_sl, h_o, w_o)
        sl.to(device).eval()

    (OUT_DIR / "onnx_verification.json").write_text(json.dumps(onnx_verif, indent=2) + "\n", encoding="utf-8")
    print("[Gate 4 ONNX Verification]", json.dumps(onnx_verif), flush=True)

    # 2. Gate 1: Exact Red-Box Internal Decomposition (V1 Stage4 vs V1 Retrained vs V2)
    decomp = {"protocol": "CPU FP32 exact red-box decomposition on ET 000165 & Lijing video3 frame 5"}
    for domain, name, box, im, reference in diag.examples():
        left, top, right, bottom = box
        reg = np.s_[top:bottom, left:right]
        y = diag.luma(im)
        q = y[reg]
        ref = None if reference is None else reference[reg]
        padded = cv2.copyMakeBorder(im, 0, -len(im) % 32, 0, 0, cv2.BORDER_REFLECT_101)
        x_cpu = torch.from_numpy((padded / 255.0).transpose(2, 0, 1)).unsqueeze(0).float()

        row = dict(
            name=name,
            box_xyxy=box,
            input_roi=diag.levels(q),
            stage4=diag.measure(ROOT / f"experiments/mobileie_6ch_20261221/{domain}_stage4/best_slim_101k.pth", x_cpu, reg, q, ref),
            retrained=diag.measure(ROOT / f"experiments/mobileie_6ch_retrain_20261221/{domain}/best_slim_101k.pth", x_cpu, reg, q, ref),
            v2=measure_v2_decomposition(*v2_mb[domain], x_cpu, reg, q, ref),
        )
        # Put models back on GPU after CPU FP32 decomposition
        v2_mb[domain][0].to(device)
        v2_mb[domain][1].to(device)
        decomp[domain] = row

    (OUT_DIR / "redbox_decomposition.json").write_text(json.dumps(decomp, indent=2) + "\n", encoding="utf-8")
    print(
        "[Gate 1 Decomposition Summary]",
        json.dumps(
            {
                d: {
                    m: {
                        "output_y": round(decomp[d][m]["mean"]["output"], 2),
                        "gain_y": round(decomp[d][m]["mean"]["gain_y"], 3),
                        "pedestal_dn": round(decomp[d][m]["mean"]["pedestal"], 3),
                        "residual_dn": round(decomp[d][m]["mean"]["residual"], 3),
                        "mid18_40_res_std": round(
                            decomp[d][m]["bands"]["18-40"]["std"].get(
                                "residual_hp9", decomp[d][m]["bands"]["18-40"]["std"]["residual"]
                            ),
                            4,
                        ),
                    }
                    for m in ("stage4", "retrained", "v2")
                }
                for d in ("avm", "lijing")
            },
            indent=2,
        ),
        flush=True,
    )

    # 3. Gate 3: Full 33-Scene Closed-Book Suite + Save All Frame PNGs
    rows, png_hps = {}, {}
    for group, name, x, gt, mask in er.examples():
        nets = models["lijing" if group in ("lijing", *er.NIGHTS) else "avm"]
        f_sub = frames_dir / name
        f_sub.mkdir(parents=True, exist_ok=True)
        row = rows.setdefault(group, {})[name] = {}
        for method in ("input", *nets):
            out = x if method == "input" else er.infer_standard(nets[method], x, device)
            if not np.isfinite(out).all():
                raise RuntimeError(f"Non-finite output on {name}/{method}")
            cv2.imwrite(str(f_sub / f"{method}.png"), np.rint(out[:, :, ::-1]).astype(np.uint8))
            row[method] = er.score(group, x, out, gt, mask)
            if name == "extreme0":
                y_o = er.to_y(out)
                row[method].update(
                    window_y=float(y_o[191:304, 302:517].mean()),
                    floor_y=float(y_o[360:461, 369:600].mean()),
                )
            for key, r_spec in er.ROIS.items():
                if name == f"pos05_cam{r_spec[0]}":
                    png_hps.setdefault(key, {})[method] = er.region(out, r_spec)

    roi_8f = er.roi_scores(models["avm"], png_hps)
    lolv2_test = evaluate_lolv2_test(models["avm"]["v2"], models["lijing"]["v2"], device)

    summary = {}
    for group, items in rows.items():
        summary[group] = {}
        for method in ("input", "stage4", "retrained", "v2"):
            shared = [
                {k: v for k, v in r[method].items() if k not in ("window_y", "floor_y")}
                for r in items.values()
            ]
            summary[group][method] = er.average(shared)
    summary["extreme0_window_vs_floor"] = {
        m: {
            "window_y": round(rows["extreme"]["extreme0"][m]["window_y"], 2),
            "floor_y": round(rows["extreme"]["extreme0"][m]["floor_y"], 2),
        }
        for m in ("input", "stage4", "retrained", "v2")
    }
    summary["pos05_8f_loo_rois"] = roi_8f
    summary["lolv2_real_test_100"] = lolv2_test

    (OUT_DIR / "benchmark_metrics.json").write_text(
        json.dumps({"summary": summary, "per_scene": rows}, indent=2) + "\n", encoding="utf-8"
    )

    # 4. Gate 2: Exact Red-Box Fixed-Region & Multinex-Orig Comparison (`roi_metrics.json`)
    mnx_avm_p = MNX_ROI_CACHE / "avm.png"
    mnx_lij_p = MNX_ROI_CACHE / "lijing.png"
    if not (mnx_avm_p.is_file() and mnx_lij_p.is_file()):
        specs = {s["id"]: s for s in bench.build_all_model_runners(torch.device("cpu"))}
        mnx_avm_p = OUT_DIR / "multinex_avm.png"
        mnx_lij_p = OUT_DIR / "multinex_lijing.png"
        for dom, dst_p in (("avm", mnx_avm_p), ("lijing", mnx_lij_p)):
            _, _, inf_fn = specs["Multinex_Orig"]["build_" + dom]()
            src_im = er.read(frames_dir / ("000165_1796801790726" if dom == "avm" else "extreme3") / "input.png")
            Image.fromarray(np.rint(inf_fn(src_im)).astype(np.uint8)).save(dst_p)

    garage_ch = {
        m: roi.channels(frames_dir / "000165_1796801790726" / f"{m}.png")
        for m in ("input", "stage4", "retrained", "v2")
    }
    garage_ch["multinex"] = roi.channels(mnx_avm_p)

    wall_ch = {
        m: roi.channels(frames_dir / "extreme3" / f"{m}.png")
        for m in ("input", "stage4", "retrained", "v2")
    }
    wall_ch["multinex"] = roi.channels(mnx_lij_p)

    roi_rep = {
        "floor": {m: roi.floor_metrics(*v) for m, v in garage_ch.items()},
        "wall": roi.wall_metrics(wall_ch),
    }
    (OUT_DIR / "roi_metrics.json").write_text(json.dumps(roi_rep, indent=2) + "\n", encoding="utf-8")

    # 5. Build High-Resolution Visual Galleries
    g1 = build_gallery_01_redbox(frames_dir, mnx_avm_p, mnx_lij_p, roi_rep, decomp)
    g2 = build_gallery_02_lijing(frames_dir, rows)
    g3 = build_gallery_03_avm_safety(frames_dir, rows, roi_8f)
    print(f"[Galleries Saved] {g1.name}, {g2.name}, {g3.name}", flush=True)
    print("[Gate 2 & 3 Key Metrics]", json.dumps({
        "et000165_floor": {
            m: {
                "mean_y": round(roi_rep["floor"][m]["mean_y"], 2),
                "y_blotch": round(roi_rep["floor"][m]["y_blotch"], 3),
                "chroma_blotch": round(roi_rep["floor"][m]["chroma_blotch"], 3),
                "y_grain": round(roi_rep["floor"][m]["y_grain"], 3),
                "wire_dn": round(roi_rep["floor"][m]["wire_dn"], 2),
                "board_dn": round(roi_rep["floor"][m]["board_dn"], 2),
            }
            for m in ("input", "stage4", "retrained", "multinex", "v2")
        },
        "lijing_cam3_wall": {
            m: {
                "mean_y": round(roi_rep["wall"][m]["mean_y"], 2),
                "mid_aligned_dn": round(roi_rep["wall"][m]["mid"]["aligned_dn"], 3),
                "mid_ncc": round(roi_rep["wall"][m]["mid"]["ncc"], 3),
                "high_aligned_dn": round(roi_rep["wall"][m]["high"]["aligned_dn"], 3),
                "inversion_pct": round(roi_rep["wall"][m]["order"]["inversion_pct"], 2),
            }
            for m in ("input", "stage4", "retrained", "multinex", "v2")
        },
        "suite_summary": summary,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
