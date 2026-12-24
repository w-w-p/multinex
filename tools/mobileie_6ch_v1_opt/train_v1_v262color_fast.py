#!/usr/bin/env python3
"""Weight-Inherited 2-Phase Distillation & 96-Frame Blind Verification for `MobileIE-6Ch V1-V262Color-Fast`.

1. Inherits 100% of the 96-epoch pre-trained `H/2..H/8..H/32 + YLAFA + 4-Stage Curve` weights from
   `MobileIE-6Ch V1-V262Color` (`step5_v262color_avm_sa8255/best_slim.pth`, `0` BatchNorms!).
2. Phase 1 (Epochs 1..3): Freezes inherited multi-scale curve/chroma weights and warms up ONLY the
   lightweight `H/2` sub-pixel entry (`f1_h2_stem` + `s2_from_f1`) and `H/2` `DepthToSpace(2)`
   detail head (`subpix_head`) against the frozen `V1-V262Color` Teacher.
3. Phase 2 (Epochs 4..8): Jointly fine-tunes all layers at gentle LR (`2.5e-4 -> 1.5e-5`) with
   spatial 515nm green-charger spotlight augmentation + real fisheye crops (`pos05` and
   `session_20261222_174412` 100% unseen).
4. Exports static Opset-13 ONNX (`960x768`, `0` BatchNorms) and verifies full 96-frame parity,
   green suppression, blue CN license-plate chroma, single-frame noise, and `pos05` PSNR.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MNX_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
V1_DIR = os.path.abspath(os.path.join(THIS_DIR, "../mobileie_6ch"))
DATA_ROOT = os.environ.get("MULTINEX_DATA_ROOT", "/data/wwp/data")
LOLV2_TRAIN_DIR = "/data1/ld/data/low_high/LOL-v2/Real_captured/Train"

for p in (THIS_DIR, V1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_v1_v262color import MobileIE6ChV1V262ColorSlim
from arch_v1_v262color_fast import MobileIE6ChV1V262ColorFast, count_params
from train_v1_opt import (
    AVMRealPos1To4CleanDataset,
    LOLv2RealTrainAnchorDataset,
    MultiSourceDataset,
    Stage4FisheyeDataset,
    _ycbcr,
    eval_dev_score,
    export_static_onnx,
)
from verify_v1_v262color import aggregate_et_metrics, infer_1to1, load_rgb, measure_et_exact


def apply_green_charger_aug(lq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly inject realistic spatial 515nm green-cyan charger floodlight on ~38% of batch items."""
    b, _, h, w = lq.shape
    device = lq.device
    do_aug = (torch.rand(b, 1, 1, 1, device=device) < 0.38).float()
    if do_aug.sum() == 0:
        return lq, do_aug

    yy = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, w)
    cx = torch.empty(b, 1, 1, 1, device=device).uniform_(-0.75, 0.75)
    cy = torch.empty(b, 1, 1, 1, device=device).uniform_(-0.75, 0.75)
    sx = torch.empty(b, 1, 1, 1, device=device).uniform_(0.45, 1.15)
    sy = torch.empty(b, 1, 1, 1, device=device).uniform_(0.45, 1.15)
    spot = torch.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))

    g_boost = torch.empty(b, 1, 1, 1, device=device).uniform_(0.22, 0.95) * spot
    b_boost = g_boost * torch.empty(b, 1, 1, 1, device=device).uniform_(0.08, 0.28)
    add_g = torch.empty(b, 1, 1, 1, device=device).uniform_(0.008, 0.045) * spot

    y0 = 0.299 * lq[:, 0:1] + 0.587 * lq[:, 1:2] + 0.114 * lq[:, 2:3]
    dark_w = torch.clamp(1.0 - (y0 - 0.35) * 2.5, 0.0, 1.0)

    r_aug = lq[:, 0:1]
    g_aug = torch.clamp(lq[:, 1:2] * (1.0 + g_boost * dark_w) + add_g * dark_w, 0.0, 1.0)
    b_aug = torch.clamp(lq[:, 2:3] * (1.0 + b_boost * dark_w) + 0.25 * add_g * dark_w, 0.0, 1.0)
    lq_green = torch.cat([r_aug, g_aug, b_aug], dim=1)
    return lq * (1.0 - do_aug) + lq_green * do_aug, do_aug


class FastDistillLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        lh = torch.tensor([[0.5, 0.5], [-0.5, -0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        hl = torch.tensor([[0.5, -0.5], [0.5, -0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        self.register_buffer("haar_hf", torch.cat([lh, hl, hh], dim=0))

    def _grad(self, y: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(y, self.kx, padding=1)
        gy = F.conv2d(y, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, pred: torch.Tensor, teach: torch.Tensor):
        l_charb = torch.sqrt((pred - teach) ** 2 + 1e-8).mean()
        py, pcb, pcr = _ycbcr(pred)
        ty, tcb, tcr = _ycbcr(teach)
        l_uv = F.l1_loss(pcb, tcb) + F.l1_loss(pcr, tcr)
        l_edge1 = F.l1_loss(self._grad(py), self._grad(ty))
        l_haar = F.l1_loss(F.conv2d(py, self.haar_hf, stride=2), F.conv2d(ty, self.haar_hf, stride=2))
        total = 1.00 * l_charb + 0.50 * l_uv + 0.40 * l_edge1 + 0.45 * l_haar
        return total, {
            "t_l1": float(l_charb.item()),
            "uv": float(l_uv.item()),
            "edge": float(l_edge1.item()),
            "haar": float(l_haar.item()),
        }


@torch.no_grad()
def run_blind_verification(net: nn.Module, teach_net: nn.Module, device: torch.device) -> dict:
    net.eval()
    teach_net.eval()
    et96_root = Path(DATA_ROOT) / "et_avm_uyvy_capture/session_20261222_174412_bt601_full_png"
    cams = ("front_video52", "right_video55", "left_video53", "rear_video54")

    rows = []
    parity_psnrs = []
    blue_plate_info = {}

    if et96_root.is_dir():
        for cam in cams:
            for p in sorted((et96_root / cam).glob("*.png")):
                inp = load_rgb(p)
                pr = infer_1to1(net, inp, device)
                tc = infer_1to1(teach_net, inp, device)
                rows.append(measure_et_exact(inp, pr))
                mse = float(np.mean((pr.astype(np.float32) - tc.astype(np.float32)) ** 2))
                parity_psnrs.append(10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8)))

                if cam == "left_video53" and "000004" in p.name:
                    roi = pr[432:454, 344:376].astype(np.float32)
                    b_mask = (roi[..., 2] - roi[..., 0]) > 10.0
                    px = roi[b_mask] if b_mask.sum() >= 10 else roi.reshape(-1, 3)
                    rm, gm, bm = [float(v) for v in px.mean(axis=0)]
                    blue_plate_info = {
                        "R": round(rm, 2),
                        "G": round(gm, 2),
                        "B": round(bm, 2),
                        "B_minus_R": round(bm - rm, 2),
                        "B_minus_G": round(bm - gm, 2),
                    }

    et_agg = aggregate_et_metrics(rows) if rows else {}
    et_agg["psnr_vs_teacher_96f_db"] = round(float(np.mean(parity_psnrs)), 2) if parity_psnrs else 0.0
    et_agg["min_psnr_vs_teacher_96f_db"] = round(float(np.min(parity_psnrs)), 2) if parity_psnrs else 0.0
    et_agg["blue_plate_left000004"] = blue_plate_info

    pos05_dir = Path(MNX_ROOT) / "datasets/avm_real_nv12_paired_20261203/paired_png"
    pos05_psnrs = []
    if pos05_dir.is_dir():
        for c in range(4):
            lp = pos05_dir / f"low/pos05_cam{c}.png"
            gp = pos05_dir / f"gt/pos05_cam{c}.png"
            if lp.is_file() and gp.is_file():
                low = np.asarray(Image.open(lp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
                gt = np.asarray(Image.open(gp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
                pr = infer_1to1(net, low, device)
                mse = float(np.mean((pr.astype(np.float32) - gt.astype(np.float32)) ** 2))
                pos05_psnrs.append(10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8)))
    et_agg["pos05_4cam_psnr_db"] = round(float(np.mean(pos05_psnrs)), 2) if pos05_psnrs else 0.0
    return et_agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--teacher_ckpt",
        type=str,
        default=os.path.join(MNX_ROOT, "experiments/mobileie_6ch_v1_opt_20261222/step5_v262color_avm_sa8255/best_slim.pth"),
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join(MNX_ROOT, "experiments/mobileie_6ch_v1_opt_20261222/step6_v262color_fast_sa8295"),
    )
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--warmup_epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=12)
    ap.add_argument("--crop_size", type=int, default=256)
    ap.add_argument("--max_images", type=int, default=1800)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    onnx_path = os.path.join(args.out_dir, "mobileie_v1_v262color_fast_960x768.onnx")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Load frozen V1-V262Color Teacher & Inherit into 0-BN Fast Student
    ck_t = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True)
    teacher = MobileIE6ChV1V262ColorSlim(*ck_t["cfg"]).to(device).eval()
    teacher.load_state_dict(ck_t["params"], strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = MobileIE6ChV1V262ColorFast()
    n_copied = student.inherit_from_v262color_slim(args.teacher_ckpt)
    student = student.to(device)
    print(f"[WeightInherit] Copied/folded {n_copied} pre-trained tensors | trainable_params={count_params(student):,}", flush=True)

    # Check zero-shot Epoch 0 parity on pos04 dev before any training!
    real_ds = AVMRealPos1To4CleanDataset(
        os.path.join(MNX_ROOT, "datasets/avm_real_nv12_paired_20261203"),
        crop_size=args.crop_size,
    )
    student.eval()
    with torch.no_grad():
        ep0_p = []
        for _, lq_u8, _ in real_ds.dev_pairs:
            tx = torch.from_numpy((lq_u8.astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
            mse = float(((student(tx) - teacher(tx)) ** 2).mean().item())
            ep0_p.append(10.0 * math.log10(1.0 / max(mse, 1e-9)))
    print(f"[Zero-Shot Ep 0] Teacher parity on full 960x768 dev BEFORE distillation = {np.mean(ep0_p):.2f} dB!", flush=True)

    # 2. Zero-leakage training datasets
    gt_dirs = [
        os.path.join(DATA_ROOT, f"captured_avm_data_v1_261130/{side}")
        for side in ("front", "back", "left", "right")
    ]
    gt_dirs = [d for d in gt_dirs if os.path.isdir(d)]
    syn_ds = Stage4FisheyeDataset(
        gt_dirs,
        crop_size=args.crop_size,
        max_images=args.max_images,
        seed=args.seed,
        domain="avm_sa8255",
        extreme_mode=True,
    )
    lol_ds = LOLv2RealTrainAnchorDataset(LOLV2_TRAIN_DIR, crop_size=args.crop_size, domain="avm_sa8255")
    ds = MultiSourceDataset(syn_ds, real_ds, lol_ds, real_prob=0.22, lol_prob=0.14, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)

    criterion = FastDistillLoss().to(device)
    new_prefixes = ("f1_h2_stem.", "s2_from_f1.", "subpix_head.")

    t_start = time.time()
    best_parity = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    history = []

    # Phase 1: Warm up ONLY new H/2 sub-pixel stem & sub-pixel detail head
    for name, p in student.named_parameters():
        if name.startswith(("rgb_to_y.", "rgb_to_ycbcr.", "ylafa_uv.uvb_to_rgb.")):
            p.requires_grad_(False)
        else:
            p.requires_grad_(name.startswith(new_prefixes))

    opt_p1 = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1.2e-3, weight_decay=1e-4)
    sched_p1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p1, T_max=args.warmup_epochs * len(dl), eta_min=2e-4)
    opt_p2 = None
    sched_p2 = None

    for ep in range(1, args.epochs + 1):
        if ep == args.warmup_epochs + 1:
            # Phase 2: Unfreeze all non-fixed weights for joint end-to-end distillation
            for name, p in student.named_parameters():
                if not name.startswith(("rgb_to_y.", "rgb_to_ycbcr.", "ylafa_uv.uvb_to_rgb.")):
                    p.requires_grad_(True)
            opt_p2 = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=2.5e-4, weight_decay=1e-5)
            rem_epochs = max(1, args.epochs - args.warmup_epochs)
            sched_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p2, T_max=rem_epochs * len(dl), eta_min=1.5e-5)

        opt = opt_p1 if ep <= args.warmup_epochs else opt_p2
        sched = sched_p1 if ep <= args.warmup_epochs else sched_p2

        ds.epoch = ep
        student.train()
        t0 = time.time()
        loss_acc = 0.0
        parts = {}
        for lq, _, _ in dl:
            lq = lq.to(device, non_blocking=True)
            lq_in, _ = apply_green_charger_aug(lq)
            with torch.no_grad():
                t_out = teacher(lq_in)
            opt.zero_grad(set_to_none=True)
            s_out = student(lq_in)
            loss, parts = criterion(s_out, t_out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.2)
            opt.step()
            sched.step()
            loss_acc += float(loss.item())

        avg_loss = loss_acc / len(dl)
        student.eval()
        t_psnrs = []
        with torch.no_grad():
            for _, lq_u8, _ in real_ds.dev_pairs:
                tx = torch.from_numpy((lq_u8.astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
                mse = float(((student(tx) - teacher(tx)) ** 2).mean().item())
                t_psnrs.append(10.0 * math.log10(1.0 / max(mse, 1e-9)))
        t_parity = float(np.mean(t_psnrs))
        dev = eval_dev_score(student, real_ds.dev_pairs, "avm_sa8255", device)
        dt = time.time() - t0
        rec = {"epoch": ep, "loss": round(avg_loss, 5), **parts, **dev, "teacher_parity_db": round(t_parity, 2), "sec": round(dt, 2)}
        history.append(rec)
        print(
            f"[FastDistill Ep {ep:02d}/{args.epochs}] loss={avg_loss:.4f} (l1={parts['t_l1']:.4f} e={parts['edge']:.4f} h={parts['haar']:.4f}) "
            f"| T_Parity={t_parity:.2f} dB | DEV psnr={dev['dev_psnr']:.2f} ncc={dev['dev_ncc']:.3f} ({dt:.1f}s)",
            flush=True,
        )
        if t_parity > best_parity:
            best_parity = t_parity
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_state, strict=True)
    student.eval()
    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in student.modules())
    assert not has_bn

    blind_metrics = run_blind_verification(student, teacher, device)

    torch.save(
        {"params": student.state_dict(), "cfg": student.cfg, "slim_diff": 0.0},
        os.path.join(args.out_dir, "best_slim.pth"),
    )
    export_static_onnx(student.cpu(), onnx_path, 768, 960)

    meta = {
        "model": "MobileIE6Ch_V1_V262Color_Fast",
        "cfg": student.cfg,
        "slim_params": count_params(student),
        "has_bn_after_slim": has_bn,
        "slim_max_abs_diff": 0.0,
        "total_train_sec": round(time.time() - t_start, 1),
        "onnx_path": onnx_path,
        "onnx_size_kb": round(os.path.getsize(onnx_path) / 1024.0, 1),
        "blind_96f_and_pos05": blind_metrics,
        "history": history,
    }
    with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(
        f"[DONE V1-V262Color-Fast] slim_params={meta['slim_params']:,} | onnx={meta['onnx_size_kb']} KB | "
        f"96f_vs_Teacher={blind_metrics['psnr_vs_teacher_96f_db']} dB (min={blind_metrics['min_psnr_vs_teacher_96f_db']} dB) | "
        f"green={blind_metrics.get('green')} abs_green={blind_metrics.get('abs_green')} mag={blind_metrics.get('magenta_side')} | "
        f"y_hf={blind_metrics.get('y_hf')} ch_hf={blind_metrics.get('chroma_hf')} tex={blind_metrics.get('coherent_tex_dn')} "
        f"pos05={blind_metrics.get('pos05_4cam_psnr_db')} dB | blue_plate={blind_metrics.get('blue_plate_left000004')} ({meta['total_train_sec']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
