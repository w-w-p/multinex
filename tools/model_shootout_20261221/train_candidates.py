#!/usr/bin/env python3
"""Train FastLLVE and L3IE-YUV under the EXACT same Stage-4 zero-leakage protocol as MobileIE-6Ch.

Reuses the identical datasets (`Stage4SyntheticFisheyeDataset`, `LijingLeakFreePairsDataset`,
`AVMRealPos1To4Dataset`, `CoTrainDataset`), identical `MobileIE6ChStage4Loss`, identical random seeds,
identical dev selection (`pos08` for Lijing, `pos04_cam2/3` for AVM — 0% leakage of `pos05` or `val`!),
and verifies static Opset-13 ONNX export.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MNX_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
M6_DIR = os.path.join(MNX_ROOT, "tools/mobileie_6ch")
DATA_ROOT = os.environ.get("MULTINEX_DATA_ROOT", os.path.abspath(os.path.join(MNX_ROOT, "../../../data")))

for p in (THIS_DIR, M6_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_fastllve_l3ie import FastLLVE, L3IEYUV
from train_mobileie_6ch import (
    Stage4SyntheticFisheyeDataset,
    LijingLeakFreePairsDataset,
    AVMRealPos1To4Dataset,
    CoTrainDataset,
    MobileIE6ChStage4Loss,
    eval_dev_score,
)


def export_static_onnx(model: torch.nn.Module, onnx_path: str, h: int, w: int, device: torch.device):
    model.eval()
    dummy = torch.rand(1, 3, h, w, device=device)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input_rgb"],
        output_names=["output_rgb"],
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[ONNX] Exported {onnx_path} ({os.path.getsize(onnx_path) / 1024.0:.1f} KB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["fastllve", "l3ie_yuv"], required=True)
    ap.add_argument("--domain", choices=["lijing", "avm_sa8255"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--crop_size", type=int, default=256)
    ap.add_argument("--max_images", type=int, default=2400)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    clean_dirs = [
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130", c)
        for c in ("front", "back", "left", "right")
        if os.path.isdir(os.path.join(DATA_ROOT, "captured_avm_data_v1_261130", c))
    ]
    syn_ds = Stage4SyntheticFisheyeDataset(
        clean_dirs,
        crop_size=args.crop_size,
        max_images=args.max_images,
        seed=args.seed,
        domain=args.domain,
        stage4_2dnr=True,
    )

    if args.domain == "lijing":
        real_ds = LijingLeakFreePairsDataset(
            os.path.join(MNX_ROOT, "datasets/lijing_0lc009b2_pairs_20261214/train"),
            crop_size=args.crop_size,
        )
        dev_items = real_ds.dev_entries
        real_ratio = 0.55
        onnx_h, onnx_w = 544, 960
    else:
        real_ds = AVMRealPos1To4Dataset(
            os.path.join(MNX_ROOT, "datasets/avm_real_nv12_paired_20261203"),
            crop_size=args.crop_size,
        )
        dev_items = real_ds.dev_pairs
        real_ratio = 0.35
        onnx_h, onnx_w = 768, 960

    train_ds = CoTrainDataset(syn_ds, real_ds, real_ratio=real_ratio, seed=args.seed)
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    model = (FastLLVE() if args.arch == "fastllve" else L3IEYUV()).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Build] arch={args.arch} | domain={args.domain} | params={n_params:,} | device={device}", flush=True)

    criterion = MobileIE6ChStage4Loss(domain=args.domain).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

    best_score = -1e9
    best_epoch = 0
    history = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        train_ds.epoch = ep
        loss_sum, steps = 0.0, 0
        for lq, gt, mask in loader:
            lq = lq.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            pred, gain, ped, res = model.forward_6ch(lq)
            loss, _ = criterion(pred, gain, ped, res, gt, lq, mask)
            if hasattr(model, "lut_regularization"):
                loss = loss + 0.05 * model.lut_regularization()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        sched.step()

        dev_res = eval_dev_score(model, dev_items, args.domain, device)
        rec = {
            "epoch": ep,
            "train_loss": round(loss_sum / max(steps, 1), 5),
            "lr": round(sched.get_last_lr()[0], 7),
            **{k: round(v, 4) for k, v in dev_res.items()},
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(rec)
        if ep % 4 == 0 or ep == 1 or ep == args.epochs or dev_res["dev_score"] > best_score:
            print(
                f"[{args.arch}:{args.domain}] Ep {ep:02d}/{args.epochs} | loss={rec['train_loss']:.4f} | "
                f"dev_psnr={rec['dev_psnr']:.2f} ncc={rec['dev_ncc']:.3f} mud={rec['dev_mud']:.3f} score={rec['dev_score']:.3f} ({rec['elapsed_s']}s)",
                flush=True,
            )
        if dev_res["dev_score"] > best_score:
            best_score = dev_res["dev_score"]
            best_epoch = ep
            torch.save({"params": model.state_dict(), "epoch": ep, "n_params": n_params, **dev_res}, os.path.join(args.out_dir, "best.pth"))

    ck = torch.load(os.path.join(args.out_dir, "best.pth"), map_location=device, weights_only=True)
    model.load_state_dict(ck["params"], strict=True)
    onnx_path = os.path.join(args.out_dir, f"{args.arch}_{args.domain}_{onnx_w}x{onnx_h}.onnx")
    try:
        export_static_onnx(model, onnx_path, onnx_h, onnx_w, device)
        onnx_ok = True
    except Exception as exc:
        print(f"[ONNX-Warn] {args.arch} ONNX export warning: {exc}", flush=True)
        onnx_ok = False

    meta = {
        "arch": args.arch,
        "domain": args.domain,
        "params": n_params,
        "best_epoch": best_epoch,
        "best_dev_score": round(best_score, 4),
        "onnx_exported": onnx_ok,
        "total_time_s": round(time.time() - t0, 1),
        "history": history,
    }
    with open(os.path.join(args.out_dir, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[Done] {args.arch} ({args.domain}) best_ep={best_epoch} best_score={best_score:.3f} time={meta['total_time_s']}s", flush=True)


if __name__ == "__main__":
    main()
