"""Paired evaluation at native resolution after the same PNG quantization for all candidates."""

import argparse
import csv
import json
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval_v25_step1_baseline import (
    to_y,
    hp_ncc_sigma,
    ssim_y,
    slat_contrast_sigma,
    flat_dark_mask_1080,
)
from replay import save

cv2.setNumThreads(2)


def read(path):
    im = cv2.imread(str(path))
    if im is None or im.shape != (1080, 1920, 3):
        raise ValueError(path)
    return im[:, :, ::-1].astype(np.float32)


def box(y, s):
    return cv2.blur(y, (s, s))


def band(y):
    return box(y, 15) - box(y, 89)


def measure(p, g, m, flat, neutral, colors):
    r = p - g
    error = to_y(r)
    y = to_y(p)
    chroma = np.abs(r - error[:, :, None]).mean(2)
    return dict(
        psnr=10 * np.log10(255**2 / (r[m] ** 2).mean()),
        ssim=ssim_y(p, g, m),
        hpNCC=hp_ncc_sigma(p, g, m),
        y=float(y[m].mean()),
        mae_y=float(np.abs(error[m]).mean()),
        chroma_mae=chroma[m].mean(),
        color_mae=chroma[colors].mean() if colors.sum() > 50 else None,
        gray_mae=chroma[neutral].mean(),
        flat_hf_dn=(error - box(error, 7))[flat].std(),
        flat_band_dn=band(error)[flat].std(),
    )


def evaluate(cache, root, is_dev):
    keys = json.loads((cache / "splits.json").read_text())
    split = "train" if is_dev else "val"
    rows = []
    names = ["raw", "v25", "v26single", "v26", "hq"]
    if not is_dev:
        names.insert(1, "v26net")
    for key in keys[split]:
        if is_dev and not key.startswith("pos08_"):
            continue
        folder = root / key
        pair = cache / split / key
        raw = read(folder / "raw.png")
        raw_err = np.abs(raw - np.load(pair / "one.npy").astype(np.float32))
        if raw_err.mean() > 0.4 or raw_err.max() > 1.1:
            raise ValueError("Frame mismatch: " + key)
        g = np.load(pair / "gt.npy").astype(np.float32)
        save(folder, "gt", g)
        g = g.round()
        m = np.load(pair / "mask.npy") > 127
        m = cv2.erode(m.astype("uint8"), np.ones((15, 15), "uint8")) > 0
        flat = flat_dark_mask_1080(np.load(pair / "avg.npy").astype(np.float32), g, m)
        c = np.max(g, axis=2) - np.min(g, axis=2)
        neutral = m & (c < 10)
        colors = m & (c > 30)
        if flat.sum() < 100:
            raise ValueError("insufficient flat area: " + key)
        for name in names:
            p = read(folder / (name + ".png"))
            values = measure(p, g, m, flat, neutral, colors)
            row = dict(
                view=key,
                model=name,
                n_pixels=int(m.sum()),
                n_flat=int(flat.sum()),
                **{
                    k: round(float(v), 5) if v is not None else None
                    for k, v in values.items()
                },
            )
            if key == "office_02__pos01_20261212_194653_v0":
                roi = (140, 534, 208, 664)
                row.update(
                    slat_dn=float(slat_contrast_sigma(p, g, roi)),
                    gt_slat_dn=float(slat_contrast_sigma(g, g, roi)),
                )
            rows.append(row)
        print(key, "V25 -> V26 HQ PSNR", rows[-4]["psnr"], rows[-1]["psnr"], flush=True)
    with (root / "per_view.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
            + (
                []
                if is_dev
                else [s for s in ["slat_dn", "gt_slat_dn"] if s not in rows[0]]
            ),
        )
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for name in names:
        group = [r for r in rows if r["model"] == name]
        metrics = [
            k for k in group[0] if k not in ("view", "model", "n_flat", "n_pixels")
        ]
        summary[name] = {
            k: round(float(np.mean([r[k] for r in group if r.get(k) is not None])), 5)
            for k in metrics
            if any(r.get(k) is not None for r in group)
        }
    summary["views"] = len(rows) // len(names)
    for model in ("v26", "hq"):
        wins = {}
        for k in ("psnr", "ssim", "hpNCC", "chroma_mae", "flat_hf_dn", "flat_band_dn"):
            a = [r[k] for r in rows if r["model"] == model]
            b = [r[k] for r in rows if r["model"] == "v25"]
            wins[k] = int(
                np.sum(
                    np.greater(a, b)
                    if k in ("psnr", "ssim", "hpNCC")
                    else np.less(a, b)
                )
            )
        summary[model + "_wins_vs_v25"] = wins
    print(json.dumps(summary, indent=2, allow_nan=False))
    (root / "scores.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    evaluate(a.cache, a.out, a.dev)
