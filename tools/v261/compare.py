"""Parity check and full-frame paired comparison using the frozen V26 masks and GT."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import cv2
from score import read, measure, flat_dark_mask_1080, slat_contrast_sigma
from prepare import ROOT
from replay import save

cv2.setNumThreads(2)


def evaluate(cache, ref, out):
    models = ["v26", "v261", "hq", "hq261"]
    rows = []
    for key in json.loads((cache / "splits.json").read_text())["val"]:
        previous = ref / key
        here = out / key
        pair = cache / "val" / key
        if not np.array_equal(read(here / "raw.png"), read(previous / "raw.png")):
            raise ValueError("Frame mismatch " + key)
        g = read(previous / "gt.png")
        assert np.max(np.abs(g - np.load(pair / "gt.npy").astype("f"))) < 0.51
        save(here, "gt", g)
        m = np.load(pair / "mask.npy") > 127
        m = cv2.erode(m.astype("uint8"), np.ones((15, 15), "uint8")) > 0
        flat = flat_dark_mask_1080(np.load(pair / "avg.npy").astype("f"), g, m)
        spread = g.max(2) - g.min(2)
        for model in models:
            if model in ["v26", "hq"]:
                im = read(previous / (model + ".png"))
                save(here, model, im)
            else:
                im = read(here / (model + ".png"))
            val = measure(im, g, m, flat, m & (spread < 10), m & (spread > 30))
            row = dict(
                view=key,
                model=model,
                **{k: float(v) if v is not None else None for k, v in val.items()},
            )
            if key == "office_02__pos01_20261212_194653_v0":
                row["blinds_dn"] = float(
                    slat_contrast_sigma(im, g, (140, 534, 208, 664))
                )
            rows.append(row)
        print(
            key, "HQ old / new", *[round(r["psnr"], 3) for r in rows[-2:]], flush=True
        )
    with (out / "per_view.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["view", "model", *val.keys(), "blinds_dn"]
        )
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for name in models:
        selected = [r for r in rows if r["model"] == name]
        summary[name] = {
            k: float(np.mean([r[k] for r in selected if r.get(k) is not None]))
            for k in [*val.keys(), "blinds_dn"]
        }
        prev = json.loads((ref / "scores.json").read_text())
        if name in prev:
            for k in ("ssim", "hpNCC", "psnr", "flat_band_dn"):
                if abs(summary[name][k] - prev[name][k]) > 0.0001:
                    raise ValueError((name, k, "baseline mismatch"))
    for new, old in [("v261", "v26"), ("hq261", "hq")]:
        wins = {}
        for name in (
            "psnr",
            "ssim",
            "hpNCC",
            "chroma_mae",
            "flat_band_dn",
            "flat_hf_dn",
        ):
            a, b = [
                np.asarray([r[name] for r in rows if r["model"] == k])
                for k in (new, old)
            ]
            wins[name] = int(
                np.sum(a > b if name in ("psnr", "ssim", "hpNCC") else a < b)
            )
        summary[new + "_wins"] = wins
    for k in ("video1", "video3"):
        if (out / k).exists():
            if not np.array_equal(
                read(out / k / "raw.png"), read(out / k / "hq261.png")
            ):
                raise ValueError("day mismatch")
            save(out / k, "hq", read(ref / k / "hq.png"))
    (out / "scores.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--ref", type=Path, default=ROOT / "video_outputs/v26_lab")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    evaluate(args.cache, args.ref, args.out)
