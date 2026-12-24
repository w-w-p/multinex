"""Same scenes, different burst. Quantify repeatability, never used for model selection."""

import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from prepare import SOURCE, decode, Native1080P5FrameFusion, SIZE
from replay import ROOT, Ort, run
from quality import hq
from score import read, flat_dark_mask_1080, to_y, hp_ncc_sigma, band


def evaluate(cache, out, source):
    v25 = Ort(ROOT / "orin_lijing_deploy/models/lijing_v25_core_960x544.onnx")
    v26 = Ort(ROOT / "experiments/v26/lab3/v26.onnx")
    rows = []
    for key in json.loads((cache / "splits.json").read_text())["val"]:
        pair = cache / "val" / key
        take, cam = key.rsplit("_v", 1)
        filename = (
            source / (take.replace("__", "/") + "_off") / ("video" + cam + ".yuyv")
        )
        assert filename.stat().st_size >= 64 * SIZE
        g = read(out / key / "gt.png")
        m = np.load(pair / "mask.npy") > 127
        m = cv2.erode(m.astype("uint8"), np.ones((15, 15), "uint8")) > 0
        flat = flat_dark_mask_1080(np.load(pair / "avg.npy").astype(np.float32), g, m)
        first = {}
        for start in (0, 59):
            with open(filename, "rb") as f:
                f.seek(start * SIZE)
                raw = np.frombuffer(f.read(5 * SIZE), np.uint8).reshape(5, -1)
            one = decode(raw[-1])
            alg = Native1080P5FrameFusion(flow_preset="ultrafast", fast_orin=True)
            source5, info = alg.fuse_burst_yuyv(raw)
            support = np.clip((info["n_eff_map"] - 1) * 0.25, 0, 1)
            p = v25.infer_rgb_f32(source5)[0]
            v = run(v26, one, source5, support)
            h = hq(one, source5, p, v, support)
            for tag, img in [("v25", p), ("v26", v), ("hq", h)]:
                u = np.rint(img).astype(np.float32)
                if start == 0:
                    first[tag] = to_y(u)[flat]
                else:
                    rows.append(
                        dict(
                            view=key,
                            model=tag,
                            psnr=10 * np.log10(255**2 / ((u - g)[m] ** 2).mean()),
                            hpNCC=hp_ncc_sigma(u, g, m),
                            flat_band_dn=band(to_y(u - g))[flat].std(),
                            repeat_mae_dn=np.abs(first[tag] - to_y(u)[flat]).mean(),
                        )
                    )
        print(key, flush=True)
    with (out / "repeat.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name in first:
        print(
            name,
            {
                k: float(np.mean([r[k] for r in rows if r["model"] == name]))
                for k in list(rows[0])[2:]
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE)
    args = p.parse_args()
    evaluate(args.cache, args.out, args.source)
