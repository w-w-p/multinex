"""Reproduce the static HQ results with float32 ONNX from the original YUYV."""

import argparse
import json
from pathlib import Path
import numpy as np
import cv2
from texture_quality import render_texture
from replay import Ort, save
from run_jetson import decode_file
from prepare_full import SOURCE, source_file, ROOT

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--staged", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(3)
    net = Ort(args.run / "burst.onnx")
    prior = Ort(ROOT / "orin_lijing_deploy/models/lijing_v25_core_960x544.onnx")
    keys = json.loads((args.run / "config.json").read_text())["split"]["compare"]
    assert len(keys) == 12
    for key in keys:
        path = (
            args.staged / (key + ".yuyv")
            if args.staged
            else source_file(args.source, key, "off")
        )
        raw = decode_file(path)[:5]
        imgs, confidence = render_texture(net, raw, prior)
        for name, v in imgs.items():
            assert np.isfinite(v).all()
            save(args.out / key, name, v)
        print(key, round(float(confidence.mean()), 4), flush=True)
