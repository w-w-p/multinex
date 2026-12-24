"""Offline V26.1 native replay. Static baseline images come from the matched V26 run."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from replay import TensorRTRunner, Native1080P5FrameFusion, save, run
from runtime import render
from quality import hq


def decode_file(p):
    return np.memmap(str(p), mode="r", dtype=np.uint8).reshape(-1, 1920 * 1080 * 2)


def measure(tag, images, support):
    row = dict(
        tag=tag,
        mean_history=float(support.mean()),
        low_support=float((support < 0.2).mean()),
    )
    for k, v in images.items():
        y = cv2.cvtColor(v, cv2.COLOR_RGB2GRAY)
        row[k] = dict(mean_y=float(y.mean()), clipped=float((y >= 250).mean()))
    return row


def stills(args, net, prior):
    files = sorted(args.statics.glob("*.yuyv"))
    assert len(files) == 12
    logs = []
    for p in files + sorted(args.lit.glob("video*.yuyv")):
        images, confidence = render(net, decode_file(p)[:5], prior)
        for name, img in images.items():
            save(args.out / p.stem, name, img)
        logs.append(measure(p.stem, images, confidence))
        print(p.stem, round(logs[-1]["mean_history"], 3), flush=True)
    (args.out / "stills.json").write_text(json.dumps(logs, indent=2))


def clip(args, net, prior, baseline):
    footage = decode_file(args.motion)
    log = []
    fusion = Native1080P5FrameFusion(flow_preset="ultrafast", fast_orin=True)
    video = cv2.VideoWriter(
        str(args.out / "comparison.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (1920, 398),
    )
    if not video.isOpened():
        raise OSError("mp4v")
    try:
        for spec in args.segments.split(","):
            begin, end = map(int, spec.split(":"))
            if not 4 <= begin < end <= len(footage):
                raise ValueError(spec)
            for i in range(begin, end):
                raw = footage[i - 4 : i + 1]
                imgs, confidence = render(net, raw, prior)
                fusion.reset()
                old, info = fusion.fuse_burst_yuyv(raw)
                prev_support = np.clip((info["n_eff_map"] - 1) * 0.25, 0, 1)
                prev = run(baseline, imgs["raw"], old, prev_support)
                imgs["hq"] = hq(
                    imgs["raw"], old, prior.infer_rgb_f32(old)[0], prev, prev_support
                )
                tag = "f%03d" % i
                if i in (59, 272, 351):
                    for k, v in imgs.items():
                        save(args.out / tag, k, v)
                tiles = []
                for key, title in [
                    ("raw", "YUYV   1 frame"),
                    ("hq", "V26 HQ   5 frames"),
                    ("hq261", "V26.1 HQ   5 frames"),
                ]:
                    tile = cv2.resize(
                        imgs[key], (640, 360), interpolation=cv2.INTER_AREA
                    )
                    tile = np.ascontiguousarray(
                        np.rint(tile[:, :, ::-1]).clip(0, 255).astype(np.uint8)
                    )
                    tile = cv2.copyMakeBorder(
                        tile, 38, 0, 0, 0, cv2.BORDER_CONSTANT, value=(36, 26, 18)
                    )
                    cv2.putText(
                        tile,
                        "%03d     " % i + title,
                        (15, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68,
                        (165, 230, 180) if key == "hq261" else (240, 236, 229),
                        1,
                        cv2.LINE_AA,
                    )
                    tiles.append(tile)
                video.write(np.hstack(tiles))
                log.append(measure(tag, imgs, confidence))
                if i % 10 == 0:
                    print(tag, flush=True)
    finally:
        video.release()
    (args.out / "motion.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    home = Path.home()
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument(
        "--prior",
        type=Path,
        default=home
        / "lijing_lowlight_orin_v25/models/lijing_v25_core_960x544_fp16.engine",
    )
    p.add_argument(
        "--baseline",
        type=Path,
        default=home / "multinex_v26_lab_1215/models/lab3.engine",
    )
    p.add_argument(
        "--statics", type=Path, default=home / "v25_lab_20261215_01/replay/off"
    )
    p.add_argument(
        "--lit", type=Path, default=home / "v25_lab_20261215_01/captures/sceneA"
    )
    p.add_argument(
        "--motion",
        type=Path,
        default=home / "lijing_lowlight_orin_v25/lab_test_live/video0_lab_test.yuyv",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--segments", default="44:74,257:287,336:366")
    p.add_argument("--mode", choices=["all", "still", "clip"], default="all")
    args = p.parse_args()
    cv2.setNumThreads(3)
    args.out.mkdir(exist_ok=True, parents=True)
    net = TensorRTRunner(str(args.engine))
    prior = TensorRTRunner(str(args.prior))
    if args.mode != "clip":
        stills(args, net, prior)
    if args.mode != "still":
        clip(args, net, prior, TensorRTRunner(str(args.baseline)))
