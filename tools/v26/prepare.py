"""Extract real, native-resolution static pairs. Warp targets only. No resizing of inputs."""

import os
import sys
import json
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval_v25_step1_baseline import align_gt_to_dark_1080
from v25_native1080p_mf import (
    Native1080P5FrameFusion,
    unpack_yuyv_planes,
    yuv422_planes_to_rgb,
)

PAIRS = ROOT / "datasets/lijing_0lc009b2_pairs_20261214"
SOURCE = (
    Path(os.environ.get("MULTINEX_DATA_ROOT", ROOT / "../../../data")) / "night_pairs"
)
SIZE = 1920 * 1080 * 2
cv2.setNumThreads(1)


def read(path, n):
    meta = json.loads(path.with_suffix(".json").read_text())
    fmt = meta["format"]
    assert meta["valid"] and (
        fmt["fourcc"],
        fmt["width"],
        fmt["height"],
        fmt["bytesperline"],
    ) == ("YUYV", 1920, 1080, 3840)
    with path.open("rb") as f:
        buf = f.read(n * SIZE)
    if len(buf) != n * SIZE:
        raise ValueError(path)
    return np.frombuffer(buf, np.uint8).reshape(n, -1)


def decode(x):
    return yuv422_planes_to_rgb(*unpack_yuyv_planes(x))


def prepare(key, split, args):
    dst = args.cache / split / key
    dst.mkdir(exist_ok=True, parents=True)
    if (dst / "meta.json").exists():
        m = json.loads((dst / "meta.json").read_text())
        assert m["bright_frames"] == args.on
        return
    take, cam = key.rsplit("_v", 1)

    def path(tag):
        return (
            args.source
            / (take.replace("__", "/") + "_" + tag)
            / ("video" + cam + ".yuyv")
        )

    raw = read(path("off"), 5)
    bright = read(path("on"), args.on)
    rgb = decode(raw[-1])

    def mean_color(buf):
        yuv = buf.reshape(len(buf), 1080, 1920, 2).mean(0, dtype=np.float32)
        return yuv422_planes_to_rgb(yuv[:, :, 0], yuv[:, 0::2, 1], yuv[:, 1::2, 1])

    anchor = mean_color(raw)
    gt, w = align_gt_to_dark_1080(anchor, mean_color(bright))
    mask = cv2.imread(str(PAIRS / split / "mask" / (key + ".png")), 0)
    mask = cv2.resize(mask, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    mask = cv2.warpAffine(
        mask, w, (1920, 1080), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
    )
    mask = cv2.erode(mask, np.ones((5, 5), "uint8"))
    fusion = Native1080P5FrameFusion(flow_preset="ultrafast", fast_orin=True)
    fused, info = fusion.fuse_burst_yuyv(raw)
    support = np.clip((info["n_eff_map"] - 1) * 0.25, 0, 1)
    # Native RGB + temporal support; float16 preserves fractional fused samples.
    for name, img in [("one", rgb), ("five", fused), ("avg", anchor), ("gt", gt)]:
        np.save(dst / (name + ".npy"), img.astype("float16"))
    np.save(dst / "support.npy", np.rint(support * 255).astype("uint8"))
    np.save(dst / "mask.npy", mask)
    record = dict(
        key=key,
        split=split,
        bright_frames=args.on,
        warp=w.tolist(),
        support=float(support.mean()),
        valid=float((mask > 127).mean()),
        input_y=float(cv2.cvtColor(anchor, cv2.COLOR_RGB2GRAY).mean()),
    )
    (dst / "meta.json").write_text(json.dumps(record))
    print(
        split,
        key,
        "mean %.2f valid %.3f history %.2f"
        % (record["input_y"], record["valid"], record["support"]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--on", type=int, default=16)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    splits = {
        s: sorted(f.stem for f in (PAIRS / s / "gt").glob("*.png"))
        for s in ["train", "val"]
    }
    assert (
        len(splits["train"]) == 36
        and len(splits["val"]) == 12
        and not set(splits["train"]) & set(splits["val"])
    )
    assert not any("pos09_" in x for x in splits["train"])
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(prepare, key, s, args) for s in splits for key in splits[s]]
        for job in jobs:
            job.result()
    (args.cache / "splits.json").write_text(json.dumps(splits, indent=2))
