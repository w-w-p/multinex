"""Audit 64-frame captures and generate supervision, never resampling dark inputs."""

import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from prepare import (
    SOURCE,
    PAIRS,
    ROOT,
    SIZE,
    align_gt_to_dark_1080,
    yuv422_planes_to_rgb,
)


def source_file(root, key, tag):
    take, cam = key.rsplit("_v", 1)
    return root / (take.replace("__", "/") + "_" + tag) / ("video" + cam + ".yuyv")


def frames(path):
    if path.stat().st_size != SIZE * 64:
        raise ValueError(str(path))
    return np.memmap(path, mode="r", dtype=np.uint8, shape=(64, 1080, 960, 4))


def read_mean(path):
    m = json.loads(path.with_suffix(".json").read_text())
    fmt = m["format"]
    assert (
        m["valid"]
        and m["frames"] == 64
        and not m["invalid_frames"]
        and not m["dropped_frames"]
    )
    assert (fmt["width"], fmt["height"], fmt["fourcc"], fmt["bytesperline"]) == (
        1920,
        1080,
        "YUYV",
        3840,
    )
    with path.with_suffix(".csv").open() as f:
        r = list(csv.DictReader(f))
    assert len(r) == 64 and all(
        int(v["frame"]) == i
        and int(v["written"]) == SIZE
        and int(v["offset"]) == SIZE * i
        for i, v in enumerate(r)
    )
    assert all(
        int(b["v4l2_sequence"]) - int(a["v4l2_sequence"]) == 1 for a, b in zip(r, r[1:])
    )
    x = frames(path).reshape(64, 1080, 1920, 2)
    ys = x[:, ::8, ::8, 0].mean((1, 2))
    avg = x.mean(0, dtype=np.float32)
    rgb = yuv422_planes_to_rgb(avg[:, :, 0], avg[:, ::2, 1], avg[:, 1::2, 1])
    return rgb, dict(
        path=str(path), frames=len(x), minY=float(ys.min()), maxY=float(ys.max())
    )


def build(key, group, cache, source):
    d = cache / key
    d.mkdir(parents=True, exist_ok=True)
    stats = dict(key=key, split=group)
    gt, stats["on"] = read_mean(source_file(source, key, "on"))
    if group != "bright_only":
        dark, stats["off"] = read_mean(source_file(source, key, "off"))
        np.save(d / "dark64.npy", dark.astype("float16"))
    if group in ["train", "dev", "compare"]:
        gt, w = align_gt_to_dark_1080(dark, gt)
        part = "val" if group == "compare" else "train"
        m = cv2.imread(str(PAIRS / part / "mask" / (key + ".png")), 0)
        if m is None:
            raise FileNotFoundError(key)
        m = cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST)
        m = cv2.warpAffine(
            m, w, (1920, 1080), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        )
        m = cv2.erode(m, np.ones((9, 9), np.uint8))
        assert (m > 127).mean() > 0.55
        np.save(d / "mask.npy", m)
        stats.update(warp=w.tolist(), valid=float((m > 127).mean()))
    np.save(d / "gt64.npy", gt.astype("float16"))
    print(group, key, flush=True)
    return stats


def prepare(cache, source, jobs):
    base = json.loads((ROOT / "experiments/v26/lab3/config.json").read_text())
    split = dict(
        train=base["train"],
        dev=base["dev"],
        compare=sorted(p.stem for p in (PAIRS / "val/gt").glob("*.png")),
    )
    split["unpaired"] = ["pos09_20261212_192408_v" + str(c) for c in range(4)]
    split["bright_only"] = ["scene01_v" + str(c) for c in range(4)]
    keys = sum(split.values(), [])
    assert len(set(keys)) == len(keys) == 56
    assert [len(v) for v in split.values()] == [32, 4, 12, 4, 4]
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(jobs) as pool:
        work = [
            pool.submit(build, k, g, cache, source) for g in split for k in split[g]
        ]
        stats = [w.result() for w in work]
    files = [s[t]["path"] for s in stats for t in ("on", "off") if t in s]
    assert len(files) == 108 and set(files) == set(
        str(p) for p in source.rglob("*.yuyv")
    )
    manifest = dict(split=split, files=len(files), frames=64 * len(files), items=stats)
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("audited", len(files), len(files) * 64)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--jobs", type=int, default=5)
    args = p.parse_args()
    prepare(args.cache, args.source, args.jobs)
