"""Single change: RGB min/max backend. Batch one, same resident RGB inputs."""

import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from eval_order import samples, OUT, get_frames, data, save_csv
from matched_pipeline import load_net, run


def bursts(source):
    for scene, view, start, f, *_ in samples():
        yield scene, view, start + 4, f
    record = json.loads((OUT / "motion/record.json").read_text())
    assert data.sha(source) == record["sha256"]
    raw = np.memmap(source, dtype="uint8", mode="r").reshape(-1, 1080, 960, 4)
    for j, center in enumerate((59, 166, 272, 351)):
        first = j * 34 if len(raw) == 136 else center - 19
        frames = np.concatenate(
            [get_frames(raw, first + i) for i in range(0, 30, 5)]
            + [get_frames(raw, first + 29)[1:]]
        )
        for t in range(4, 34):
            yield "motion", str(center), center + t - 19, frames[t - 4 : t + 1]


def trial(raw, stage):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = load_net()
    rows = []
    for i, (scene, view, end, f) in enumerate(bursts(raw)):
        if i == 0:
            for k in range(6):
                run(model, f, stage, fast=bool(k % 2))
        output = {}
        record = dict(scene=scene, view=view, last=end)
        for fast in (False, True) if i % 2 == 0 else (True, False):
            torch.cuda.synchronize()
            t = time.perf_counter()
            output[fast] = run(model, f, stage, fast=fast)
            torch.cuda.synchronize()
            record["opencv_ms" if fast else "numpy_ms"] = 1000 * (
                time.perf_counter() - t
            )
        record["max_delta"] = float(np.max(abs(output[True] - output[False])))
        assert record["max_delta"] == 0, record
        rows.append(record)
        if len(rows) % 30 == 0:
            print(stage, len(rows), flush=True)
    assert len(rows) == 156
    save_csv(OUT / f"bench_{stage}.csv", rows)
    summary = dict(
        gpu=torch.cuda.get_device_name(),
        stage=stage,
        torch=str(torch.__version__),
        opencv=cv2.__version__,
        n=len(rows),
        max_delta=max(r["max_delta"] for r in rows),
    )
    for col in ("numpy_ms", "opencv_ms"):
        t = np.array([r[col] for r in rows])
        summary[col] = dict(p50=float(np.median(t)), p95=float(np.percentile(t, 95)))
    (OUT / f"bench_{stage}.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("stage", choices=("texture", "fallback"))
    args = parser.parse_args()
    trial(args.raw, args.stage)
