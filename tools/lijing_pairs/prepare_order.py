"""Rebuild independent low-frequency rank references with the original PNG registration."""

import sys
import itertools
import json
import concurrent.futures
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/lijing_0lc009b2"))
import prepare_night_pairs as pair  # noqa: E402

NAME = "lijing_order_20261221"
CACHE = ROOT / "experiments" / NAME / "refs"
DATA = Path(pair.OUT_ROOT)
A = [i for i in range(32) if 1 <= i % 8 <= 6]
B = [i + 32 for i in A]
assert len(A) == len(B) == 24 and not set(A + B).intersection(pair.SINGLE_FRAME_INDICES)


def make(item):
    group, k = item
    take, cam = k.rsplit("_v", 1)
    src = Path(pair.SRC_ROOT)

    def read(kind):
        path = src / (take.replace("__", "/") + "_" + kind) / f"video{cam}.yuyv"
        assert path.stat().st_size == 64 * 1920 * 1080 * 2
        return pair.load_yuyv_burst_960(str(path))

    off = read("off")
    avg = off.mean(0)
    lit = read("on").mean(0)
    warp, shift, *_ = pair.ecc_align_dark_to_gt(avg, lit)

    def align(v):
        return pair.apply_ecc_warp(v, warp)

    def mae(d, s, x):
        p = DATA / group / d / (k + s + ".png")
        target = cv2.imread(str(p))[:, :, ::-1].astype("f")
        return float(np.abs(target - np.clip(x + 0.5, 0, 255).astype("uint8")).mean())

    errors = [
        mae("dark_1f", "_f00", align(off[0])),
        mae("dark_mfnr", "_64f", align(avg)),
        mae("gt", "", lit),
    ]
    if errors[0] > 0.02:
        # Match the original resampling grid, even when OpenCV's ECC solution drifts slightly.
        target = cv2.imread(str(DATA / group / "dark_1f" / (k + "_f00.png")))[
            ::9, ::9, ::-1
        ].astype("f")
        yy, xx = np.mgrid[:540:9, :960:9].astype("f")

        def err(w):
            mx = w[0, 0] * xx + w[0, 1] * yy + w[0, 2]
            my = w[1, 0] * xx + w[1, 1] * yy + w[1, 2]
            im = cv2.remap(
                off[0], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            return np.abs(np.rint(im).clip(0, 255) - target).mean()

        for step in (0.32, 0.16, 0.08, 0.04, 0.02, 0.01, 0.005, 0.0025):
            trials = [warp]
            for dx, dy, da in itertools.product(range(-2, 3), repeat=3):
                delta = cv2.getRotationMatrix2D(
                    (480, 270), np.degrees(da * step / 400), 1.0
                )
                delta[:, 2] += np.array([dx, dy]) * step
                trials.append((warp @ np.vstack((delta, [0.0, 0.0, 1.0]))).astype("f"))
            warp = min(trials, key=err)
        shift = np.linalg.norm(warp[:, 2])
        errors[:2] = [
            mae("dark_1f", "_f00", align(off[0])),
            mae("dark_mfnr", "_64f", align(avg)),
        ]
    assert max(errors) < 0.05, (k, errors)
    refs = np.stack(
        [cv2.cvtColor(align(off[ix].mean(0)), cv2.COLOR_RGB2GRAY) for ix in (A, B)], -1
    )
    arr = np.rint(refs.clip(0, 255) * 128.0).astype("<u2")
    np.save(CACHE / (k + ".npy"), arr)
    print(group, k, errors, flush=True)
    return dict(view=k, group=group, mae=errors, shift=float(shift), warp=warp.tolist())


if __name__ == "__main__":
    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True, parents=True)
    items = [
        (d, g.stem)
        for d in ("train", "val")
        for g in sorted((DATA / d / "gt").glob("*.png"))
        if not g.stem.startswith("pos09_")
    ]
    assert len(items) == 48
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(make, items))
    (CACHE / "audit.json").write_text(
        json.dumps(
            dict(A=A, B=B, excluded=pair.SINGLE_FRAME_INDICES, rows=rows), indent=2
        )
    )
