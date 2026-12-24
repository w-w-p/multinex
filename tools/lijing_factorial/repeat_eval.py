"""Separate temporally variable high frequencies from repeatable contrast on static clips."""

import csv

import cv2
import numpy as np
import torch

from grid_eval import (
    OUT,
    H,
    W,
    OFFICE,
    FLOOR,
    samples,
    dark_ref,
    hp,
    lum,
    corr,
    predict,
    load_models,
    load_model,
    write_csv,
    summarize,
)


def captures():
    for group in ("mid", "extreme"):
        for name, path, start, _, _ in samples(group):
            if not start:
                yield group, name, path, list(range(0, 51, 10))
    for name, path, start, _, _ in samples("paired"):
        if start == 30 and name in [OFFICE, FLOOR]:
            yield (
                "blinds" if name == OFFICE else "floor",
                name,
                path,
                [0, 10, 20, 30, 40, 50],
            )


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models, _ = load_models()
    models["Sharp"] = load_model("Sharp")
    rows = []
    for group, key, path, starts in captures():
        a = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, H, W // 2, 4)
        if group in ("blinds", "floor"):
            rest = sorted(set(range(64)) - set(i + j for i in starts for j in range(5)))
            assert len(rest) == 34
            ref = (
                torch.from_numpy(a[rest].reshape(34, H, W, 2)[:, :, :, 0].copy())
                .cuda()
                .float()
                .mean(0)
            )
        else:
            ref = dark_ref(a, group)
        crop = {
            "blinds": np.s_[534:664, 140:208],
            "floor": np.s_[795:966, 750:1150],
        }.get(group, np.s_[16:-16, 16:-16])
        ref_hp = hp(ref)[crop]
        # Use disjoint five-frame windows. Apply no image normalization to the predictions.
        vals = {}
        for j in starts:
            b = torch.from_numpy(a[j : j + 5].copy()).cuda()
            for tag, p in predict(b, models):
                vals.setdefault(tag, []).append(hp(lum(p))[crop].contiguous())
        for tag, v in vals.items():
            z = torch.stack(v)
            mean = z.mean(0)
            fixed = mean.std()
            variable = z.var(0).mean().sqrt()
            signal = (mean * (ref_hp - ref_hp.mean())).mean() / ref_hp.std()
            rows.append(
                dict(
                    group=group,
                    view=key,
                    model=tag,
                    corr_single=float(torch.stack([corr(i, ref_hp) for i in v]).mean()),
                    corr_avg=float(corr(mean, ref_hp)),
                    temporal_dn=float(variable),
                    aligned_dn=float(signal),
                    averaged_std=float(fixed),
                )
            )
        print(group, key, flush=True)
    write_csv(OUT / "repeat_views.csv", rows)
    write_csv(OUT / "repeat_summary.csv", summarize(rows, ("group", "model")))
    with (OUT / "summary.csv").open() as f:
        check = {
            (r["group"], r["model"]): float(r["dark_corr"]) for r in csv.DictReader(f)
        }
    for r in summarize(rows, ("group", "model")):
        if r["group"] in ("mid", "extreme"):
            assert abs(check[r["group"], r["model"]] - r["corr_single"]) < 1e-5
    print("Repeat checks complete", len(rows), flush=True)


if __name__ == "__main__":
    run()
