"""Fit 4x4 block luminance variance to the five independent short captures, train only."""

from fit262 import TRAIN, sid
import torch
import json
from pathlib import Path
import numpy as np
from torch.nn import functional as F


def fit():
    sid.initialize()
    w = torch.tensor([0.2126, 0.7152, 0.0722], device="cuda") @ sid.MAT.reshape(3, 3)
    lo = torch.tensor(
        [-0.01, 0.004, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7], device="cuda"
    )
    positions = []
    for row in TRAIN:
        f = sid.load(row)[::1, ::1, :15].reshape(sid.H, sid.W, 5, 3)
        lum = torch.matmul(f.float(), w).permute(2, 0, 1)
        lum = F.avg_pool2d(lum, 4)
        var, mean = torch.var_mean(lum, 0)
        # Exclude split-block edges and sparse levels, pool robust scene medians.
        rows = []
        for start, end in zip(lo[:-1], lo[1:]):
            mask = (mean >= start) & (mean < end)
            rows.append(
                [
                    mean[mask].median().item(),
                    var[mask].median().item() / 0.83917,
                    mask.sum().item(),
                ]
            )
        positions.append(rows)
    r = np.asarray(positions)
    keep = r[:, :, 2] >= 150
    v = np.nanmedian(np.where(keep[:, :, None], r, np.nan), axis=0)
    idx = np.isfinite(v[:, 0]) & (v[:, 0] < 0.4)
    a, b = np.polyfit(v[idx, 0], v[idx, 1], 1, w=1 / np.maximum(v[idx, 1], 1e-7))
    result = dict(a=max(a, 0.0), b=max(b, 1.0e-7), scenes=len(TRAIN), bins=v.tolist())
    Path("experiments/v263/noise.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    fit()
