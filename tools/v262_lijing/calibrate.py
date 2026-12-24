"""Derive dark-tail normalization and burst tolerance from training captures only."""

import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from data import decode
from prepare_full import frames, source_file, SOURCE, ROOT

CACHE = Path(os.environ.get("LIJING_CACHE", "/tmp/multinex_v26_1216_aezy/full"))
EXP = ROOT / "experiments/v262_lijing"
REPORT = ROOT / "video_outputs/v262_lijing"


def splits():
    split = json.loads((CACHE / "manifest.json").read_text())["split"]
    allkeys = sum(
        [split[k] for k in ["train", "dev", "unpaired", "bright_only", "compare"]], []
    )
    assert (
        len(allkeys) == len(set(allkeys))
        and len(split["train"]) == 32
        and len(split["dev"]) == 4
        and len(split["compare"]) == 12
    )
    assert (
        split
        == json.loads(
            (ROOT / "experiments/v261/texture_match/config.json").read_text()
        )["split"]
    )
    return split


def main():
    EXP.mkdir(exist_ok=True, parents=True)
    rows = []
    for key in splits()["train"]:
        buf = frames(source_file(SOURCE, key, "off"))
        a = decode(
            torch.tensor(
                np.array(buf[[0, 1, 2, 3, 4, 29, 30, 31, 32, 33, 59, 60, 61, 62, 63]]),
                device="cuda",
            )
        )
        gain = (
            22 / a[4::5, :, ::8, ::8].clamp_max(86).mean((2, 3)).clamp_min(1)
        ).clamp(0.48, 1.65)
        x = a.reshape(3, 5, 3, 1080, 1920) * gain[:, None, :, None, None] / 255
        tail = torch.quantile(
            x[:, 4, :, ::6, ::6].permute(1, 0, 2, 3).reshape(3, -1), 0.01, dim=1
        )
        mismatch = (
            F.avg_pool2d(x[:, 4] - x.mean(1), 7, 1, 3, count_include_pad=False)
            .abs()
            .mean(1)
        )
        rows.append(
            dict(
                key=key,
                low=tail.tolist(),
                mismatch=torch.quantile(mismatch.flatten(), 0.995).item(),
            )
        )
    info = dict(
        tail=np.median([r["low"] for r in rows], axis=0).tolist(),
        tolerance=float(np.quantile([r["mismatch"] for r in rows], 0.9)),
        train=rows,
    )
    (EXP / "calibration.json").write_text(json.dumps(info, indent=2))
    print(SOURCE, info["tail"], info["tolerance"])


if __name__ == "__main__":
    main()
