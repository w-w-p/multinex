"""Synthetic movement stress on real dark frames, evaluated only before enhancement.
Reference = independent mean of frames 5..63. Source = frames 0..4.
The simulated occluder is a patch of the same camera translated 104 pixels.
"""

from pathlib import Path
import csv
import json
import argparse
import numpy as np
import torch
from burst_net import BurstNet
from data import decode
from prepare_full import ROOT, SOURCE, source_file


@torch.no_grad()
def check(args):
    net = BurstNet().eval()
    net.load_state_dict(
        torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)["state"]
    )
    keys = json.loads((args.run / "config.json").read_text())["split"]["compare"]
    summary = {}
    scores = []
    for key in keys:
        path = source_file(args.source, key, "off")
        # Decode a central region only. Full-frame validation is in all_windows.py.
        with path.open("rb") as f:
            raw = np.fromfile(f, dtype=np.uint8, count=64 * 1920 * 1080 * 2).reshape(
                64, 1080, 960, 4
            )
        patch = decode(torch.from_numpy(raw[:, 348:732, 384:576].copy()))
        clean = patch[5:].mean(0)
        target = patch[4]
        gain = (22.0 / target.clamp_max(86).mean((1, 2), keepdim=True)).clamp(
            0.48, 1.65
        )
        region = np.s_[..., 108:276, 108:276]
        for mode in ["still", "one_pixel", "occlusion", "light_step"]:
            x = patch[:5].clone()
            if mode == "one_pixel":
                x[:4] = torch.roll(x[:4], 1, dims=3)
            if mode == "occlusion":
                x[:4, :, 96:288, 96:288] = torch.roll(x[:4], 104, dims=3)[
                    :, :, 96:288, 96:288
                ]
            if mode == "light_step":
                x[:4] = (x[:4] + 24.0).clamp_max(255.0)
            f, s, shift, confidence = net.aggregate(
                (x * gain / 255.0).reshape(1, 15, 384, 384)
            )
            fused = f[0] * 255.0 / gain

            def mae(y):
                return float((y - clean).abs()[region].mean())

            scores.append(
                dict(
                    key=key,
                    case=mode,
                    single=mae(target),
                    avg5=mae(x.mean(0)),
                    learned=mae(fused),
                    support=float(s[region].mean()),
                    dx=float(shift[:, 0][region].mean()),
                )
            )
        del raw
        print(key, flush=True)
    with (args.out / "stress.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scores[0]))
        w.writeheader()
        w.writerows(scores)
    for mode in sorted(set(row["case"] for row in scores)):
        summary[mode] = {
            k: round(float(np.mean([r[k] for r in scores if r["case"] == mode])), 4)
            for k in ["single", "avg5", "learned", "support", "dx"]
        }
    print(summary)
    (args.out / "stress.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=ROOT / "experiments/v261/wide")
    p.add_argument("--out", type=Path, default=ROOT / "video_outputs/v261_lab")
    p.add_argument("--source", type=Path, default=SOURCE)
    check(p.parse_args())
