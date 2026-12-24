"""Measure both V26.1 reconstruction heads against disjoint low-light observations."""

import argparse
import csv
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from burst_net import BurstNet
from data import decode, reference_blocks, split_luma
from texture_loss import luma, down, box
from prepare_full import frames, source_file, SOURCE, ROOT
import numpy as np


def bands(x):
    h = down(x, 8)
    return [x - box(x, 5), h - box(h, 7)]


def corr(a, b, mask):
    def center(v):
        return v - (v * mask).sum() / mask.sum().clamp_min(1.0)

    a, b = center(a), center(b)
    return (a * b * mask).sum() / (
        (a.square() * mask).sum() * (b.square() * mask).sum()
    ).clamp_min(1.0e-12).sqrt()


@torch.inference_mode()
def run(args):
    models = []
    for folder in [args.base, args.run]:
        net = BurstNet().eval()
        net.load_state_dict(
            torch.load(folder / "best.pt", map_location="cpu", weights_only=True)[
                "state"
            ]
        )
        models.append(net.to(device="cuda", memory_format=torch.channels_last))
    for a, b in zip(models[0].align.parameters(), models[1].align.parameters()):
        assert torch.equal(a, b)
    cfg = json.loads((args.run / "config.json").read_text())["split"]
    assert not set(cfg["compare"]) & set(cfg["train"] + cfg["dev"])
    rows = []
    for key in cfg["compare"]:
        raw = frames(source_file(args.source, key, "off"))
        buf = torch.tensor(raw, device="cuda")
        sums = split_luma(buf)
        rgb = torch.cat([decode(buf[i : i + 8]) for i in range(0, 64, 8)])
        mask = (
            torch.tensor(np.load(args.cache / key / "mask.npy"), device="cuda")
            .gt(127)
            .float()[None, None]
        )
        mask = 1 - F.max_pool2d(1 - mask, 17, 1, 8)
        low = down(mask, 8)
        gains = (
            22.0 / rgb[:, :, ::8, ::8].clamp_max(86).mean((2, 3)).clamp_min(1.0)
        ).clamp(0.48, 1.65)
        values = []
        for t in range(60):
            a, b = reference_blocks(t)
            dark = sums[a + b].float().sum(0)[None, None] / 48.0
            f, broad = bands(dark)
            x = (rgb[t : t + 5] * gains[t + 4, :, None, None] / 255.0).reshape(
                1, 15, 1080, 1920
            )
            x = F.pad(x, (0, 0, 0, 8), mode="replicate")
            stats = []
            for net in models:
                with torch.autocast("cuda", dtype=torch.float16):
                    out = net(x)[0].float()[:, :, :1080].clamp(0, 1) * 255.0
                h, q = bands(luma(out))
                stats.extend([corr(h, f, mask), corr(q, broad, low)])
            values.append(torch.stack(stats))
        values = torch.stack(values).cpu().numpy()
        assert np.isfinite(values).all()
        for i, v in enumerate(values):
            rows.append([key, i, *v.tolist()])
        print(key, values.mean(0), flush=True)
        del buf, rgb
    assert len(rows) == 720
    with (args.run / "texture_windows.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["key", "start", "old_fine", "old_broad", "new_fine", "new_broad"])
        w.writerows(rows)
    x = np.array([v[2:] for v in rows])
    print("means", x.mean(0), "win", np.sum(x[:, 2:] > x[:, :2], axis=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--base", type=Path, default=ROOT / "experiments/v261/wide")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE)
    run(p.parse_args())
