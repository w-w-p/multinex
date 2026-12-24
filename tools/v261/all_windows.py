"""Offline 64-frame sweep on the selected weights, every overlapping causal start."""

import argparse
import csv
import json
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
from burst_net import BurstNet
from data import decode
from prepare_full import source_file, frames, SOURCE
from train import luma


@torch.inference_mode()
def test(a):
    model = BurstNet()
    state = torch.load(a.run / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["state"])
    model.cuda().eval().to(memory_format=torch.channels_last)
    splits = json.loads((a.cache / "manifest.json").read_text())["split"]
    metrics = []
    for group in ["dev", "compare", "train"]:
        for key in splits[group]:

            def read(name):
                return (
                    torch.from_numpy(np.load(a.cache / key / (name + ".npy")))
                    .cuda()
                    .float()
                )

            gt = read("gt64").permute(2, 0, 1)[None]
            dark = read("dark64").permute(2, 0, 1)[None]
            mask = (read("mask")[None, None] > 127).float()
            valid = 1.0 - F.max_pool2d(1 - mask, 15, 1, 7)

            def mean(x):
                return (x * valid).mean() / valid.mean()

            path = source_file(a.source, key, "off")
            sensor = frames(path)
            rgb = torch.cat(
                [
                    decode(torch.tensor(sensor[i : i + 8], device="cuda"))
                    for i in range(0, 64, 8)
                ],
                dim=0,
            )
            gains = (
                22.0 / rgb[:, :, ::8, ::8].clamp_max(86.0).mean((2, 3)).clamp_min(1.0)
            ).clamp(0.48, 1.65)
            previous = None
            values = []
            for start in range(60):
                gain = gains[start + 4][None, :, None, None]
                burst = rgb[start : start + 5] * gain / 255.0
                x = F.pad(
                    burst.reshape(1, 15, 1080, 1920), (0, 0, 0, 8), mode="replicate"
                )
                with torch.autocast("cuda", dtype=torch.float16):
                    p, fused, conf = model(
                        x.contiguous(memory_format=torch.channels_last)
                    )
                p = p[:, :, :1080].float().clamp(0.0, 1.0) * 255.0
                y = luma(p)
                obs = fused[:, :, :1080] * 255.0 / gain
                values.append(
                    torch.stack(
                        [
                            10 * torch.log10(255**2 / mean((p - gt).square())),
                            mean((y - luma(gt)).abs()),
                            mean((y - previous).abs())
                            if previous is not None
                            else y.new_zeros(()),
                            mean((obs - dark).abs()),
                            mean((rgb[start + 4 : start + 5] - dark).abs()),
                            mean(
                                (
                                    rgb[start : start + 5].mean(0, keepdim=True) - dark
                                ).abs()
                            ),
                            mean(conf[:, :, :1080]),
                        ]
                    )
                )
                previous = y
            rows = torch.stack(values).cpu().numpy()
            if not np.isfinite(rows).all():
                raise ArithmeticError(key)
            for i, row in enumerate(rows):
                metrics.append([group, key, i, *row])
            print(group, key, np.round(rows.mean(0), 3), flush=True)
            del rgb
    assert len(metrics) == 48 * 60
    with (a.out / "windows.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "split",
                "key",
                "start",
                "psnr_rgb",
                "mae_y",
                "temporal_mae_y",
                "fused_mae",
                "single_mae",
                "avg5_mae",
                "support",
            ]
        )
        w.writerows(metrics)
    summary = {}
    for part in ["train", "dev", "compare"]:
        x = np.asarray([r[2:] for r in metrics if r[0] == part], dtype=np.float64)
        summary[part] = dict(
            windows=len(x),
            psnr=float(x[:, 1].mean()),
            mae_y=float(x[:, 2].mean()),
            temporal_mae_y=float(x[x[:, 0] > 0, 3].mean()),
            fused_mae=float(x[:, 4].mean()),
            single_mae=float(x[:, 5].mean()),
            avg5_mae=float(x[:, 6].mean()),
            support=float(x[:, 7].mean()),
        )
    (a.out / "windows.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    test(p.parse_args())
