"""Measure the frozen Lijing D stages against disjoint, same-light frames."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from transfer_check import (
    D_CFG,
    H,
    OUT,
    SOURCE,
    W,
    corr,
    dark_ref,
    decode,
    hp,
    load_model,
    lum,
    samples,
    source_file,
)


def windows():
    for split in ("train", "dev", "compare"):
        for key in D_CFG["split"][split]:
            yield split, key, source_file(SOURCE, key, "off"), 30
    for split in ("extreme", "mid"):
        for key, path, j, _, _ in samples(split):
            yield split, key, path, j


def bands(y):
    half = F.avg_pool2d(y[None, None], 2, 2)[0, 0]
    return hp(y)[16:-16, 16:-16], hp(half)[8:-8, 8:-8]


@torch.inference_mode()
def run(cache):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net = load_model("D").cuda().to(memory_format=torch.channels_last).eval()
    tap = {}

    def capture(module, inputs, out):
        tap["base"] = out[0, :, :H].clamp(0, 1) * 255

    handle = net.core.register_forward_hook(capture)
    previous = None
    results = []
    for split, key, path, j in windows():
        if previous != path:
            previous = path
            a = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, H, W // 2, 4)
            ref = dark_ref(a, split if split in ("extreme", "mid") else "paired")
            ref_bands = bands(ref)
        rgb = decode(torch.from_numpy(a[j : j + 5].copy()).cuda())
        gain = (
            22 / rgb[-1, :, ::8, ::8].clamp_max(86).mean((1, 2)).clamp_min(1)
        ).clamp(0.48, 1.65)
        x = (rgb * gain[:, None, None] / 255).reshape(1, 15, H, W)
        x = F.pad(x, (0, 0, 0, 8), mode="replicate").contiguous(
            memory_format=torch.channels_last
        )
        final, fused, _ = net(x)
        row = dict(split=split, view=key, first=j, ref_y=float(ref.mean()))
        if cache and split not in ("mid", "extreme"):
            gt = (
                torch.from_numpy(np.load(cache / key / "gt64.npy"))
                .cuda()
                .float()
                .permute(2, 0, 1)
            )
            assert gt.shape == (3, H, W) and 1 < gt.max() <= 255
            # prepare_full already erodes the valid mask by a 9x9 kernel.
            mask = (
                cv2.erode(
                    np.load(cache / key / "mask.npy"), np.ones((11, 11), np.uint8)
                )
                > 127
            )
            mask[:36] = mask[-36:] = False
            mask[:, :36] = mask[:, -36:] = False
            valid = torch.from_numpy(mask).cuda()
            pred = final[0, :, :H] * 255
            row["lit_D"] = float(corr(hp(lum(pred))[valid], hp(lum(gt))[valid]))
            row["lit_avg5"] = float(
                corr(hp(lum(rgb.mean(0)))[valid], hp(lum(gt))[valid])
            )
            row["lit_psnr"] = float(
                -10 * torch.log10(((pred - gt) / 255)[:, valid].square().mean())
            )
        for stage, z in [
            ("avg5", rgb.mean(0)),
            ("fused", (fused[0, :, :H] * 255 / gain[:, None, None]).clamp(0, 255)),
            ("base", tap["base"]),
            ("D", final[0, :, :H] * 255),
        ]:
            y = lum(z)
            row[stage + "_y"] = float(y.mean())
            for suffix, v, r in zip(("", "_half"), bands(y), ref_bands):
                row[stage + suffix] = float(corr(v, r))
        results.append(row)
        if len(results) % 8 == 0:
            print(len(results), split, key, flush=True)
    handle.remove()
    assert len(results) == 96
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "stages.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        type=Path,
        help="Optional tools/v261/prepare_full.py cache of aligned light-on references",
    )
    run(parser.parse_args().cache)
