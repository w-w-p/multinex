"""Frozen-weight, full-resolution transfer checks on independent Lijing captures.

Run from the repository root in the training environment. No adaptation or GT exposure matching.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

# Existing model packages use sibling imports and require their source directories.
# ruff: noqa: E402
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / x)
    for x in (
        "tools/v262_lijing",
        "tools/v262",
        "tools/v261",
        "tools/v26",
        "orin_lijing_deploy",
        ".",
    )
]
from benchmark_multinex import build_model
from data import decode
from lab_model import Lab
from prepare_full import source_file, SOURCE, PAIRS
from runtime import pack5
from train_lab import load_model

OUT = ROOT / "video_outputs/single_mirror_test/transfer_20261219"
EXP = ROOT / "experiments"
H, W = 1080, 1920
BASE = EXP / "v262_lijing"
D_CFG = json.loads((BASE / "D/config.json").read_text())
OFFICE = "office_02__pos01_20261212_194653_v0"
FLOOR = "pos04_20261212_190612_v1"
SINGLES = {"one_office": "lijing_01_office", "one_floor": "lijing_06_floor"}
WEIGHTS = {"LOL2": "LOL-v2-real", "LOL1": "LOL-v1", "NoRef": "dagger_NoRef"}
PATHS = {
    k: ROOT / ("pretrained_weights/Multinex_" + v + ".pth") for k, v in WEIGHTS.items()
}
PATHS.update(
    {k: EXP / "single_mirror_test" / (v + "_scratch.pt") for k, v in SINGLES.items()}
)
PATHS.update({k: BASE / k / "best.pt" for k in ("D", "Sharp")})


def models():
    nets = {}
    for k, path in PATHS.items():
        if k in WEIGHTS:
            mod = build_model("multinex")
            mod.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)["params"],
                strict=True,
            )
        elif k in SINGLES:
            mod = Lab(D_CFG["calibration"], compact=True)
            mod.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True), strict=True
            )
        else:
            mod = load_model(k)
        nets[k] = (
            mod.cuda()
            .to(memory_format=torch.channels_last)
            .eval()
            .requires_grad_(False)
        )
    return nets


def lum(rgb):
    return rgb[0] * 0.299 + rgb[1] * 0.587 + rgb[2] * 0.114


def hp(x):
    return x - F.avg_pool2d(x[None, None], 5, 1, 2, count_include_pad=False)[0, 0]


def corr(a, b):
    u, v = a - a.mean(), b - b.mean()
    return (u * v).mean() / (
        (u.square().mean() * v.square().mean()).sqrt().clamp_min(1e-10)
    )


def write(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = x.permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()
    assert cv2.imwrite(str(path), im[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])


def predict(b, net, paired):
    rgb = decode(b)
    raw = rgb[-1]
    avg = rgb.mean(0)
    yield "raw", raw
    yield "avg5", avg
    gain = (22 / raw[:, ::8, ::8].clamp_max(86).mean((1, 2)).clamp_min(1)).clamp(
        0.48, 1.65
    )

    def pack(g):
        x = (rgb * g[:, None, None] / 255).reshape(1, 15, H, W)
        return F.pad(x, (0, 0, 0, 8), mode="replicate").contiguous(
            memory_format=torch.channels_last
        )

    burst = pack(gain)
    for k in ("D", "Sharp", "one_office", "one_floor"):
        result, merge, _ = net[k](burst)
        if k == "D":
            yield "D_fused", (merge[0, :, :H] * 255 / gain[:, None, None]).clamp(0, 255)
        yield k, result[0, :, :H].clamp(0, 1) * 255
    if not paired:
        yield (
            "D_unit_gain",
            net["D"](pack(torch.ones_like(gain)))[0][0, :, :H].clamp(0, 1) * 255,
        )
    for key in WEIGHTS:
        for n, img in [(1, raw), (5, avg)]:
            x = (img[None] / 255).contiguous(memory_format=torch.channels_last)
            yield key + "_" + str(n), net[key](x)[0].clamp(0, 1) * 255


def pairs(key, warps):
    gt = cv2.imread(str(ROOT / "video_outputs/v261_texture" / key / "gt.png"))
    mask = cv2.imread(str(PAIRS / "val/mask" / (key + ".png")), 0)
    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    mask = cv2.warpAffine(
        mask,
        np.asarray(warps[key], dtype="f"),
        (W, H),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    )
    mask = cv2.erode(mask, np.ones((19, 19), np.uint8)) > 127
    mask[:36] = mask[-36:] = False
    mask[:, :36] = mask[:, -36:] = False
    gt = torch.from_numpy(gt[:, :, ::-1].copy()).cuda().permute(2, 0, 1).float()
    return gt, torch.from_numpy(mask).cuda()


def samples(group):
    if group == "paired":
        warp = json.loads(
            (ROOT / "video_outputs/isx031_static_check/registration.json").read_text()
        )
        assert set(warp) == set(D_CFG["split"]["compare"]) and len(warp) == 12
        for key in sorted(warp):
            seq = [30] if key not in (OFFICE, FLOOR) else [0, 30]
            gt, mask = pairs(key, warp)
            for start in seq:
                yield key, source_file(SOURCE, key, "off"), start, gt, mask
    else:
        day = "18" if group == "mid" else "19"
        path = ROOT / ("datasets/lijing_0lc009b2_validation_202612" + day)
        records = json.loads((path / "validation.json").read_text())["takes"]
        take = next(
            t
            for t in records
            if t["frames_per_camera"] == (450 if day == "18" else 192)
        )
        assert take["accepted"]
        for s in take["streams"]:
            for start in [0, 10, 20, 30, 40, 50]:
                yield (
                    Path(s["file"]).stem,
                    path / take["name"] / s["file"],
                    start,
                    None,
                    None,
                )


def dark_ref(a, group):
    if group == "paired":
        # Avoid both [0..4] and [30..34]; the same reference for every method and window.
        indices = list(range(7, 29)) + list(range(37, 59))
    else:
        indices = list(range(64, 192))
    return (
        torch.from_numpy(a[indices].reshape(len(indices), H, W, 2)[:, :, :, 0].copy())
        .cuda()
        .float()
        .mean(0)
    )


@torch.inference_mode()
def run(group):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    out = OUT / group
    out.mkdir(exist_ok=True, parents=True)
    net = models()
    (out / "weights.json").write_text(
        json.dumps(
            {
                k: [
                    str(v.relative_to(ROOT)),
                    hashlib.sha256(v.read_bytes()).hexdigest(),
                ]
                for k, v in PATHS.items()
            },
            indent=2,
        )
    )
    previous = None
    scores = []
    for name, path, j, gt, mask in samples(group):
        if previous != name:
            previous = name
            a = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, H, W // 2, 4)
            ref = dark_ref(a, group)
            rh = hp(ref)[16:-16, 16:-16]
            low = ref <= torch.quantile(ref, 0.1)
            if gt is not None:
                gh = hp(lum(gt))[mask]
            print(group, name, "Y", round(float(ref.mean()), 2), flush=True)
        b = torch.from_numpy(a[j : j + 5].copy()).cuda()
        if name == "video0" and j == 0:
            # Check against the real deployment packer for each lighting regime.
            raw, g, x = pack5(np.array(a[j : j + 5]).reshape(5, -1))
            rgb = decode(b)
            gain = (
                22 / rgb[-1, :, ::8, ::8].clamp_max(86).mean((1, 2)).clamp_min(1)
            ).clamp(0.48, 1.65)
            # Compare RGB decoding separately from reduction order (NumPy vs GPU).
            print("Gain (NumPy, GPU)", g, gain.cpu().numpy(), flush=True)
            np.testing.assert_allclose(g, gain.cpu().numpy(), rtol=0.001)
            err = np.abs(
                x[:H]
                - (rgb * torch.from_numpy(g).cuda()[:, None, None])
                .reshape(15, H, W)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
            assert err.max() < 0.025, err.max()
        save = (
            group == "paired" and name in (OFFICE, FLOOR, "pos10_20261212_192724_v0")
        ) or (group != "paired" and j == 0)
        if save and gt is not None:
            write(out / name / "gt.png", gt)
        for method, x in predict(b, net, gt is not None):
            assert torch.isfinite(x).all()
            y = lum(x)
            hi = hp(y)
            hv = hi[16:-16, 16:-16]
            stats = dict(
                group=group,
                view=name,
                first=j,
                method=method,
                mean_y=float(y.mean()),
                darkest10=float(y[low].mean()),
                texture=float(corr(hv, rh)),
                texture_std=float(hv.std()),
                mean_chroma=float((x - y).abs().mean()),
                lit_corr=None,
                lit_scale=None,
                lit_psnr=None,
                window_y=None,
                floor_y=None,
            )
            if gt is not None:
                stats.update(
                    lit_corr=float(corr(hi[mask], gh)),
                    lit_scale=float(hi[mask].std() / gh.std()),
                    lit_psnr=-10
                    * math.log10(float(((x - gt) / 255)[:, mask].square().mean())),
                )
            if group == "extreme" and name == "video0":
                stats.update(
                    window_y=float(y[381:607, 603:1033].mean()),
                    floor_y=float(y[720:922, 738:1200].mean()),
                )
            scores.append(stats)
            if save and method in [
                "raw",
                "avg5",
                "D",
                "Sharp",
                "one_office",
                "one_floor",
                "LOL2_1",
                "LOL2_5",
                "D_unit_gain",
                "LOL1_5",
                "NoRef_5",
            ]:
                write(out / name / f"{method}_{j}.png", x)
        with (out / "metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=scores[0].keys())
            w.writeheader()
            w.writerows(scores)
    assert len(scores) == (14 * 13 if group == "paired" else 24 * 14)
    print("Complete", group, len(scores), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", nargs="+", choices=("extreme", "mid", "paired"))
    for g in p.parse_args().group:
        run(g)
