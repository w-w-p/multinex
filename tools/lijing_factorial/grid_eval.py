"""Predefined static evaluation of matched last-step EMAs on original YUYV captures."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

# ruff: noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "single_mirror_test"))
from transfer_check import (
    H,
    W,
    ROOT,
    OFFICE,
    FLOOR,
    write,
    samples,
    decode,
    hp,
    corr,
    dark_ref,
    lum,
)
from motion_eval import load_models, write_csv, NAME
from calibrate import CACHE, splits, SOURCE
from prepare_full import source_file
from train_lab import load_model

EXP = ROOT / "experiments" / NAME
OUT = ROOT / "video_outputs" / NAME
OTHER = "pos10_20261212_192724_v0"
ROIS = {
    OFFICE: {
        "blinds": (140, 534, 208, 664),
        "mesh": (340, 536, 430, 610),
        "tape": (720, 830, 960, 990),
    },
    FLOOR: {"marble": (750, 795, 1150, 966), "seam": (1130, 732, 1516, 961)},
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_train():
    configs = {
        tag: json.loads((EXP / tag / "config.json").read_text()) for tag in "ABCD"
    }
    for key in (
        "calibration",
        "script_sha",
        "params",
        "split",
        "peak_lr",
        "steps",
        "seed",
        "real",
        "synth",
        "patch",
        "teacher",
    ):
        assert all(c[key] == configs["A"][key] for c in configs.values())
    assert (
        configs["A"]["initial_sha"]
        == configs["C"]["initial_sha"]
        != configs["D"]["initial_sha"]
        == configs["B"]["initial_sha"]
    )
    assert configs["A"]["script_sha"] == sha(Path(__file__).with_name("train_grid.py"))
    for f in ("coverage.json", "batches.json"):
        assert len({sha(EXP / k / f) for k in configs}) == 1
    cv = json.loads((EXP / "A/coverage.json").read_text())
    assert min(min(r["per_start"]) for r in cv["coverage"].values()) > 0
    assert len(json.loads((EXP / "A/batches.json").read_text())) == 3
    summary = []
    for tag in configs:
        info = json.loads((EXP / tag / "done.json").read_text())
        rows = [
            json.loads(t)
            for t in (EXP / tag / "metrics.jsonl").read_text().splitlines()
        ]
        assert rows[-1]["step"] == info["steps"] == 3000
        assert all(r["all_windows"] for r in rows[1:])
        summary.append(
            dict(
                model=tag,
                init=configs[tag]["init"],
                loss=configs[tag]["objective"],
                seconds=info["seconds"],
                steps=info["steps"],
                best_step=info["best_step"],
                select_best=info["score"],
                select_last=rows[-1]["score"],
                dev_psnr=rows[-1]["psnr"],
                dev_fine=rows[-1]["fine_corr"],
                dev_flat=rows[-1]["flat"],
            )
        )
    write_csv(OUT / "training.csv", summary)


def windows():
    for key in splits()["train"]:
        d = CACHE / key
        gt = (
            torch.from_numpy(np.load(d / "gt64.npy"))
            .cuda()
            .float()
            .permute(2, 0, 1)
            .round()
            .clamp(0, 255)
        )
        mask = cv2.erode(np.load(d / "mask.npy"), np.ones((11, 11), np.uint8)) > 127
        mask[:36] = mask[-36:] = False
        mask[:, :36] = mask[:, -36:] = False
        yield (
            "train",
            key,
            source_file(SOURCE, key, "off"),
            30,
            gt,
            torch.from_numpy(mask).cuda(),
        )
    for group in ["paired", "mid", "extreme"]:
        for key, path, j, gt, m in samples(group):
            if group != "paired" or j == 30:
                yield group, key, path, j, gt, m


def predict(b, models):
    rgb = decode(b)
    yield "raw", rgb[-1]
    yield "avg5", rgb.mean(0)
    gain = (22 / rgb[-1, :, ::8, ::8].clamp_max(86).mean((1, 2)).clamp_min(1)).clamp(
        0.48, 1.65
    )
    x = (rgb * gain[:, None, None] / 255.0).reshape(1, 15, H, W)
    x = F.pad(x, (0, 0, 0, 8), mode="replicate").contiguous(
        memory_format=torch.channels_last
    )
    for tag, net in models.items():
        output = net(x)[0][0, :, :H] * 255
        yield tag, output.clamp(0, 255)


def summarize(rows, keys):
    import statistics

    summary = []
    for values in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        rs = [r for r in rows if tuple(r[k] for k in keys) == values]
        group = dict(zip(keys, values))
        group["count"] = len(rs)
        for col in rs[0]:
            if col in keys or col in ("view", "first"):
                continue
            data = [r[col] for r in rs if r[col] is not None]
            group[col] = statistics.mean(data) if data else None
        summary.append(group)
    return summary


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(exist_ok=True, parents=True)
    check_train()
    nets, hashes = load_models()
    assert all(hashes[k]["step"] == 3000 for k in "ABCD")
    nets["Sharp"] = load_model("Sharp")
    hashes["Sharp"] = {"sha256": sha(ROOT / "experiments/v262_lijing/Sharp/best.pt")}
    (OUT / "weights.json").write_text(json.dumps(hashes, indent=2))
    rows, regions = [], []
    last = None
    for group, key, path, j, gt, mask in windows():
        if last != path:
            last = path
            a = np.memmap(path, mode="r", dtype=np.uint8).reshape(-1, H, W // 2, 4)
            ref = dark_ref(a, group if group in ("extreme", "mid") else "paired")
            rh = hp(ref)
            # Quiet half of the frame locations by dark reference local high-frequency power.
            power = F.avg_pool2d(rh[None, None].square(), 11, 1, 5)[0, 0]
            quiet = power <= torch.quantile(power, 0.5)
            quiet[:16] = quiet[-16:] = False
            quiet[:, :16] = quiet[:, -16:] = False
            if gt is not None:
                gh = hp(lum(gt))
            previous = {}
        batch = torch.from_numpy(a[j : j + 5].copy()).cuda()
        dst = OUT / group / key
        save = group != "train" and (
            (group == "paired" and key in (OFFICE, FLOOR, OTHER)) or j == 0
        )
        if save and gt is not None:
            write(dst / "gt.png", gt)
        for tag, p in predict(batch, nets):
            y = lum(p)
            v = hp(y)
            assert torch.isfinite(p).all()
            rec = dict(
                group=group,
                view=key,
                first=j,
                model=tag,
                y=float(y.mean()),
                dark_corr=float(corr(v[16:-16, 16:-16], rh[16:-16, 16:-16])),
                quiet_hp=float(v[quiet].std()),
                chroma=float((p - y).abs().mean()),
                change=None,
                lit_corr=None,
                lit_psnr=None,
                window=None,
                floor=None,
            )
            if gt is not None:
                rec["lit_corr"] = float(corr(v[mask], gh[mask]))
                rec["lit_psnr"] = float(
                    -10 * torch.log10(((p - gt) / 255)[:, mask].square().mean())
                )
                for roi, (x1, y1, x2, y2) in ROIS.get(key, {}).items():
                    sl = np.s_[y1:y2, x1:x2]
                    q, target = v[sl], gh[sl]
                    regions.append(
                        dict(
                            roi=roi,
                            model=tag,
                            lit_corr=float(corr(q, target)),
                            aligned_contrast=float(
                                (q * (target - target.mean())).mean()
                                / target.var(unbiased=False)
                            ),
                            dark_corr=float(corr(q, rh[sl])),
                            hp_std=float(q.std()),
                        )
                    )
            else:
                if key == "video0" and group == "extreme":
                    rec["window"] = float(y[381:607, 603:1033].mean())
                    rec["floor"] = float(y[720:922, 738:1200].mean())
                if tag in previous:
                    rec["change"] = float((y - previous[tag])[quiet].abs().mean())
                previous[tag] = y
            if save:
                write(dst / (tag + ".png"), p)
            rows.append(rec)
        if len(rows) % 64 == 0:
            print(len(rows) // 8, group, key, flush=True)
    assert len(rows) == 92 * 8 and len(regions) == 40
    write_csv(OUT / "metrics.csv", rows)
    write_csv(OUT / "regions.csv", regions)
    write_csv(OUT / "summary.csv", summarize(rows, ("group", "model")))
    # Verify agreement with the independent baseline run (same cameras and windows).
    for group in ("paired", "mid", "extreme"):
        prev = (
            ROOT
            / "video_outputs/single_mirror_test/transfer_20261219"
            / group
            / "metrics.csv"
        )
        with prev.open() as f:
            ref = {
                (r["view"], int(r["first"])): float(r["texture"])
                for r in csv.DictReader(f)
                if r["method"] == "D"
            }
        delta = max(
            abs(r["dark_corr"] - ref[(r["view"], r["first"])])
            for r in rows
            if r["group"] == group and r["model"] == "baseline"
        )
        print(group, "baseline max difference", delta, flush=True)
        assert delta < 1e-4
    print("Complete", len(rows), len(regions), flush=True)


if __name__ == "__main__":
    run()
