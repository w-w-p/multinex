"""Train the Lijing variant of V26.2 D with fresh weights on registered 540p PNGs."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import cv2
import torch
import torch.nn.functional as F
import train_pairs as data
from lab_model import Lab

ROOT = data.ROOT
NAME = "v262d_scratch_20261221"
EXP = ROOT / "experiments" / NAME
OUT = ROOT / "video_outputs" / NAME


def splits():
    train = sorted(p.stem for p in (data.DATA / "train/gt").glob("*.png"))
    val = sorted(p.stem for p in (data.DATA / "val/gt").glob("*.png"))
    s = dict(
        train=[k for k in train if not k.startswith("pos08_")],
        dev=[k for k in train if k.startswith("pos08_")],
        compare=val,
    )
    assert list(map(len, s.values())) == [32, 4, 12]
    assert not any(k.startswith("pos09_") for k in train + val)
    assert len({k.rsplit("_v", 1)[0] for k in train + val}) == 12
    return s


def calibrate(bank):
    # Estimate non-trainable camera constants using only this run's training PNGs.
    lows, errors = [], []
    for row, gains in zip(bank.images, bank.gains):
        frames = (
            row[:, :, :24].reshape(540, 960, 8, 3).permute(2, 3, 0, 1).float() / 255.0
        )
        rgb = frames * gains[:, :, None, None]
        low = rgb[:, :, ::6, ::6].transpose(0, 1).reshape(3, -1)
        lows.append(torch.quantile(low, 0.01, dim=1))
        residual = torch.stack(
            [
                (frames[i + 4] - frames[i : i + 5].mean(0))
                * gains[i + 4, :, None, None]
                for i in range(4)
            ]
        )
        diff = F.avg_pool2d(residual, 7, 1, 3, count_include_pad=False).abs().mean(1)
        errors.append(torch.quantile(diff.flatten(), 0.995))
    return dict(
        tail=torch.quantile(torch.stack(lows), 0.5, dim=0).tolist(),
        tolerance=float(torch.quantile(torch.stack(errors), 0.9)),
    )


def digest(net):
    h = hashlib.sha256()
    for k, v in net.named_parameters():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def coverage(bank, keys):
    return dict(
        frame_counts=dict(zip(keys, bank.count.tolist())),
        combination_counts=bank.combinations.tolist(),
    )


def train(kind, steps):
    start = time.monotonic()
    cv2.setNumThreads(1)
    torch.manual_seed(data.SEED)
    dst = EXP / kind
    dst.mkdir(parents=True, exist_ok=False)
    s = splits()
    bank = data.Crops(s["train"])
    cal = calibrate(bank)
    assert 0 < cal["tolerance"] < 0.1
    net = Lab(cal, compact=True)
    initial = digest(net)
    original = {k: v.detach().clone() for k, v in net.named_parameters()}
    net = net.cuda().to(memory_format=torch.channels_last).train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    params = list(net.parameters())
    shadows = list(ema.parameters())
    assert sum(p.numel() for p in params) == 3250396 and all(
        p.requires_grad for p in params
    )
    peak = 2e-4
    opt = torch.optim.AdamW(
        params, lr=peak, betas=(0.9, 0.99), weight_decay=0.001, fused=True
    )
    cfg = dict(
        model="V26.2 D Lijing",
        seed=data.SEED,
        initial_parameters_sha256=initial,
        init="fresh",
        pretrained=None,
        teacher=None,
        frozen=[],
        dataset=str(data.DATA.relative_to(ROOT)),
        split=s,
        kind=kind,
        steps=steps,
        peak_lr=peak,
        calibration=cal,
        device=torch.cuda.get_device_name(),
        params=sum(p.numel() for p in params),
        batch=8,
        patch=224,
        script_sha=data.sha(Path(__file__)),
        data_sha=data.sha(Path(data.__file__)),
    )
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    print(kind, initial, cal, cfg["device"], flush=True)
    dev = [data.pack(data.sample(k, "train")) for k in s["dev"]]
    best = -math.inf
    losses = []

    def changes():
        return {
            group: float(
                sum(
                    (p.detach().cpu() - original[k]).double().square().sum().item()
                    for k, p in ema.named_parameters()
                    if k.split(".")[0] == group
                )
                ** 0.5
            )
            for group in ["align", "core", "detail"]
        }

    with (dst / "log.jsonl").open("w") as log:
        for i in range(steps + 1):
            if i % 200 == 0 or i == steps:
                rec = data.validate(ema, dev)
                assert all(math.isfinite(v) for v in rec.values())
                rec.update(
                    step=i,
                    seconds=round(time.monotonic() - start, 2),
                    loss=torch.stack(losses).mean().item() if losses else None,
                )
                losses.clear()
                if i > 0:
                    assert math.isfinite(rec["loss"])
                ck = dict(
                    state=ema.state_dict(),
                    calibration=cal,
                    compact=True,
                    step=i,
                    dev=rec["score"],
                    init="fresh",
                    kind=kind,
                )
                if i and rec["score"] > best:
                    best = rec["score"]
                    best_step = i
                    delta = changes()
                    assert all(v > 0 for v in delta.values())
                    torch.save(ck, dst / "best.pt")
                    (dst / "best_coverage.json").write_text(
                        json.dumps(coverage(bank, s["train"]))
                    )
                    rec["selected"] = True
                if i == steps:
                    torch.save(ck, dst / "last.pt")
                print(json.dumps(rec), file=log, flush=True)
                print(
                    kind,
                    i,
                    *[
                        round(rec[k], 4)
                        for k in (
                            "seconds",
                            "psnr",
                            "lit_corr",
                            "night_corr",
                            "flat",
                            "score",
                        )
                    ],
                    flush=True,
                )
            if i == steps:
                break
            opt.param_groups[0]["lr"] = (
                peak
                * min(1.0, (i + 1) / 150)
                * (0.10 + 0.90 * (1 + math.cos(math.pi * i / steps)) / 2)
            )
            x, g, m, d = bank.batch()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(x)[0]
            loss = data.objective(pred.float(), g, m, d, kind)
            losses.append(loss.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(shadows, params, max(0.03, 2 / (i + 2)))
    report = coverage(bank, s["train"])
    report.update(
        best_step=best_step,
        best_delta_norm=delta,
        total_seconds=time.monotonic() - start,
    )
    (dst / "coverage.json").write_text(json.dumps(report, indent=2))
    print("done", kind, best_step, delta, report["total_seconds"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["lit", "matched"])
    ap.add_argument("--steps", type=int, default=4800)
    args = ap.parse_args()
    # A training process must never restore tensors from a checkpoint.
    with (
        patch.object(
            torch, "load", side_effect=RuntimeError("checkpoint load forbidden")
        ),
        patch.object(
            torch.nn.Module,
            "load_state_dict",
            side_effect=RuntimeError("state restore forbidden"),
        ),
    ):
        train(args.kind, args.steps)
