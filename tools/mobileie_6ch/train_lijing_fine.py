"""Constrain Lijing fine contrast without giving up the revised shadow tone."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

if __package__:
    from . import train_shadow as t
    from .train_detail import average, box, pool, y
else:
    import train_shadow as t
    from train_detail import average, box, pool, y


def objective(pred, prior, stable, pair, mask, mean):
    a, b, c = map(y, (pred, prior, stable))
    # Use the earlier model for fine structure and regular exposures. Keep the
    # new brightness and the contrast of persistent dim structures at larger scales.
    bright = ((mean * 255 - 16) / 6).clamp(0, 1)
    desired = c.lerp(b, 0.72 * bright)
    ref = pair.mean(1, keepdim=True)
    valid = mask * (ref < 0.31)
    color = (pred - a) - (stable - c)
    tone = pool(a - desired, 12).abs().mean() + color.abs().mean()
    p, q, r = (v - box(v) for v in (a, b, ref))
    # Preserve sign and limit noise. Directly penalize missing contrast at
    # reference-aligned edges, including tiles too small to affect global NCC.
    signal = pool(r.square(), 16)
    aligned = pool((1.065 * q - p) * r, 16) / (signal + 1e-7).sqrt()
    fine = average(aligned.relu(), pool(valid, 16) * (signal * 1.2e5).clamp(0, 1))
    fine = fine + average((p - q).abs(), valid)
    coarse = pool(a - desired, 2)
    prior_error = average((coarse - box(coarse)).abs(), pool(valid, 2))
    structure = t.repeat_loss(a, pair, valid)
    return (
        tone
        + 4.15 * fine
        + 1.2 * prior_error
        + (0.90 - 0.66 * bright.mean()) * structure
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=t.OUT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=61222)
    args = ap.parse_args()
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_device(device)
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    dst = args.out / "lijing"
    dst.mkdir(parents=True, exist_ok=False)
    src = args.out / "stability/lijing"
    checkpoint = src / "best_slim_101k.pth"
    history = json.loads((src / "train_summary.json").read_text())
    net, prior, stable = [t.MobileIE6ChSlim() for _ in range(3)]
    for model, path in [
        (net, checkpoint),
        (stable, checkpoint),
        (prior, t.PREVIOUS / "lijing/best_slim_101k.pth"),
    ]:
        model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)["params"]
        )
        model.to(device)
    for model in [stable, prior]:
        model.requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=2.2e-5, fused=gpu)
    train, dev = t.bursts("lijing")
    assert [r.name for r in train] == history["training"] and [
        r.name for r in dev
    ] == history["dev"]
    refs = t.load_references(train + dev, device)

    def item(row, n, lower):
        x, pair, mask, mean = t.lab_pair(
            t.get_batch(row, n, device), refs[row.name], rng, lower
        )
        return x, prior(x), stable(x), pair, mask, mean

    val = [item(row, 3, dark) for row in dev for dark in [True, False]]

    @torch.no_grad()
    def score():
        net.eval()
        return float(torch.stack([objective(net(x), *rest) for x, *rest in val]).mean())

    meta = dict(
        command=sys.argv,
        domain="lijing",
        config={**vars(args), "out": str(args.out)},
        torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name(device) if gpu else "cpu",
        initial_step=history["selected"]["step"],
        initial_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        training=history["training"],
        dev=history["dev"],
        trainable=sum(p.numel() for p in net.parameters()),
        baseline=score(),
        history=[],
    )
    print(json.dumps(meta), flush=True)
    start = time.monotonic()
    best = math.inf
    for step in range(1, args.steps + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        x, *rest = item(train[rng.integers(len(train))], rng.integers(8), step % 10 < 6)
        lr = (
            2.2e-5
            * min(1, step / 50)
            * (0.15 + 0.85 * math.cos(0.5 * math.pi * step / args.steps) ** 2)
        )
        opt.param_groups[0]["lr"] = lr
        loss = objective(net(x), *rest)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step % 200 and step != args.steps:
            continue
        record = dict(
            step=step,
            lr=lr,
            score=score(),
            train=float(loss.detach()),
            seconds=round(time.monotonic() - start, 2),
        )
        print(json.dumps(record, allow_nan=False), flush=True)
        meta["history"].append(record)
        state = dict(params=net.state_dict(), step=step, domain="lijing", dev=record)
        if record["score"] < best:
            best = record["score"]
            meta["selected"] = record
            t.save(dst / "best_slim_101k.pth", state)
        t.save(dst / "last.pth", {**state, "optimizer": opt.state_dict()})
    params = torch.load(
        dst / "best_slim_101k.pth", map_location="cpu", weights_only=True
    )["params"]
    meta["changed"] = sum(
        int((v != params[k]).sum()) for k, v in stable.cpu().state_dict().items()
    )
    assert best < meta["baseline"] and meta["changed"]
    tmp = dst / "progress.tmp"
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    tmp.replace(dst / "train_summary.json")
    print("FINISHED", "lijing", meta["selected"]["step"], meta["changed"])


if __name__ == "__main__":
    main()
