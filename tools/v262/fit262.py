"""Train stages A-D from the SID V26.1 checkpoint. Never read test pixels for model selection."""

import argparse
import copy
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import study as sid
import torch
from model262 import V262, box, encode, sensor_safe, y
from paths262 import ROOT
from torch.nn import functional as F

SEED = 26217
ORIG = sid.OUT / "v5_40/best.pt"
EXTRA = json.loads((sid.ROOT / "pairs_v262.json").read_text())
ALL = sid.PAIRS + EXTRA
assert len({p["scene"] for p in ALL}) == len(ALL) == 96
assert all(p["scene"][0] == dict(train="0", val="2", test="1")[p["split"]] for p in ALL)
TRAIN = [p for p in ALL if p["split"] == "train"]
assert len(TRAIN) == 72 and TRAIN[:40] == sid.selected("train")


def meta(rows):
    wb = [
        json.loads((sid.CACHE / (p["scene"] + ".json")).read_text())["wb"] for p in rows
    ]
    ratios = [p["ratio"] for p in rows]
    return torch.tensor(wb, device="cuda").reshape(-1, 3, 1, 1), torch.tensor(
        ratios, device="cuda"
    ).reshape(-1, 1, 1, 1)


def batch(t, wb, ratio, protect):
    x, gt = sid.unpack(t)
    ref = t[:, :, :, 15:].permute(0, 3, 1, 2).float()
    valid = ((ref / wb).amax(1, keepdim=True) < 0.96).float()
    if protect:
        x = sensor_safe(x, wb, ratio)
    return encode(x, protect), gt, valid


def avg(v, m):
    return (v * m).mean() / m.mean().clamp_min(0.01)


def objective(p, g, valid):
    # Supervise only authentic detail. Avoid distilling the previous model's texture.
    residual = p - g
    lum = y(p)
    truth = y(g)
    fit = avg(residual.abs() + 0.6 * residual.square(), valid)
    score = 0
    for k, coef in ((5, 1.0), (13, 0.5)):
        m = 1 - F.max_pool2d(1 - valid, k, 1, k // 2)
        u = (lum - box(lum, k)) * m
        v = (truth - box(truth, k)) * m

        def power(z):
            return z.square().mean((2, 3))

        co = (u * v).mean((2, 3))
        corr = 1 - (co + 2e-5) / ((power(u) + 2e-5) * (power(v) + 2e-5)).sqrt()
        score = score + coef * ((u - v).abs().mean() + 0.038 * corr.mean())
    return fit + 1.25 * score + 0.16 * avg((box(p, 9) - box(g, 9)).abs(), valid)


def build(stage, path=None):
    net = V262(stage)
    if path is not None:
        state = torch.load(path, map_location="cpu", weights_only=True)["state"]
        net.load_state_dict(state, strict=True)
    return net.cuda().to(memory_format=torch.channels_last)


def start(stage, folder):
    prev = {"A": None, "B": "A", "C": "B", "D": "C"}[stage]
    path = folder / prev / "best.pt" if prev else ORIG
    net = build(stage)
    state = torch.load(path, map_location="cpu", weights_only=True)["state"]
    if stage == "A":
        missing, extra = net.load_state_dict(state, strict=False)
        assert not extra and all(k.startswith("detail.") for k in missing)
    elif stage == "D":
        missing, extra = net.load_state_dict(state, strict=False)
        assert all(k.startswith("core.center.") for k in missing + extra)
    else:
        net.load_state_dict(state, strict=True)
    net.requires_grad_(False)
    net.detail.requires_grad_(True)
    if stage in "CD":
        net.core.requires_grad_(True)
    if stage == "C":
        net.align.requires_grad_(True)
    return net, path


def devset(protect):
    out = []
    for p in sid.selected("val"):
        a = sid.load(p)
        t = torch.stack(
            [
                a[r : r + 384, c : c + 384]
                for r, c in [(240, 272), (520, 872), (800, 1472)]
            ]
        )
        out.append(batch(t, *meta([p] * 3), protect))
    return out


@torch.no_grad()
def valid(net, dev):
    rows = []
    net.eval()
    for x, g, m in dev:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(x)[0]
        rows.append(
            torch.cat(
                [
                    sid.metrics(p, g),
                    (
                        -10
                        * ((p - g).square() * m)
                        .mean((1, 2, 3))
                        .div(m.mean((1, 2, 3)).clamp_min(0.001))
                        .clamp_min(1e-9)
                        .log10()
                    )[:, None],
                ],
                1,
            )
        )
    return dict(zip([*sid.KEYS, "valid_psnr"], torch.cat(rows).mean(0).tolist()))


def run(stage, steps, root, bank):
    anchored = stage == "C2"
    tag = stage
    if anchored:
        stage = "C"
    torch.manual_seed(SEED)
    dst = root / tag
    dst.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    net, path = start(stage, root)
    teacher = (
        build("C", path).requires_grad_(False).eval()
        if stage == "D" or anchored
        else None
    )
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    n = 40 if stage in "AB" else 72
    idx0 = 0 if bank is None else bank.size(0)
    if 0 < idx0 < n:
        bank = None
        idx0 = 0
    if idx0 < n:
        if bank is None:
            bank = torch.empty(
                (72, sid.H, sid.W, 18), device="cuda", dtype=torch.float16
            )
        for i in range(idx0, n):
            bank[i].copy_(sid.load(TRAIN[i]))
        bank = bank[:n]
    wb, ratio = meta(TRAIN[:n])
    dev = devset(net.protect)
    rates = {
        "A": (0.0012, 0, 0),
        "B": (0.00055, 0, 0),
        "C": (0.00028, 2.5e-5, 1.2e-5),
        "D": (0.00014, 3e-5, 0),
    }[stage]
    if anchored:
        rates = (0.00034, 8e-6, 4e-6)
    sets = []
    for module, lr in zip((net.detail, net.core, net.align), rates):
        if lr > 0:
            keep = [
                p
                for name, p in module.named_parameters()
                if not (stage == "D" and name.startswith("center."))
            ]
            sets.append(dict(params=keep, lr=lr, peak=lr))
    if stage == "D":
        sets.append(
            dict(params=list(net.core.center.parameters()), lr=0.00045, peak=0.00045)
        )
    opt = torch.optim.AdamW(sets, betas=(0.9, 0.99), weight_decay=1e-4, fused=True)
    params = [p for p in net.parameters() if p.requires_grad]
    B, P = 8, 192
    conf = dict(
        stage=tag,
        src=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        seed=SEED,
        train=[p["scene"] for p in TRAIN[:n]],
        dev=[p["scene"] for p in sid.selected("val")],
        steps=steps,
        device=torch.cuda.get_device_name(),
        batch=B,
        patch=P,
        params=sum(p.numel() for p in net.parameters()),
        updated=sum(p.numel() for p in params),
        rates=[group["peak"] for group in sets],
    )
    (dst / "config.json").write_text(json.dumps(conf, indent=2))
    print(stage, n, conf["params"], conf["updated"], conf["device"], flush=True)
    rng = np.random.default_rng(SEED + ord(stage))
    ids = np.concatenate([rng.permutation(n) for _ in range(math.ceil(steps * B / n))])[
        : steps * B
    ].reshape(steps, B)
    ii = torch.tensor(ids, device="cuda")
    positions = torch.arange(P, device="cuda")
    rr = (
        torch.tensor(rng.integers(0, sid.H - P + 1, (steps, B, 1, 1)), device="cuda")
        + positions[None, :, None]
    )
    cc = (
        torch.tensor(rng.integers(0, sid.W - P + 1, (steps, B, 1, 1)), device="cuda")
        + positions[None, None, :]
    )
    best = -1e6
    losses = []
    start_clock = time.perf_counter()
    with (dst / "metrics.csv").open("w") as file:
        for i in range(steps + 1):
            if i in (0, 50, 100, steps) or i % 250 == 0:
                values = valid(ema, dev)
                score = (
                    values["valid_psnr"] + 9 * values["ssim"] + 16 * values["hp_corr"]
                )
                mean_loss = torch.stack(losses).mean().item() if losses else 0.0
                assert np.isfinite([score, mean_loss, *values.values()]).all()
                losses.clear()
                rec = dict(
                    step=i,
                    seconds=round(time.perf_counter() - start_clock, 2),
                    loss=mean_loss,
                    best=score > best,
                    score=score,
                    **values,
                )
                if not i:
                    wr = csv.DictWriter(file, fieldnames=list(rec))
                    wr.writeheader()
                wr.writerow(rec)
                file.flush()
                if score > best:
                    best = score
                    tmp = dst / "pending.pt"
                    torch.save(
                        dict(
                            state=ema.state_dict(), stage=stage, step=i, metrics=values
                        ),
                        tmp,
                    )
                    tmp.replace(dst / "best.pt")
                print(
                    stage,
                    i,
                    rec["seconds"],
                    *[
                        round(rec[k], 4)
                        for k in [
                            "loss",
                            "psnr",
                            "ssim",
                            "hp_corr",
                            "valid_psnr",
                            "score",
                        ]
                    ],
                    rec["best"],
                    flush=True,
                )
                if i == steps:
                    break
            for group in opt.param_groups:
                group["lr"] = (
                    group["peak"]
                    * min(1.0, (i + 5) / 65)
                    * (0.1 + 0.45 * (1 + math.cos(math.pi * i / steps)))
                )
            k = ii[i]
            tiles = bank[k[:, None, None], rr[i], cc[i]]
            a = int(rng.integers(8))
            if a & 1:
                tiles = tiles.flip(1)
            if a & 2:
                tiles = tiles.flip(2)
            if a & 4:
                tiles = tiles.transpose(1, 2)
            x, g, m = batch(tiles, wb[k], ratio[k], net.protect)
            if net.protect and i % 4 == 1:
                # Current frame and GT stay fixed. Past frames contain a displaced foreground.
                h, w = rng.integers(48, 112, size=2)
                r, c = rng.integers(0, 80, size=2)
                shift = int(rng.integers(3, 27)) * (-1 if a & 1 else 1)
                old = x[:, :12, r : r + h, c : c + w]
                old.copy_(old.roll(shift, 3))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(x)[0]
                if teacher is not None:
                    target = teacher(x)[0]
            loss = objective(pred, g, m if net.protect else torch.ones_like(m))
            if anchored:
                loss = (
                    loss
                    + 1.15 * box(pred - target, 11).abs().mean()
                    + 0.28 * (pred - target).abs().mean()
                )
            elif teacher is not None:
                loss = (
                    0.5 * loss
                    + 0.75 * (pred - target).abs().mean()
                    + 0.3 * (box(pred - target, 9)).abs().mean()
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
            losses.append(loss.detach())
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()),
                    list(net.parameters()),
                    max(0.035, 2 / (i + 2)),
                )
    (dst / "done.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - t0,
                steps=steps,
                seen=len(set(ids.flatten().tolist())),
            )
        )
    )
    return bank


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    sid.initialize()
    bank = None
    for task in args.runs:
        stage, steps = task.split(",")
        bank = run(stage, int(steps), args.root, bank)
