"""Train independently from random initialization, SID Sony, no distillation."""

import copy
import argparse
import time
from pathlib import Path
import json
import csv
import math
import numpy as np
import torch
from torch.nn import functional as F
from fit262 import sid, TRAIN, EXTRA, meta
from net import FiveFrame
from inputs import sid_input

ROOT = Path("experiments/v263")
SEED = 26317


def build(small=False):
    calib = json.loads((ROOT / "noise.json").read_text())
    return (
        FiveFrame(calib["a"], calib["b"], small)
        .cuda()
        .to(memory_format=torch.channels_last)
    )


def batch(tile, wb, ratio):
    raw, gt = sid.unpack(tile)
    ref = tile[:, :, :, 15:].permute(0, 3, 1, 2)
    valid = ((ref / wb).amax(1, keepdim=True) < 0.96).float()
    return sid_input(raw, wb, ratio, sid.MAT), gt, valid


def devset():
    for p in sid.selected("val"):
        a = sid.load(p)
        t = torch.stack(
            [
                a[r : r + 384, c : c + 384]
                for r, c in [(240, 272), (520, 872), (800, 1472)]
            ]
        )
        yield batch(t, *meta([p] * 3))


def avg(x, mask):
    return (x * mask).mean() / mask.mean().clamp_min(0.01)


def objective(p, g, m):
    err = p - g
    loss = avg(err.abs() + 0.10 * err.square(), m)
    # Low-frequency chromatic direction. Ignore near-black vectors and clipped regions.
    a, b = F.avg_pool2d(p, 8), F.avg_pool2d(g, 8)
    mask = (F.avg_pool2d(m, 8) > 0.99) * (b.amax(1, keepdim=True) > 0.04)
    angular = 1 - F.cosine_similarity(a, b, dim=1, eps=1.0e-4).unsqueeze(1)
    color = avg(angular, mask.float())
    loss = loss + 0.120 * color + 0.23 * avg((a - b).abs(), mask.float())
    for k, coef in [(5, 1.0), (11, 0.45)]:
        v = 1 - F.max_pool2d(1 - m, k, 1)
        u, w = sid.hp(sid.Y(p), k) * v, sid.hp(sid.Y(g), k) * v

        def var(z):
            return z.square().mean((2, 3))

        cross = (u * w).mean((2, 3))
        ratio = (cross + 8.0e-6) / ((var(u) + 8.0e-6) * (var(w) + 8.0e-6)).sqrt()
        loss = loss + coef * (1.25 * (u - w).abs().mean() + 0.055 * (1 - ratio.mean()))
    return loss


def augment(x, g, i, rng):
    n, _, h, w = x.shape
    mask = x.new_zeros(n, 1, h, w)
    flow = x.new_zeros(n, 2, 1, 1)
    if i % 5 in (1, 2):
        # No wraparound. A subset of samples has a global displacement.
        dist = int(rng.integers(4, 32)) * (-1 if i % 2 else 1)
        axis = int(rng.integers(2)) + 2
        moved = x[:, :12].roll(dist, axis)
        start = abs(dist)
        if i % 10 == 1:
            mask[:, :, start:-start, start:-start] = 1
        else:
            r, c = rng.integers(start, 78, 2)
            hh, ww = rng.integers(42, 100, 2)
            mask[:, :, r : min(h - start, r + hh), c : min(w - start, c + ww)] = 1
        x = torch.cat([torch.where(mask > 0, moved, x[:, :12]), x[:, 12:]], 1)
    elif i % 9 == 0:
        # One-pixel synthetic registration target; boundary excluded in flow loss.
        axis = int(rng.integers(2)) + 2
        sign = 1 if rng.integers(2) else -1
        x = torch.cat([x[:, :12].roll(sign, axis), x[:, 12:]], 1)
        flow[:, 3 - axis] = sign
    return x, mask, flow


@torch.no_grad()
def validate(net, dev):
    stats = []
    for x, g, v in dev:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(x).float()
        ps = (
            -10
            * ((p - g).square() * v)
            .mean((1, 2, 3))
            .div(v.mean((1, 2, 3)).clamp_min(0.001))
            .clamp_min(1e-9)
            .log10()
        )
        stats.append(torch.cat((sid.metrics(p, g), ps[:, None]), dim=1))
    return dict(zip(sid.KEYS + ["valid_psnr"], torch.cat(stats).mean(0).tolist()))


def train(tag, steps, small):
    dst = ROOT / tag
    dst.mkdir(exist_ok=False)
    sid.initialize()
    torch.manual_seed(SEED)
    t0 = time.perf_counter()
    net = build(small)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    rng = np.random.default_rng(SEED)
    B, P = 8, 192
    conf = dict(
        tag=tag,
        small=small,
        params=sum(p.numel() for p in net.parameters()),
        steps=steps,
        seed=SEED,
        batch=B,
        patch=P,
        train=[p["scene"] for p in TRAIN],
        val=[p["scene"] for p in sid.selected("val")],
        device=torch.cuda.get_device_name(),
        init="random",
    )
    (dst / "config.json").write_text(json.dumps(conf, indent=2))
    print(tag, conf["params"], flush=True)
    bank = torch.empty(
        (len(TRAIN), sid.H, sid.W, 18), device="cuda", dtype=torch.float16
    )
    for j, p in enumerate(TRAIN):
        bank[j].copy_(sid.load(p))
    wb, ratio = meta(TRAIN)
    dev = list(devset())
    ids = np.concatenate(
        [rng.permutation(len(TRAIN)) for j in range(math.ceil(steps * B / len(TRAIN)))]
    )[: steps * B].reshape(steps, B)
    ii = torch.tensor(ids, device="cuda")
    pos = torch.arange(P, device="cuda")
    rr = (
        torch.tensor(rng.integers(0, sid.H - P + 1, (steps, B, 1, 1)), device="cuda")
        + pos[None, :, None]
    )
    cc = (
        torch.tensor(rng.integers(0, sid.W - P + 1, (steps, B, 1, 1)), device="cuda")
        + pos[None, None, :]
    )
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0012, fused=True, weight_decay=1e-4, betas=(0.9, 0.99)
    )
    values = []
    best = -np.inf
    with (dst / "metrics.csv").open("w") as f:
        for i in range(steps + 1):
            if i in (0, 50, 100, steps) or i % 250 == 0:
                m = validate(ema, dev)
                score = m["valid_psnr"] + 9 * m["ssim"] + 16 * m["hp_corr"]
                loss = torch.stack(values).mean().item() if values else 0.0
                values.clear()
                assert np.isfinite([loss, score]).all()
                row = dict(
                    step=i,
                    seconds=round(time.perf_counter() - t0, 2),
                    loss=loss,
                    score=score,
                    best=score > best,
                    **m,
                )
                if i == 0:
                    log = csv.DictWriter(f, list(row))
                    log.writeheader()
                log.writerow(row)
                f.flush()
                print(
                    tag,
                    i,
                    *(
                        round(row[k], 4)
                        for k in [
                            "seconds",
                            "loss",
                            "psnr",
                            "ssim",
                            "hp_corr",
                            "valid_psnr",
                            "score",
                        ]
                    ),
                    row["best"],
                    flush=True,
                )
                if score > best:
                    best = score
                    torch.save(
                        dict(state=ema.state_dict(), step=i, metrics=m, small=small),
                        dst / "pending.pt",
                    )
                    (dst / "pending.pt").replace(dst / "best.pt")
                if i == steps:
                    break
            lr = (
                0.00115
                * min(1.0, (i + 20) / 200)
                * (0.05 + 0.475 * (1 + math.cos(math.pi * i / steps)))
            )
            opt.param_groups[0]["lr"] = lr
            k = ii[i]
            t = bank[k[:, None, None], rr[i], cc[i]]
            code = int(rng.integers(8))
            if code & 1:
                t = t.flip(1)
            if code & 2:
                t = t.flip(2)
            if code & 4:
                t = t.transpose(1, 2)
            x, g, m = batch(t, wb[k], ratio[k])
            x, move, target = augment(x, g, i, rng)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, confid, flow, support = net(x)
            loss = objective(pred.float(), g, m)
            mm = F.avg_pool2d(move, 4)
            static = 1.0 - mm
            # Supervise the gate on both displaced and stationary regions, and the actual support.
            loss = (
                loss
                + 0.018 * avg((1 - confid.float()), static)
                + 0.020 * avg(confid.float(), mm)
                + 0.010 * avg(support.float(), move)
            )
            loss = loss + 0.003 * avg(
                (flow.float() - target).abs()[:, :, 2:-2, 2:-2],
                static[:, :, 2:-2, 2:-2],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            values.append(loss.detach())
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()),
                    list(net.parameters()),
                    max(0.025, 2 / (i + 2)),
                )
    (dst / "done.json").write_text(
        json.dumps(
            dict(
                steps=steps,
                seconds=time.perf_counter() - t0,
                seen=len(set(ids.flatten().tolist())),
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--small", action="store_true")
    args = p.parse_args()
    train(args.tag, args.steps, args.small)
