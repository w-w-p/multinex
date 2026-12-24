"""Fine-tune the reconstruction parameters of V26.1 without changing its graph."""

import argparse
import copy
import json
import math
import time
from pathlib import Path
import torch
from burst_net import BurstNet
from data import Bank
from prepare_full import SOURCE, ROOT
from texture_loss import texture_terms, cost, luma, box, down, teacher, weighted, robust


def corr(a, b, m):
    def center(x):
        return x - (x * m).sum((-1, -2), keepdim=True) / m.sum(
            (-1, -2), keepdim=True
        ).clamp_min(1)

    x, y = center(a), center(b)

    def avg(z):
        return (z * m).sum((-1, -2))

    return (avg(x * y) / (avg(x * x) * avg(y * y)).clamp_min(1e-14).sqrt()).mean()


@torch.no_grad()
def validate(net, dev):
    rows = []
    for x, g, m, d, _, _ in dev:
        with torch.autocast("cuda", dtype=torch.float16):
            p = net(x)[0].float().clamp(0, 1)
        loss = texture_terms(p, g, m, d)
        y = luma(p)
        fine, med, large, _ = teacher(d)
        fine_y = y - box(y, 5)
        med_y = down(y, 2) - box(down(y, 2), 7)
        large_y = down(y, 8) - box(down(y, 8), 7)
        flat = m * (fine[1] < 0.18) * (box(m, 7) > 0.99)
        n = weighted(fine_y.square(), flat).sqrt() * 255
        yhp = y - box(y, 9)
        t = luma(g)
        rows.append(
            torch.stack(
                (
                    cost(loss),
                    -10 * weighted((p - g).square(), m).log10(),
                    corr(yhp, t - box(t, 9), m),
                    corr(fine_y, fine[0], m),
                    corr(med_y, med[0], down(m, 2)),
                    corr(large_y, large[0], down(m, 8)),
                    n,
                    weighted((y - t).abs(), m) * 255,
                    *list(loss),
                )
            )
        )
    return dict(
        zip(
            [
                "loss",
                "psnr",
                "lit_corr",
                "fine_corr",
                "medium_corr",
                "broad_corr",
                "flat",
                "mae_y",
                "anchor",
                "tone",
                "color",
                "color_hf",
                "synthetic",
                "fine",
                "medium",
                "broad",
            ],
            torch.stack(rows).mean(0).cpu().tolist(),
        )
    )


def select(v):
    return (
        v["loss"]
        + 0.015 * v["flat"]
        - 0.095 * v["fine_corr"]
        - 0.055 * v["medium_corr"]
        - 0.048 * v["broad_corr"]
        - 0.13 * v["lit_corr"]
        + 0.0015 * v["mae_y"]
    )


def run(a):
    torch.manual_seed(a.seed)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    split = json.loads((a.cache / "manifest.json").read_text())["split"]
    groups = [
        set(split[k]) for k in ("train", "unpaired", "bright_only", "dev", "compare")
    ]
    assert sum(map(len, groups)) == len(set.union(*groups))
    assert len(split["train"]) == 32 and len(split["dev"]) == 4
    dst = a.out
    dst.mkdir(exist_ok=True, parents=True)
    if (dst / "metrics.jsonl").exists() or (dst / "best.pt").exists():
        raise FileExistsError(dst)
    net = BurstNet()
    start = torch.load(a.init, weights_only=True, map_location="cpu")
    net.load_state_dict(start["state"])
    net.align.requires_grad_(False)
    net = net.cuda().to(memory_format=torch.channels_last).eval()
    ema = copy.deepcopy(net).requires_grad_(False)
    frozen = copy.deepcopy(ema) if a.preserve else None
    params = list(net.core.parameters())
    avg = list(ema.core.parameters())
    opt = torch.optim.AdamW(
        params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.001, fused=True
    )
    config = dict(
        args=vars(a),
        split=split,
        base_step=start["step"],
        device=torch.cuda.get_device_name(),
        trainable=sum(v.numel() for v in params),
        frozen=sum(v.numel() for v in net.align.parameters()),
    )
    (dst / "config.json").write_text(json.dumps(config, default=str, indent=2))
    val = Bank(a.cache, a.source, split, dev=True, texture=True)
    dev = [val.batch(384, 4, dev=True, dev_start=j) for j in (0, 12, 24, 36, 48, 59)]
    del val
    bank = Bank(a.cache, a.source, split, texture=True, seed=a.seed)
    print("ready", config["device"], config["trainable"], flush=True)
    best = math.inf
    t0 = time.monotonic()
    acc = torch.zeros((), device="cuda")
    for i in range(a.steps + 1):
        if i:
            x, g, m, d, _, _ = bank.batch(a.patch, 8, 2)
            lr = (
                a.lr
                * min(i / 60, 1)
                * (0.18 + 0.41 * (1 + math.cos(i * math.pi / a.steps)))
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(x)[0]
                if frozen is not None:
                    previous = frozen(x)[0].float()
            terms = texture_terms(pred.float(), g, m, d, a.strength, a.matched)
            loss = cost(terms, a.weight)
            if frozen is not None:
                # Retain broad exposure and original color while leaving detail free.
                delta = pred.float() - previous
                low = box(down(delta, 8), 5)
                stable = robust(low, 0.0, down(m, 8))
                chroma = robust(down(delta - luma(delta), 4), 0.0, down(m, 4))
                loss = (
                    loss
                    + a.preserve * (stable + 0.28 * chroma)
                    + 0.36 * terms[0]
                    - 0.42 * terms[1]
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(avg, params, max(0.03, 2.0 / (i + 1)))
                acc += loss.detach()
        if i % 50 == 0 or i == a.steps:
            r = dict(
                step=i,
                seconds=round(time.monotonic() - t0, 2),
                train50=round(acc.item() / 50, 6),
            )
            acc.zero_()
            if i % a.period == 0 or i == a.steps:
                v = validate(ema, dev)
                score = select(v)
                if not math.isfinite(score):
                    raise ArithmeticError(v)
                r.update({k: round(f, 6) for k, f in v.items()})
                r["score"] = round(score, 7)
                report = bank.report()
                if i == 0:
                    best = score
                elif (
                    score < best
                    and min(min(z["per_start"]) for z in report["coverage"].values())
                    > 0
                ):
                    best = score
                    torch.save(
                        dict(
                            step=i, state=ema.state_dict(), dev=score, coverage=report
                        ),
                        dst / "tmp.pt",
                    )
                    (dst / "tmp.pt").replace(dst / "best.pt")
                    (dst / "best_coverage.json").write_text(
                        json.dumps(report, indent=1)
                    )
                    r["best"] = True
                (dst / "coverage.json").write_text(json.dumps(report, indent=1))
            print(json.dumps(r), flush=True)
            with (dst / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(r) + "\n")
    if not (dst / "best.pt").is_file():
        print("No improvement over frozen baseline on development views.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--init", type=Path, default=ROOT / "experiments/v261/wide/best.pt")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--preserve", type=float, default=0.0)
    p.add_argument("--matched", action="store_true")
    p.add_argument("--weight", type=float, default=1.0)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--period", type=int, default=300)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--lr", type=float, default=0.000055)
    p.add_argument("--seed", type=int, default=2611)
    run(p.parse_args())
