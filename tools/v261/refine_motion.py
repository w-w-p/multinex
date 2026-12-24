"""Displacement supervision. Preserve the trained reconstruction trunk and validate on pos08."""

import argparse
import math
import copy
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from burst_net import BurstNet
from train import luma
from fit import validate
from prepare_full import ROOT, SOURCE
from data import Bank


@torch.no_grad()
def test(net, dev):
    static = validate(net, dev)
    errors = []
    estimated = []
    for i, (x, g, m, d, *_) in enumerate(dev):
        direction = 1 if i % 2 == 0 else -1
        axis = 3 if i % 4 < 2 else 2
        burst = x.clone()
        burst[:, :12] = x[:, :12].roll(direction, axis)
        fused, _, flow, _ = net.aggregate(burst)
        errors.append((fused - d).abs()[:, :, 8:-8, 8:-8].mean() * 255.0)
        estimated.append(direction * flow[:, 3 - axis, 8:-8, 8:-8].mean())
    return dict(
        static_loss=static[0],
        psnr=static[1],
        static_error=static[2],
        support=static[3],
        shifted_error=torch.stack(errors).mean().item(),
        signed_shift=torch.stack(estimated).mean().item(),
    )


def refine(args):
    torch.manual_seed(1261)
    cfg = json.loads((args.run / "config.json").read_text())
    splits = cfg["split"]
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    assert not (out / "metrics.jsonl").exists()
    cfg["refine"] = vars(args)
    (out / "config.json").write_text(json.dumps(cfg, default=str, indent=2))
    model = BurstNet()
    model.load_state_dict(
        torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)["state"]
    )
    model.core.requires_grad_(False)
    model = model.to("cuda", memory_format=torch.channels_last)
    shadow = copy.deepcopy(model).eval().requires_grad_(False)
    check = Bank(args.cache, args.source, splits, dev=True)
    dev = [check.batch(320, 4, dev=True) for _ in range(5)]
    del check
    data = Bank(args.cache, args.source, splits, seed=1261)
    params = list(model.align.parameters())
    other = list(shadow.align.parameters())
    optim = torch.optim.AdamW(params, lr=0.001, weight_decay=0.001, fused=True)
    for step in range(args.steps + 1):
        if step:
            x, gt, m, d, offsets, vis = data.batch(128, 12, 4, registration=True)
            optim.param_groups[0]["lr"] = 0.0009 * (
                0.11 + 0.445 * (1.0 + math.cos(math.pi * step / args.steps))
            )
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f, w, flow, conf = model.aggregate(x)
            y = luma(d)
            energy = F.avg_pool2d((y - F.avg_pool2d(y, 5, 1, 2)).abs(), 11, 1, 5)
            textured = (energy * 280.0).clamp(0.0, 2.0)[:, None]
            target = offsets[:, :, :, None, None]
            residual = flow.reshape(16, 4, 2, 128, 128) - target
            gate = (conf.reshape_as(vis) - vis).abs()
            flow_loss = (residual.square() * vis * (0.15 + textured)).mean()
            stable = (f - d).abs().mean()
            loss = flow_loss + 0.18 * gate.mean() + 3.5 * stable
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            with torch.no_grad():
                torch._foreach_lerp_(other, params, max(0.035, 2.0 / (step + 1)))
        if step % 320 == 0:
            v = test(shadow, dev)
            v["step"] = step
            # Prefer the lowest shifted error subject to fixed static quality guards.
            if step == 0:
                start = v
                best = v["shifted_error"]
            elif (
                v["static_loss"] <= start["static_loss"] * 1.015
                and v["static_error"] <= start["static_error"] * 1.03
                and v["shifted_error"] < best
                and v["signed_shift"] > start["signed_shift"]
            ):
                best = v["shifted_error"]
                v["best"] = True
                stats = data.report()
                assert all(min(r["per_start"]) for r in stats["coverage"].values())
                torch.save(
                    dict(
                        step=step, state=shadow.state_dict(), dev=best, coverage=stats
                    ),
                    out / "tmp.pt",
                )
                (out / "tmp.pt").replace(out / "best.pt")
                (out / "best_coverage.json").write_text(json.dumps(stats))
            (out / "coverage.json").write_text(json.dumps(data.report()))
            print(json.dumps(v), flush=True)
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(v) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=ROOT / "experiments/v261/wide")
    p.add_argument("--steps", type=int, default=3840)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, required=True)
    refine(p.parse_args())
