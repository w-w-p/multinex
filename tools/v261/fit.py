"""Full-parameter V26.1 joint training. Only paired train data + unpaired auxiliary views."""

import argparse
import copy
import json
import math
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from burst_net import BurstNet
from train import luma, structure, objective, loss_terms
from data import Bank
from prepare_full import SOURCE, ROOT


def image_loss(pred, gt, m, teacher):
    base = objective(loss_terms(pred, gt, m)) + structure(pred, gt, m)

    def avg(v, k):
        return F.avg_pool2d(v, k, 1, k // 2, count_include_pad=False)

    # Penalize broad blotches with a coarse spatial band. Boost only GT edges
    # with same-sign local covariance in the full low-light recording.
    y, t, s = luma(pred), luma(gt), luma(teacher)
    hp_s = s - avg(s, 7)
    hp_t = t - avg(t, 7)
    reliable = avg(hp_s * hp_t, 7).clamp(0, 0.00015) / 0.00015
    edge = ((y - avg(y, 7) - hp_t).abs() * reliable * m).mean()
    delta = F.avg_pool2d(y - t, 8, 8)
    valid = F.avg_pool2d(m, 8, 8)
    band = ((avg(delta, 3) - avg(delta, 11)).abs() * valid).mean()
    return base + 1.05 * edge + 0.68 * band


def joint_loss(out, g, m, d, offsets, vis):
    p, merged, flow, conf = out
    align_err = (flow.reshape(*offsets.shape, -1) - offsets[:, :, :, None]).abs()
    align = (align_err * vis.flatten(3)).mean()
    gate = (conf.view_as(vis) - vis).abs().mean()
    noise = (torch.sqrt((merged - d).square() + 1e-6) * m).mean()
    return image_loss(p, g, m, d) + 0.026 * align + 0.035 * gate + 0.8 * noise


@torch.no_grad()
def validate(ema, dev):
    scores = []
    for x, g, m, d, _, _ in dev:
        y, merged, support = ema(x)
        mse = ((y.clamp(0, 1) - g).square() * m).mean() / m.mean()
        scores.append(
            torch.stack(
                (
                    image_loss(y, g, m, d),
                    -10 * torch.log10(mse),
                    (merged - d).abs().mean() * 255.0,
                    support.mean(),
                )
            )
        )
    return torch.stack(scores).mean(0).cpu().tolist()


def run(args):
    torch.manual_seed(261)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    manifest = json.loads((args.cache / "manifest.json").read_text())
    splits = manifest["split"]
    assert not set(splits["train"] + splits["unpaired"] + splits["bright_only"]) & set(
        splits["dev"] + splits["compare"]
    )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.jsonl").exists():
        raise ValueError("Choose an unused output directory")
    net = BurstNet()
    chk = torch.load(args.init, map_location="cpu", weights_only=True)
    if "core.stem.weight" in chk["state"]:
        net.load_state_dict(chk["state"])
    else:
        net.core.load_state_dict(chk["state"])
    net = net.cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    op = torch.optim.AdamW(
        [
            dict(params=net.core.parameters(), rate=args.lr),
            dict(params=net.align.parameters(), rate=0.00034),
        ],
        betas=(0.9, 0.99),
        weight_decay=0.001,
        fused=True,
    )
    config = dict(
        args=vars(args),
        split=splits,
        device=torch.cuda.get_device_name(),
        parameters=sum(p.numel() for p in net.parameters()),
    )
    (out / "config.json").write_text(json.dumps(config, default=str, indent=2))
    print(config["device"], config["parameters"], "parameters", flush=True)
    validation = Bank(args.cache, args.source, splits, dev=True)
    dev = [validation.batch(320, 4, dev=True) for _ in range(5)]
    del validation
    data = Bank(args.cache, args.source, splits)
    params = list(net.parameters())
    shadows = list(ema.parameters())
    best = math.inf
    start = time.monotonic()
    print("cache GB", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True)
    acc = torch.zeros((), device="cuda")
    for step in range(args.steps + 1):
        if step:
            x, g, m, d, shifts, visible = data.batch(args.patch, args.real, args.aux)
            factor = min(1.0, step / 100.0) * (
                0.12 + 0.44 * (1 + math.cos(step * math.pi / args.steps))
            )
            for group in op.param_groups:
                group["lr"] = group["rate"] * factor
            op.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(x.contiguous(memory_format=torch.channels_last))
            loss = joint_loss(pred, g, m, d, shifts, visible)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            op.step()
            with torch.no_grad():
                torch._foreach_lerp_(shadows, params, max(0.027, 2.0 / (step + 1)))
                acc += loss.detach()
        if step % 50 == 0 or step % args.period == 0 or step == args.steps:
            stats = dict(step=step, elapsed=round(time.monotonic() - start, 2))
            if step % 50 == 0:
                stats["train50"] = round(acc.item() / 50, 6)
                acc.zero_()
            if step % args.period == 0 or step == args.steps:
                val, psnr, err, sup = validate(ema, dev)
                stats.update(
                    dev=round(val, 6),
                    psnr=round(psnr, 4),
                    fused_mae=round(err, 4),
                    support=round(sup, 4),
                )
                if not math.isfinite(val):
                    raise ValueError(stats)
                coverage = data.report()
                (out / "coverage.json").write_text(json.dumps(coverage, indent=1))
                # Checkpoint selection starts only after complete temporal coverage.
                if val < best and all(
                    min(v["per_start"]) > 0 for v in coverage["coverage"].values()
                ):
                    best = val
                    stats["best"] = True
                    torch.save(
                        dict(
                            step=step,
                            state=ema.state_dict(),
                            dev=best,
                            coverage=coverage,
                        ),
                        out / "tmp.pt",
                    )
                    (out / "tmp.pt").replace(out / "best.pt")
                    (out / "best_coverage.json").write_text(
                        json.dumps(coverage, indent=1)
                    )
            print(json.dumps(stats), flush=True)
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(stats) + "\n")
    assert (out / "best.pt").is_file()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--init", type=Path, default=ROOT / "experiments/v26/lab3/best.pt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--real", type=int, default=8)
    p.add_argument("--aux", type=int, default=2)
    p.add_argument("--patch", type=int, default=224)
    p.add_argument("--steps", type=int, default=4800)
    p.add_argument("--period", type=int, default=1200)
    p.add_argument("--lr", type=float, default=0.000042)
    run(p.parse_args())
