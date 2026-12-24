"""Fixed-budget 2x2 Lijing experiment: initialization x real texture supervision."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
# ruff: noqa: E402
sys.path[:0] = [
    str(ROOT / p)
    for p in (
        "tools/v262_lijing",
        "tools/v262",
        "tools/v261",
        "tools/v26",
        "orin_lijing_deploy",
        ".",
    )
]
from calibrate import splits, CACHE, SOURCE
from data import Bank, reference_blocks
from fit_texture import validate, select
from lab_model import Lab
from texture_loss import texture_terms, cost, luma, box, down, robust, reliability
from train_lab import bands_loss, read

NAME = "lijing_factorial_20261220"
EXP = ROOT / "experiments" / NAME
PRE = ROOT / "experiments/v262_lijing/D/best.pt"
SEED = 26220


def old_objective(p, g, m, d):
    t = texture_terms(p, g, m, d, 1.28, True)
    return cost(t, 1.6) + bands_loss(p, g, m, d) + 0.36 * t[0] - 0.42 * t[1]


def dark_objective(p, g, m, d):
    """Two independent dark references for real detail, low-frequency lamp guidance."""
    y = luma(p)
    t = luma(g)
    valid8 = down(m, 8)

    def coarse(z):
        return box(down(z * m, 8), 7) / box(valid8, 7).clamp_min(0.01)

    # Softly match overall exposure and colour. Do not move a reflection to a dark floor.
    low = coarse(y)
    on = coarse(t)
    dark = down(d[:8, :2].mean(1, keepdim=True), 8)
    scene = box(dark, 7)
    base = (scene * 1.14 / (scene + 0.14)).clamp(0, 1)
    loss = 0.37 * robust(low[:8], on[:8], valid8[:8]) + 0.70 * robust(
        low[:8], base, valid8[:8]
    )
    loss = loss + 0.34 * robust(low[8:], on[8:], valid8[8:])
    loss = (
        loss
        + 0.5 * robust(down(p - y, 4), down(g - t, 4), down(m, 4))
        + 0.26 * robust((p - y) - box(p - y, 5), 0.0, m)
    )
    loss = loss + 0.2 * robust(p[8:], g[8:], m[8:])
    # Stable weak lines should survive, even when the light-on picture lacks them.
    # Use local common power for confidence. Estimate gain only from dark luminance.
    for f, k, floor, weight, boost in [
        (1, 5, 0.34, 2.65, 1.45),
        (2, 7, 0.21, 1.95, 1.14),
        (8, 7, 0.12, 0.98, 0.9),
    ]:
        v = down(torch.cat([y, t, d[:, :2]], 1), f)
        pred, lit, a, b = (v - box(v, k)).chunk(4, 1)
        mask = down(m, f)
        a, b = a[:8], b[:8]
        r = reliability(a, b, floor, 7 if f == 1 else 5)
        local = box(down(d[:8, :2].mean(1, keepdim=True), f), 9)
        gain = (boost * 1.14 / (local + 0.14)).clamp(1, 12)
        goal = ((a + b) * 0.5 * gain * (0.22 + 0.78 * r)).clamp(-0.26, 0.26)
        w = mask[:8] * (0.28 + 1.72 * r)
        loss = loss + weight * (
            0.67 * robust(pred[:8], goal, w)
            + 0.33 * robust(pred[8:], lit[8:], mask[8:])
        )
        if f < 8:
            # Encourage orientation agreement in supported, non-flat regions.
            def angular(u, v, w):
                def energy(z):
                    return (z * w).mean((2, 3))

                reg = (0.65 / 255.0) ** 2
                return (
                    1
                    - (energy(u * v) + reg)
                    / ((energy(u.square()) + reg) * (energy(v.square()) + reg)).sqrt()
                ).mean()

            loss = loss + (0.036 if f == 1 else 0.021) * angular(
                pred[:8], goal, mask[:8] * r
            )
            loss = loss + (0.027 if f == 1 else 0.01755) * angular(
                pred[8:], lit[8:], mask[8:]
            )
    return loss


def fingerprint(xs):
    h = hashlib.sha256()
    for z in xs:
        h.update(z.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(tag, steps):
    start = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    split = splits()
    for t in range(60):
        refs = sum(reference_blocks(t), [])
        assert len(set(refs)) == 6 and set(refs).isdisjoint(
            i // 8 for i in range(t, t + 5)
        )
    conf = json.loads((PRE.parent / "config.json").read_text())
    assert conf["split"] == split
    calibration = conf["calibration"]
    net = Lab(calibration, compact=True)
    warm = tag in "AC"
    if warm:
        net.load_state_dict(read(PRE)["state"], strict=True)
    net = net.cuda().to(memory_format=torch.channels_last).requires_grad_(True).train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    params = list(net.parameters())
    avg = list(ema.parameters())
    loss_fn = old_objective if tag in "AB" else dark_objective
    dst = EXP / tag
    dst.mkdir(parents=True, exist_ok=False)
    opt = torch.optim.AdamW(
        params, lr=2e-4, betas=(0.9, 0.99), weight_decay=0.001, fused=True
    )
    record = dict(
        tag=tag,
        device=torch.cuda.get_device_name(),
        seed=SEED,
        init=str(PRE.relative_to(ROOT)) if warm else "random",
        params=sum(p.numel() for p in params),
        initial_sha=fingerprint(params),
        objective=loss_fn.__name__,
        script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        teacher=False,
        steps=steps,
        peak_lr=2e-4,
        calibration=calibration,
        split=split,
        patch=256,
        real=8,
        synth=4,
    )
    (dst / "config.json").write_text(json.dumps(record, indent=2))
    print(tag, record["params"], record["init"], record["objective"], flush=True)
    db = Bank(CACHE, SOURCE, split, dev=True, texture=True)
    dev = [db.batch(384, 4, dev=True, dev_start=k) for k in (0, 12, 24, 36, 48, 59)]
    del db
    bank = Bank(CACHE, SOURCE, split, seed=SEED, texture=True)
    torch.manual_seed(SEED)
    ids = {}
    best = math.inf
    batch = []
    with (dst / "metrics.jsonl").open("w") as log:
        for i in range(steps + 1):
            if i % 250 == 0 or i == steps:
                v = validate(ema, dev)
                score = select(v)
                assert math.isfinite(score)
                coverage = bank.report()
                complete = all(
                    min(r["per_start"]) > 0 for r in coverage["coverage"].values()
                )
                update = complete and score < best
                row = dict(
                    step=i,
                    seconds=round(time.monotonic() - start, 2),
                    loss_train=float(torch.stack(batch).mean()) if batch else None,
                    score=score,
                    all_windows=complete,
                    best=update,
                    **v,
                )
                batch.clear()
                print(
                    tag,
                    i,
                    *[
                        round(row[k], 4)
                        for k in ("seconds", "score", "psnr", "fine_corr", "flat")
                    ],
                    flush=True,
                )
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                for name, save in (("best", update), ("last", i == steps)):
                    if save:
                        torch.save(
                            dict(
                                state=ema.state_dict(),
                                step=i,
                                dev=score,
                                compact=True,
                                calibration=calibration,
                            ),
                            dst / "pending.pt",
                        )
                        (dst / "pending.pt").replace(dst / (name + ".pt"))
                if update:
                    best = score
                if i == steps:
                    break
            x, g, m, d, _, _ = bank.batch(256, 8, 4)
            if i in {0, steps // 2, steps - 1}:
                ids[i] = fingerprint((x, g, m, d))
                assert d[:8, 2].max() == 0 and d[8:, 2].min() == 1
                (dst / "batches.json").write_text(json.dumps(ids, indent=2))
            opt.param_groups[0]["lr"] = (
                2e-4
                * min((i + 1) / 80, 1.0)
                * (0.1 + 0.45 * (1 + math.cos(math.pi * i / steps)))
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = net(x.contiguous(memory_format=torch.channels_last))[0]
            loss = loss_fn(p.float(), g, m, d)
            loss.backward()
            if i == 0:
                assert all(p.grad is not None for p in params)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            batch.append(loss.detach())
            with torch.no_grad():
                torch._foreach_lerp_(avg, params, max(0.03, 2.0 / (i + 2)))
    assert complete
    (dst / "coverage.json").write_text(json.dumps(coverage, indent=1))
    (dst / "done.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                steps=steps,
                best_step=read(dst / "best.pt")["step"],
                score=best,
                final_sha=fingerprint(avg),
            )
        )
    )
    print(tag, "finished", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", choices=list("ABCD"))
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()
    for tag in args.groups:
        train(tag, args.steps)
