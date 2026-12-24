"""Calibrate thin edges in dark AVM scenes and temporal consistency on Lijing."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

if __package__:
    from . import train_shadow as base
    from .train_detail import average, box, pool, y
else:
    import train_shadow as base
    from train_detail import average, box, pool, y


def surface_pair(image, rng, gen, lamp):
    x, target = base.dark_avm(image, rng, gen, lamp)
    ref = y(target)
    # Lift the toe of surfaces with signal, retaining light/dark separation across edges.
    rise = ((ref - 0.055) * 6.2).clamp(0, 1) * ((0.64 - ref) * 3).clamp(0, 1)
    offset = 0.085 * rise + 0.35 * (ref - base.broad(ref, 2)).clamp(-0.095, 0.095)
    return x, (target + offset).clamp(0, 1)


def sensor_pair(row, rng, device):
    # Independent mean from the other seven images of the same view, including chroma.
    index = int(rng.integers(8))
    arr = torch.from_numpy(row.frames).to(device).permute(0, 3, 1, 2).float() / 255
    single = arr[index : index + 1]
    ref = (arr.sum(0, keepdim=True) - single) / 7
    scale = float(rng.uniform(0.18, 0.55))
    z = 255 * y(ref) * scale
    curve = (
        16 + 36 * (1 - torch.exp(-z / 2.7)) + 136 * (1 - torch.exp(-z / 30)) + 0.28 * z
    ) / 255
    target = (
        curve
        + 0.67 * (curve - base.broad(curve, 3)).clamp(-0.12, 0.12)
        + 0.85 * (ref - y(ref))
    )
    shift = ref.new_tensor(
        [rng.uniform(-3, 5), rng.uniform(-2, 2), rng.uniform(-12, 3)]
    )[None, :, None, None]
    n = torch.randn_like(z)
    noise = (0.44 * n + 2.35 * box(n, 3)) * float(rng.uniform(1.2, 4.7))
    x = ((255 * single * scale + shift - y(shift) + noise).round().clamp(0, 255)) / 255
    return x, target.clamp(0, 1)


def edge_loss(pred, target, x):
    # Follow signed edges in the clean target, not high-frequency energy in the noisy input.
    p, g = y(pred), y(target)
    loss = base.floor_loss(pred, target, x)
    for scale in (1, 2, 4):
        a, b = (pool(v, scale) for v in (p, g))
        u, t = a - box(a), b - box(b)
        edge = ((t.abs() - 0.018) * 18).clamp(0, 1)
        loss = (
            loss
            + 0.75 * average((u - t).abs(), edge + 0.035)
            + 0.36 * average((t.abs() * 0.94 - u * t.sign()).relu(), edge + 0.035)
        )
    return loss


def paired_input(row, pair, index, other, device, rng, lower):
    # Two independent network calls in a batch share the same exposure perturbation.
    x, _, mask, _, mean, _ = base.get_batch(row, index, device)
    x2 = base.get_batch(row, other, device)[0]
    frame = (torch.cat([x, x2], 0), None, mask, None, mean, None)
    return base.lab_pair(frame, pair, rng, lower)


def stable_loss(pred, old, pair, mask, mean):
    # Both frames receive the same scene target. The stability term explicitly
    # penalizes a spurious edge which changes between views of a static surface.
    py = y(pred)
    common = (py[:1] + py[1:]) / 2
    delta = py[:1] - py[1:]
    valid = mask * (pair.mean(1, keepdim=True) < 0.25)
    quiet = valid * (1 - 50 * (pair[:, :1] - pair[:, 1:]).abs()).clamp(0, 1)
    anchor = base.lab_loss(pred.mean(0, keepdim=True), old, pair, mask, mean)
    clean = base.power_curve(pair.mean(1, keepdim=True), mean)
    error = common - clean
    agreement = average((delta.abs() + 6 * delta.square()), quiet)
    band = 0
    for s in (1, 2, 4):
        e = pool(error, s)
        d = pool(delta, s)
        band = band + average(
            (e - box(e)).abs() + 0.6 * (d - box(d)).abs(), pool(valid, s)
        )
    # Protect low-noise, better-exposed scenes from blanket sharpening.
    bright = ((mean * 255 - 16) / 9).clamp(0, 1).mean()
    prior = y(old)
    steady = average(((common - box(common)) - (prior - box(prior))).abs(), valid)
    return (
        0.87 * anchor
        + 0.90 * agreement
        + 0.76 * band
        + bright * (1.6 * steady + 0.5 * average((common - prior).abs(), valid))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=["avm", "lijing"])
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--lr", type=float, default=2.6e-5)
    parser.add_argument("--seed", type=int, default=82552)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=base.OUT)
    args = parser.parse_args()
    lab = args.domain == "lijing"
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_device(device)
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    folder = args.out / args.domain
    folder.mkdir(parents=True, exist_ok=False)
    prior = args.out / "initial" / args.domain
    init = prior / "best_slim_101k.pth"
    history = json.loads((prior / "train_summary.json").read_text())
    source = base.PREVIOUS / args.domain / "best_slim_101k.pth"
    net = base.MobileIE6ChSlim()
    teacher = base.MobileIE6ChSlim()
    for model, path in [(net, init), (teacher, source)]:
        model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)["params"]
        )
        model.to(device)
    teacher.requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5, fused=gpu)
    train, dev = base.bursts(args.domain)
    assert [r.name for r in train] == history["training"] and [
        r.name for r in dev
    ] == history["dev"]
    refs = base.load_references(train + dev, device) if lab else {}
    probes = [base.CLEAN / p for p in history["probes"]]
    files = sorted(
        p
        for side in ("front", "back", "left", "right")
        for p in (base.CLEAN / side).glob("*.jpg")
        if p not in probes
    )
    assert len(files) == history["clean_count"]

    checks = []
    for i, path in enumerate(probes):
        a = base.synthetic(path, device, lab)[0]
        if i < 4:
            checks.append(("identity", (a, a)))
        elif not lab:
            checks.append(("surface", surface_pair(a, rng, gen, i % 3 == 1)))
    for row in dev:
        if lab:
            for lower in (True, False):
                x, pair, mask, mean = paired_input(
                    row, refs[row.name], 0, 5, device, rng, lower
                )
                checks.append(
                    ("static", (x, teacher(x).mean(0, keepdim=True), pair, mask, mean))
                )
        else:
            checks.append(("sensor", sensor_pair(row, rng, device)))
            x, _, _, ref, _, _ = base.get_batch(row, 0, device)
            checks.append(("real", (x, teacher(x), ref)))

    def loss_on(group, data):
        p = net(data[0])
        if group == "static":
            return stable_loss(p, *data[1:])
        if group == "real":
            return base.real_avm_loss(p, *data[1:])
        if group == "identity":
            return base.fidelity(p, data[1])
        return edge_loss(p, data[1], data[0])

    @torch.no_grad()
    def validate():
        net.eval()
        groups = {}
        for key, data in checks:
            groups.setdefault(key, []).append(loss_on(key, data))
        stats = {k: float(torch.stack(vals).mean()) for k, vals in groups.items()}
        score = (
            stats["static"]
            if lab
            else 0.6 * stats["surface"] + 0.4 * stats["sensor"] + stats["real"]
        ) + stats["identity"]
        return dict(dev=stats, score=score)

    meta = dict(
        command=sys.argv,
        config={**vars(args), "out": str(args.out)},
        domain=args.domain,
        torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name(device) if gpu else "cpu",
        trainable=sum(p.numel() for p in net.parameters()),
        training=history["training"],
        dev=history["dev"],
        initial_step=history["selected"]["step"],
        initial_sha256=hashlib.sha256(init.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        baseline=validate(),
        history=[],
    )
    print(json.dumps(meta), flush=True)
    best = math.inf
    start = time.monotonic()
    running = []
    for step in range(1, args.steps + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        slot = step % 10
        lr = (
            args.lr
            * min(1, step / 40)
            * (0.15 + 0.85 * math.cos(0.5 * math.pi * step / args.steps) ** 2)
        )
        opt.param_groups[0]["lr"] = lr
        row = train[rng.integers(len(train))]
        if slot == 0 or (not lab and slot <= 3):
            a = base.synthetic(files[rng.integers(len(files))], device, lab)[0]
            if slot == 0:
                loss = 2 * loss_on("identity", (a, a))
            else:
                loss = loss_on("surface", surface_pair(a, rng, gen, slot == 2))
        elif lab:
            i, j = rng.choice(8, 2, replace=False)
            x, pair, mask, mean = paired_input(
                row, refs[row.name], i, j, device, rng, slot <= 5
            )
            if rng.random() < 0.5:
                x, pair, mask = (v.flip(-1) for v in (x, pair, mask))
            old = teacher(x).mean(0, keepdim=True)
            loss = loss_on("static", (x, old, pair, mask, mean))
        elif slot <= 6:
            loss = loss_on("sensor", sensor_pair(row, rng, device))
        else:
            x, _, _, ref, _, _ = base.get_batch(row, rng.integers(8), device)
            loss = 1.70 * loss_on("real", (x, teacher(x), ref))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        running.append(loss.detach())
        if step % 200 and step != args.steps:
            continue
        result = validate()
        record = dict(
            step=step,
            lr=lr,
            seconds=round(time.monotonic() - start, 2),
            train=float(torch.stack(running).mean()),
            **result,
        )
        print(json.dumps(record, allow_nan=False), flush=True)
        running.clear()
        meta["history"].append(record)
        state = dict(
            params=net.state_dict(), domain=args.domain, step=step, dev=record["dev"]
        )
        if record["score"] < best:
            best = record["score"]
            meta["selected"] = record
            base.save(folder / "best_slim_101k.pth", state)
        base.save(folder / "last.pth", {**state, "optimizer": opt.state_dict()})
        tmp = folder / "progress.tmp"
        tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        tmp.replace(folder / "progress.json")
    selected = torch.load(
        folder / "best_slim_101k.pth", map_location="cpu", weights_only=True
    )["params"]
    original = torch.load(init, map_location="cpu", weights_only=True)["params"]
    meta["changed"] = sum(int((v != original[k]).sum()) for k, v in selected.items())
    assert meta["changed"] and best < meta["baseline"]["score"]
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    tmp.replace(folder / "train_summary.json")
    print("FINISHED", args.domain, meta["selected"]["step"], meta["changed"])


if __name__ == "__main__":
    main()
