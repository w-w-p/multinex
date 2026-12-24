"""Full-frame MobileIE-6Ch adaptation for shadow tone and repeatable detail.

Only the training losses see same-exposure references or synthetic clean signals.
Deployment is the unmodified, stateless MobileIE6ChSlim.
"""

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
import torch.nn.functional as F

if __package__:
    from .train_detail import (
        CLEAN,
        ROOT,
        OUT as PREVIOUS,
        MobileIE6ChSlim,
        average,
        box,
        bursts,
        pool,
        save,
        y,
    )
    from .train_full import fidelity, full_frame, synthetic
else:
    from train_detail import (
        CLEAN,
        ROOT,
        OUT as PREVIOUS,
        MobileIE6ChSlim,
        average,
        box,
        bursts,
        pool,
        save,
        y,
    )
    from train_full import fidelity, full_frame, synthetic

OUT = ROOT / "experiments/mobileie_6ch_shadow_20261222"
REFS = ROOT / "experiments/lijing_order_20261221/refs"


def load_references(rows, device):
    # prepare_order.py stores two registered, disjoint 24-frame luma references.
    audit = json.loads((REFS / "audit.json").read_text())
    indices = audit["A"] + audit["B"]
    assert len(indices) == len(set(indices)) == 48
    assert not set(range(0, 64, 8)).intersection(indices)
    registered = {
        r["view"]
        for r in audit["rows"]
        if r["group"] == "train" and max(r["mae"]) < 0.05
    }
    refs = {}
    for row in rows:
        assert row.name in registered
        raw = np.load(REFS / (row.name + ".npy"))
        assert raw.shape == (540, 960, 2)
        arr = torch.from_numpy(raw.astype("f")).to(device).permute(2, 0, 1)[None] / (
            128 * 255
        )
        refs[row.name] = F.pad(arr, (0, 0, 0, 4), mode="reflect")
    return refs


def resize(x, shape):
    return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


def broad(x, k=4):
    return resize(box(pool(x, k), 5), x.shape[-2:])


def dark_avm(image, rng, generator, lamp):
    """Model clipping, a color cast and noise at several ISP correlation lengths."""
    _, _, h, w = image.shape

    def noise(s=1, c=1):
        n = torch.randn(
            (1, c, h // s, w // s), device=image.device, generator=generator
        )
        return resize(n, (h, w)) if s > 1 else n

    # Vary light across each frame and include smooth, dim surfaces with fine lines.
    scene = image
    if rng.random() < 0.45:
        # Keep the spatial structure, but lower the contrast of the background.
        level = float(rng.uniform(0.16, 0.54))
        a = float(rng.uniform(0.17, 0.65))
        scene = level * (1 - a) + a * image
        xx = torch.linspace(-1, 1, w, device=image.device)[None, None, None, :]
        yy = torch.linspace(-1, 1, h, device=image.device)[None, None, :, None]
        dist = (
            yy
            - float(rng.uniform(-0.6, 0.6))
            + float(rng.uniform(-0.8, 0.8)) * xx.square()
        ).abs()
        line = ((float(rng.uniform(1.5, 7)) - dist * h * 0.5) * 1.5).clamp(0, 1)
        scene = scene * (1 - float(rng.uniform(0.48, 0.95)) * line)

    strength = float(rng.uniform(0.08, 0.32))
    field = (1 + 0.38 * noise(256)).clamp(0.38, 1.65)
    clean = 255 * strength * field * scene.pow(float(rng.uniform(1.1, 1.85)))
    z = y(clean)
    # Toe calibrated in clean-signal DN. Deep shadows keep a slope and a black point.
    tone = (
        14 + 16 * (1 - torch.exp(-z / 1.6)) + 147 * (1 - torch.exp(-z / 29)) + 0.32 * z
    ) / 255
    tone = tone + 0.56 * (tone - broad(tone)).clamp(-0.16, 0.16)
    tint = (scene - y(scene)) * (0.69 + 0.25 * (z / 30).clamp(0, 1))
    target = (tone + tint).clamp(0, 1)

    # Randomize the channel near its black level as well as the common exposure.
    cast = image.new_tensor(
        [rng.uniform(-4, 5), rng.uniform(-3, 2), rng.uniform(-13, 3)]
    )[None, :, None, None]
    cast = (cast - y(cast)) * (1 - z / 95).clamp(0, 1)
    n = noise()
    grain = (0.39 * n + box(n, 3) * 2.1 + box(n, 5) * 1.4) * float(
        rng.uniform(2.5, 5.4)
    )
    blotches = noise(8) * float(rng.uniform(0.5, 2.2)) + noise(24) * float(
        rng.uniform(0.4, 1.65)
    )
    uv = box(noise(c=3), 3) * float(rng.uniform(2, 6)) + noise(12, 3) * 0.95
    # Quantize after per-channel clipping, like a rounded RGB input.
    x = (clean + cast + grain + blotches + uv).round().clamp(0, 255) / 255
    if lamp:
        yy = torch.arange(h, device=image.device)[:, None] - int(
            rng.integers(70, h - 70)
        )
        xx = torch.arange(w, device=image.device)[None, :] - int(
            rng.integers(70, w - 70)
        )
        alpha = (
            (float(rng.uniform(16, 43)) - (xx.square() + yy.square()).float().sqrt())
            / 7
            + 0.5
        ).clamp(0, 1)
        x = x.lerp(torch.ones_like(x), alpha)
        target = target.lerp(torch.ones_like(target), alpha)
    return x, target


def floor_loss(pr, target, x):
    diff = pr - target
    dy = y(diff)
    dc = diff - dy
    ref = y(target)
    dark = (1.25 - 2.1 * ref).clamp(0, 1)
    flat = (1 - 20 * box((ref - broad(ref)).abs())).clamp(0, 1)
    low = pool(dy, 16).abs().mean()
    toe = ((-dy - 0.026).relu() * dark).mean()
    # Differentiate isolated structure from coherent patches in otherwise flat areas.
    edge = (box((ref - box(ref)).abs()) * 60).clamp(0, 1)
    detail = ((dy - box(dy)).abs() * (0.55 + 2.5 * edge)).mean()
    mud = 0
    for s in (2, 4, 8):
        d = pool(dy, s)
        mud = mud + ((d - box(d)).abs() * pool(0.42 + 2 * flat * dark, s)).mean()
    color = dc.abs().mean() + pool(dc, 16).abs().mean() + (dc - box(dc)).abs().mean()
    white = average((1 - pr).abs(), (x.amin(1, keepdim=True) > 0.97).float())
    return (
        dy.abs().mean()
        + low
        + 0.9 * toe
        + 1.55 * detail
        + 1.22 * mud
        + 1.15 * color
        + 0.20 * white
    )


def power_curve(ref, mean):
    # Normalize toward a common dark exposure without forcing a constant frame mean.
    scale = ((16 / 255) / mean.clamp_min(0.04)).clamp(0.55, 1.15).sqrt()
    z = (255 * ref - 6).clamp_min(0) * scale
    return (22 + 12 * z / (1 + 0.056 * z)) / 255


def repeat_loss(py, pair, mask):
    """Local signed projections. Penalize weak response only on reliable bands."""
    total = 0
    for scale, win, weight, gain in (
        (1, 12, 0.62, 3.5),
        (2, 12, 1.9, 8.7),
        (4, 8, 1.45, 8.5),
        (8, 6, 0.8, 7.2),
    ):
        # Avoid max-pool selection of rare lamps and isolated specular pixels.
        stacked = torch.cat([py, pair], dim=1)
        v = pool(stacked, scale) if scale > 1 else stacked
        p, a, b = (v - box(v)).chunk(3, dim=1)
        band = 0.5 * (a + b)

        def tile(z):
            return pool(z, win)

        rms = (tile(band.square()) + 1e-8).sqrt()
        repeat = (tile(a * b) / (rms.square() + 1e-8)).clamp(0, 1)
        support = tile(pool(mask, scale)) * repeat
        goal = (gain * rms).clamp(max=0.065)
        signed = tile(p * band) / rms
        total += weight * average((goal - signed).relu(), support)
    return total


def lab_pair(frame, pair, rng, lower):
    x, _, mask, _, mean, _ = frame
    if lower:
        # Preserve actual single-frame read noise and change only the signal.
        ref = pair.mean(1, keepdim=True)
        fraction = float(rng.uniform(0.29, 0.71))
        base = float(rng.uniform(7.5, 11)) / 255
        shift = (1 - fraction) * (base - ref)
        x = (x + shift).clamp(0, 1)
        pair = base + fraction * (pair - base)
        mean = base + fraction * (mean - base)
    return x, pair, mask, mean


def lab_loss(pred, old, pair, mask, mean):
    py, oy = y(pred), y(old)
    ref = pair.mean(1, keepdim=True)
    curve = power_curve(ref, mean)
    # Share only coarse context with the previous model. Avoid copying old dark blobs.
    exposure = ((mean * 255 - 16) / 10).clamp(0, 1)
    low = broad(curve, 8)
    target = curve + 0.90 * (curve - broad(curve, 4)).clamp(-0.082, 0.082)
    target = target + 0.48 * exposure * (broad(oy, 8) - low)
    valid = mask * (ref < 0.25)
    diff = py - target
    color = pred - py - (old - oy)
    c = color.abs().mean() + pool(color, 12).abs().mean()
    # Suppress responses uncorrelated with the held-out frames, especially in flat regions.
    local = pool(diff, 2)
    err = local - box(local)
    band = average(err.abs() + 3 * err.square(), pool(valid, 2))
    texture = repeat_loss(py, pair, valid)
    return (
        0.85 * average(diff.abs(), valid)
        + 0.90 * average(pool(diff, 16).abs(), pool(valid, 16))
        + 1.20 * c
        + 1.35 * band
        + 2.45 * texture
        + 0.38 * average((py - oy).abs(), 1 - valid)
    )


def real_avm_loss(pr, old, ref):
    a, b = y(pr), y(old)
    # Match the prior model away from the toe, preserving real narrow structures.
    lift = 0.046 * (1 - broad(b, 4) * 3.1).clamp(0, 1)
    dy = a - b - lift
    color = pr - a - (old - b)
    fidelity_loss = (
        dy.abs().mean() + 1.5 * color.abs().mean() + 0.85 * pool(dy, 16).abs().mean()
    )
    signed = 0
    for s in [1, 2, 4]:
        v = pool(torch.cat([a, b, ref], 1), s)
        u, t, r = (v - box(v)).chunk(3, dim=1)
        desired = pool((1.10 * t - u) * r, 16)
        signed += (desired.relu() / (pool(r.square(), 16) + 1.0e-6).sqrt()).mean()
    return fidelity_loss + 1.6 * signed


def get_batch(row, index, device):
    x, _, mask, ref, mean, _ = full_frame(row, index, device)
    return x, None, mask, ref, mean, None


@torch.no_grad()
def measure(net, validation, lab):
    net.eval()
    costs = {}
    for group, args in validation:
        x = args[0]
        pred = net(x)
        if group == "identity":
            loss = fidelity(pred, args[1])
        elif group == "dark":
            loss = floor_loss(pred, args[1], x)
        elif lab:
            loss = lab_loss(pred, *args[1:])
        else:
            loss = real_avm_loss(pred, *args[1:])
        costs.setdefault(group, []).append(loss)
    metrics = {k: float(torch.stack(v).mean()) for k, v in costs.items()}
    if lab:
        score = metrics["real"] + 0.60 * metrics["dim"] + 0.5 * metrics["identity"]
    else:
        score = metrics["dark"] + 0.50 * metrics["real"] + 0.87 * metrics["identity"]
    return metrics, score


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", choices=["avm", "lijing"], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=221224)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    lab = args.domain == "lijing"
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_device(device)
        torch.backends.cudnn.allow_tf32 = True
    folder = args.out / args.domain
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "best_slim_101k.pth").exists() or (
        folder / "train_summary.json"
    ).exists():
        raise FileExistsError(folder)
    source = PREVIOUS / args.domain / "best_slim_101k.pth"
    params = torch.load(source, map_location="cpu", weights_only=True)["params"]
    net = MobileIE6ChSlim()
    teacher = MobileIE6ChSlim()
    for model in (net, teacher):
        model.load_state_dict(params, strict=True)
        model.to(device)
    teacher.eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=1.0e-5, fused=gpu
    )

    rows, dev = bursts(args.domain)
    assert (len(rows), len(dev)) == ((32, 4) if lab else (14, 2))
    refs = load_references(rows + dev, device) if lab else {}
    files = sorted(
        p
        for side in ("front", "back", "left", "right")
        for p in (CLEAN / side).glob("*.jpg")
    )
    probes = files[97::935]
    train_files = [p for p in files if p not in probes]
    assert len(probes) >= 10
    validation = []
    for i, path in enumerate(probes):
        clean = synthetic(path, device, lab)[0]
        if i < 4:
            validation.append(("identity", (clean, clean)))
        elif not lab:
            validation.append(("dark", dark_avm(clean, rng, gen, i % 3 == 0)))
    for row in dev:
        frame = get_batch(row, 0, device)
        if lab:
            for lower in (False, True):
                x, pair, mask, mean = lab_pair(frame, refs[row.name], rng, lower)
                validation.append(
                    ("dim" if lower else "real", (x, teacher(x), pair, mask, mean))
                )
        else:
            validation.append(("real", (frame[0], teacher(frame[0]), frame[3])))
    baseline, before = measure(net, validation, lab)
    metadata = dict(
        domain=args.domain,
        hardware=torch.cuda.get_device_name(device) if gpu else "cpu",
        torch=str(torch.__version__),
        config={**vars(args), "out": str(args.out)},
        command=sys.argv,
        training=[r.name for r in rows],
        dev=[r.name for r in dev],
        probes=[str(p.relative_to(CLEAN)) for p in probes],
        clean_count=len(train_files),
        init=str(source.relative_to(ROOT)),
        initial_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        trainable=sum(p.numel() for p in net.parameters()),
        baseline=baseline,
        baseline_score=before,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        history=[],
    )
    if lab:
        metadata["reference_audit_sha256"] = hashlib.sha256(
            (REFS / "audit.json").read_bytes()
        ).hexdigest()
    print(json.dumps(metadata), flush=True)
    best = math.inf
    start = time.monotonic()
    losses = []
    for step in range(1, args.steps + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        lr = (
            args.lr
            * min(1, step / 70)
            * (0.11 + 0.89 * math.cos(0.5 * math.pi * step / args.steps) ** 2)
        )
        opt.param_groups[0]["lr"] = lr
        slot = step % 10
        if slot == 0:
            image = synthetic(train_files[rng.integers(len(train_files))], device, lab)[
                0
            ]
            loss = 1.65 * fidelity(net(image), image)
        elif not lab and slot <= 6:
            image = synthetic(
                train_files[rng.integers(len(train_files))], device, False
            )[0]
            x, target = dark_avm(image, rng, gen, slot == 2)
            loss = floor_loss(net(x), target, x)
        else:
            row = rows[rng.integers(len(rows))]
            frame = get_batch(row, rng.integers(8), device)
            if lab:
                x, pair, mask, mean = lab_pair(frame, refs[row.name], rng, slot <= 5)
                if rng.random() < 0.5:
                    x, pair, mask = (v.flip(-1) for v in (x, pair, mask))
                loss = lab_loss(net(x), teacher(x), pair, mask, mean)
            else:
                x, ref = frame[0], frame[3]
                if rng.random() < 0.5:
                    x, ref = x.flip(-1), ref.flip(-1)
                loss = real_avm_loss(net(x), teacher(x), ref)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        losses.append(loss.detach())
        if step == 1 or step % 100 == 0:
            print(
                args.domain,
                step,
                round(float(loss), 5),
                round(float(norm), 4),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if step % args.every and step != args.steps:
            continue
        dev_metrics, score = measure(net, validation, lab)
        if not math.isfinite(score):
            raise FloatingPointError(step)
        record = dict(
            step=step,
            score=score,
            dev=dev_metrics,
            lr=lr,
            train=float(torch.stack(losses).mean()),
            seconds=round(time.monotonic() - start, 2),
        )
        losses.clear()
        metadata["history"].append(record)
        print(json.dumps(record), flush=True)
        state = dict(
            domain=args.domain, step=step, params=net.state_dict(), dev=dev_metrics
        )
        if score < best:
            best = score
            metadata["selected"] = record
            save(folder / "best_slim_101k.pth", state)
        save(folder / "last.pth", {**state, "optimizer": opt.state_dict()})
        tmp = folder / "progress.tmp"
        tmp.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        tmp.replace(folder / "progress.json")
    selected = torch.load(
        folder / "best_slim_101k.pth", map_location="cpu", weights_only=True
    )["params"]
    metadata["changed"] = sum(int((v != params[k]).sum()) for k, v in selected.items())
    assert metadata["changed"] > 0
    tmp.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    tmp.replace(folder / "train_summary.json")
    print(
        "FINISHED",
        args.domain,
        "step",
        metadata["selected"]["step"],
        "changed",
        metadata["changed"],
    )


if __name__ == "__main__":
    main()
