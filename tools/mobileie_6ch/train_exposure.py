"""AVM exposure calibration. This script only changes the network by gradient updates."""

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
    from .train_detail import (
        CLEAN,
        OUT,
        ROOT,
        MobileIE6ChSlim,
        box,
        bursts,
        objective,
        pool,
        rgb,
        save,
        y,
    )
    from .train_full import dev_score, fidelity, full_frame, projection_loss, synthetic
else:
    from train_detail import (
        CLEAN,
        OUT,
        ROOT,
        MobileIE6ChSlim,
        box,
        bursts,
        objective,
        pool,
        rgb,
        save,
        y,
    )
    from train_full import dev_score, fidelity, full_frame, projection_loss, synthetic


def reduce_exposure(frame, rng, generator):
    """Mild through severe exposure loss, correlated sensor noise and variable AWB."""
    k = float(rng.uniform(0.13, 0.54))
    gamma = float(rng.uniform(0.94, 1.22))
    x = (k * frame.pow(gamma) - float(rng.uniform(-0.006, 0.012))).clamp_min(0.0)
    shift = torch.tensor(
        [rng.uniform(0.5, 1.12), 1.0, rng.uniform(0.48, 1.12)],
        device=x.device,
        dtype=x.dtype,
    )[None, :, None, None]
    strength = (1 - y(x) * 3.7).clamp(0, 1)
    x = x * (1 + strength * (shift - 1))
    # Spatially correlated noise dominates the dark regions. Vary hue and
    # dominant channel independently of the gain when forming a training pair.
    n = torch.randn(x.shape, device=x.device, generator=generator)
    sigma = float(rng.uniform(2.0, 6.0)) / 255
    noise = n[:, :1] * 0.46 + box(n[:, :1], 3) * 2.1 + box(n, 5) * 1.25
    return ((x + sigma * noise) * 255).round().clamp(0, 255) / 255


def read_pair(path, device, rng, generator):
    frame = torch.from_numpy(rgb(path)).to(device).permute(2, 0, 1)[None].float() / 255
    dark = reduce_exposure(frame, rng, generator)
    # Provide headroom for detail in the toe and shoulder of the reference.
    target = frame + 0.32 * frame * (1 - frame)
    return dark, target


def exposure_loss(pred, target):
    d = pred - target
    dy = y(d)
    dc = d - dy
    tint = pool(dc, 16)
    return (
        0.8 * dy.abs().mean()
        + 1.5 * pool(dy, 16).abs().mean()
        + 0.9 * dc.abs().mean()
        + 1.3 * tint.abs().mean()
        + 2.5 * tint.square().mean()
        + 0.65 * (dc - box(dc)).abs().mean()
        + 1.25 * (dy - box(dy)).abs().mean()
    )


def tile_loss(pred, original, ref):
    # Penalize local attenuation of repeatable detail, including small features
    # that would contribute very little to a global contrast measurement.
    a, b = y(pred), y(original)
    da, db, dr = (v - box(v) for v in (a, b, ref))
    energy = pool(dr.square(), 24)
    amp = pool((1.1 * db - da) * dr, 24) / (energy + 1e-6).sqrt()
    return (amp.relu() * (energy * 12000.0).clamp(0.0, 1.0)).mean()


@torch.no_grad()
def score(net, dev, identity, low, reference):
    m = dev_score(net, dev, identity, False)
    error, ratio, contrast = [], [], []
    for x, gt in low:
        pr = net(x)
        error.append(exposure_loss(pr, gt))
        ratio.append(y(pr).mean() / y(gt).mean())
        contrast.append(torch.std(y(pr)) / torch.std(y(gt)))
    m.update(
        shadow_error=float(torch.stack(error).mean()),
        brightness_ratio=float(torch.stack(ratio).mean()),
        contrast_ratio=float(torch.stack(contrast).mean()),
    )
    value = (
        m["objective"]
        - 0.27 * m["hp_ncc"]
        + 0.80 * m["identity_error"]
        + 0.60 * m["shadow_error"]
        + 0.13 * abs(1 - m["brightness_ratio"])
        + 0.05 * abs(1 - m["contrast_ratio"])
        + 0.25 * max(0, 1.05 - m["aligned_dn"] / reference)
    )
    return m, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--every", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=271221)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_device(device)
        torch.backends.cudnn.allow_tf32 = True
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    folder = args.out / "avm"
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "train_summary.json").exists():
        raise FileExistsError("Use an empty training output folder")
    all_clean = sorted(
        p
        for side in ("front", "back", "left", "right")
        for p in (CLEAN / side).glob("*.jpg")
    )
    # Fixed natural exposures for calibration checks, with disjoint frames
    # for this phase. The corpus has been used in the prior training phases.
    probes = all_clean[97::935]
    files = [p for p in all_clean if p not in probes]
    identity = [synthetic(p, device, False) for p in probes[:6]]
    dark = [read_pair(p, device, rng, gen) for p in probes[6:]]
    train, dev = bursts("avm")
    val = [full_frame(b, 0, device) for b in dev]
    assert len(train) == 14 and len(val) == 2 and dark
    source = ROOT / "experiments/mobileie_6ch_20261221/avm_stage4/best_slim_101k.pth"
    prev = args.out / "full/avm/best_slim_101k.pth"
    start_state = torch.load(prev, map_location="cpu", weights_only=True)
    original = torch.load(source, map_location="cpu", weights_only=True)["params"]
    net = MobileIE6ChSlim()
    net.load_state_dict(start_state["params"])
    net.to(device)
    teacher = MobileIE6ChSlim()
    teacher.load_state_dict(original)
    teacher.to(device).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=1e-5, fused=gpu
    )
    baseline = dev_score(teacher, val, identity, False)
    reference = baseline["aligned_dn"]
    before, _ = score(net, val, identity, dark, reference)
    meta = dict(
        domain="avm",
        hardware=torch.cuda.get_device_name(device) if gpu else "cpu",
        torch=str(torch.__version__),
        command=sys.argv,
        config={**vars(args), "out": str(args.out)},
        baseline=baseline,
        intermediate=before,
        initial_step=start_state["step"],
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        initial_sha256=hashlib.sha256(prev.read_bytes()).hexdigest(),
        clean_frames=len(files),
        training=[r.name for r in train],
        dev=[r.name for r in dev],
        history=[],
    )
    print(json.dumps(meta), flush=True)
    start = time.monotonic()
    best = math.inf
    agg = torch.zeros(3, device=device)
    count = 0
    for step in range(1, args.steps + 1):
        net.train()
        lr = (
            args.lr
            * min(1.0, step / 50)
            * (0.12 + 0.88 * math.cos(0.5 * math.pi * step / args.steps) ** 2)
        )
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        path = files[rng.integers(len(files))]
        if step % 5 == 0:
            x, gt = synthetic(path, device, False)
            loss = fidelity(net(x), gt)
        else:
            x, gt = read_pair(path, device, rng, gen)
            loss = exposure_loss(net(x), gt)
        loss.backward()
        x, gt, mask, ref, mean, real = full_frame(
            train[rng.integers(len(train))], rng.integers(8), device
        )
        old = teacher(x)
        if rng.random() < 0.28:
            x = reduce_exposure(x, rng, gen)
        pred = net(x)
        real_loss, _ = objective(pred, gt, mask, ref, mean, real, False)
        details = projection_loss(pred, old, ref, mask, False) + 3 * tile_loss(
            pred, old, ref
        )
        (0.90 * real_loss + details).backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        agg += torch.stack((loss.detach(), real_loss.detach(), details.detach()))
        count += 1
        if step == 1 or step % 100 == 0:
            print(
                step,
                float(loss.item()),
                round(norm.item(), 5),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if step % args.every == 0 or step == args.steps:
            m, value = score(net, val, identity, dark, reference)
            if not math.isfinite(value + loss.item() + norm.item()):
                raise FloatingPointError(step)
            row = dict(
                step=step,
                lr=lr,
                seconds=round(time.monotonic() - start, 2),
                score=value,
                dev=m,
                train=dict(
                    zip(("exposure", "real", "texture"), (agg / count).cpu().tolist())
                ),
            )
            agg.zero_()
            count = 0
            meta["history"].append(row)
            print(json.dumps(row), flush=True)
            ckpt = dict(params=net.state_dict(), step=step, domain="avm", dev=m)
            if value < best:
                best = value
                meta["selected"] = row
                save(folder / "best_slim_101k.pth", ckpt)
            save(folder / "last.pth", {**ckpt, "optimizer": optimizer.state_dict()})
            tmp = folder / "progress.tmp"
            tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
            tmp.replace(folder / "progress.json")
    selected = torch.load(
        folder / "best_slim_101k.pth", weights_only=True, map_location="cpu"
    )["params"]
    meta["changed"] = sum(int((v != original[k]).sum()) for k, v in selected.items())
    meta["max_abs_delta"] = max(
        float((v - original[k]).abs().max()) for k, v in selected.items()
    )
    assert meta["changed"] > 0
    (folder / "train_summary.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    print("FINISHED avm step", meta["selected"]["step"], "changed", meta["changed"])


if __name__ == "__main__":
    main()
