"""Full-field calibration and contrast training of the same MobileIE-6Ch weights."""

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
from torch.utils.data import DataLoader

if __package__:
    from .train_detail import (
        OUT,
        ROOT,
        MobileIE6ChSlim,
        Patches,
        average,
        box,
        bursts,
        measure,
        objective,
        pack,
        pool,
        rgb,
        save,
        unpack,
        y,
    )
else:
    from train_detail import (
        OUT,
        ROOT,
        MobileIE6ChSlim,
        Patches,
        average,
        box,
        bursts,
        measure,
        objective,
        pack,
        pool,
        rgb,
        save,
        unpack,
        y,
    )


def full_frame(burst, index, device):
    h, w = burst.mask.shape
    sample = pack(burst.crop(index, 0, 0, max(h, w)))
    x, gt, mask, ref, mean, real = unpack([t[None] for t in sample], device)
    if h % 32:

        def pad(v):
            return F.pad(v, (0, 0, 0, -h % 32), mode="reflect")

        x, gt, ref = map(pad, (x, gt, ref))
        mask = F.pad(mask, (0, 0, 0, -h % 32))
    return x, gt, mask, ref, mean, real


def projection_loss(pred, base, ref, mask, lab):
    """Do not reward ringing. Count contrast only when its sign agrees with other frames."""
    a, b = y(pred), y(base)
    total = 0.0
    for scale, weight in ((1, 1.0), (2, 0.45)):
        pv, bv, rv, w = (pool(v, scale) if scale > 1 else v for v in (a, b, ref, mask))
        hp, hb, hr = (v - box(v) for v in (pv, bv, rv))
        sigma = average(hr.square(), w).sqrt().clamp_min(1e-5)
        aligned = average(hp * hr, w) / sigma
        old = average(hb * hr, w) / sigma
        corr = aligned / (average(hp.square(), w) + 1e-8).sqrt()
        total += weight * (
            4.5 * ((1.12 if lab else 1.06) * old - aligned).relu()
            + 0.042 * (1.0 - corr)
        )
    return total


def synthetic(path, device, lab, rng=None):
    gt = rgb(path)
    if lab:
        gt = cv2.resize(gt, (960, 544), interpolation=cv2.INTER_AREA)
    a = torch.from_numpy(gt).to(device).permute(2, 0, 1)[None].float() / 255
    # Identity for native exposure. Else a moderate exposure change without
    # forcing neutral daylight colors on artificial illumination.
    scale = (
        1.0 if rng is None or rng.random() < 0.55 else float(rng.uniform(0.28, 0.90))
    )
    x = a * scale
    if scale != 1.0:
        x = (x + torch.randn_like(a) * (1 - scale) * 0.02).clamp(0, 1)
    return x, a


def fidelity(pred, target):
    delta = pred - target
    chroma = delta - y(delta)
    return delta.abs().mean() + 1.6 * chroma.abs().mean() + 0.9 * chroma.square().mean()


@torch.no_grad()
def dev_score(net, validation, identity, lab):
    m = measure(net, validation, lab)
    e = [fidelity(net(v), gt) for v, gt in identity]
    m["identity_error"] = float(torch.stack(e).mean())
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=["avm", "lijing"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", default=2000, type=int)
    parser.add_argument("--every", default=200, type=int)
    parser.add_argument("--lr", default=4e-5, type=float)
    parser.add_argument("--seed", default=261221, type=int)
    parser.add_argument("--workers", default=6, type=int)
    parser.add_argument("--batch", default=12, type=int)
    parser.add_argument("--patch", default=192, type=int)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_device(device)
        torch.backends.cudnn.allow_tf32 = True
    domain = args.domain
    lab = domain == "lijing"
    folder = args.out / domain
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "train_summary.json").exists():
        raise FileExistsError("Use an empty training output folder")
    train, dev = bursts(domain)
    patches = Patches(args, train)
    kwargs = (
        dict(prefetch_factor=1, multiprocessing_context="fork") if args.workers else {}
    )
    it = iter(
        DataLoader(
            patches,
            batch_size=args.batch,
            num_workers=args.workers,
            pin_memory=gpu,
            **kwargs,
        )
    )
    validation = [full_frame(row, 0, device) for row in dev]
    # The clean probes are from the training corpus. They guard against global
    # color drift, not an estimate of generalization to an unseen street.
    identity = [synthetic(f, device, lab) for f in patches.clean[100::1500]]
    original = (
        ROOT / f"experiments/mobileie_6ch_20261221/{domain}_stage4/best_slim_101k.pth"
    )
    warmup = args.out / "warmup" / domain / "best_slim_101k.pth"
    init = torch.load(warmup, weights_only=True, map_location="cpu")
    original_sd = torch.load(original, weights_only=True, map_location="cpu")["params"]
    teacher = MobileIE6ChSlim()
    teacher.load_state_dict(original_sd)
    teacher.to(device).requires_grad_(False).eval()
    net = MobileIE6ChSlim()
    net.load_state_dict(init["params"])
    net = net.to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=args.lr, fused=gpu, weight_decay=1e-5
    )
    baseline = dev_score(teacher, validation, identity, lab)
    before = dev_score(net, validation, identity, lab)
    meta = dict(
        domain=domain,
        hardware=torch.cuda.get_device_name(device) if gpu else "cpu",
        torch=str(torch.__version__),
        command=sys.argv,
        config={**vars(args), "out": str(args.out)},
        baseline=baseline,
        warmup=before,
        warmup_step=init["step"],
        initial_sha256=hashlib.sha256(warmup.read_bytes()).hexdigest(),
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        training=[r.name for r in train],
        dev=[r.name for r in dev],
        history=[],
    )
    print(json.dumps(meta), flush=True)
    best = math.inf
    start = time.monotonic()
    agg = torch.zeros(4, device=device)
    count = 0
    for step in range(1, args.steps + 1):
        net.train()
        lr = (
            args.lr
            * min(1.0, step / 60)
            * (0.13 + 0.87 * math.cos(0.5 * math.pi * step / args.steps) ** 2)
        )
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        full = step % 3 == 1
        if full:
            x, gt, mask, ref, mean, real = full_frame(
                train[rng.integers(len(train))], rng.integers(8), device
            )
            n = 1
        else:
            x, gt, mask, ref, mean, real = unpack(next(it), device)
            n = args.batch // 2
        pred = net(x)
        loss, _ = objective(pred, gt, mask, ref, mean, real, lab)
        old = teacher(x[:n])
        texture = projection_loss(pred[:n], old, ref[:n], mask[:n], lab)
        anchor = loss.new_zeros(())
        if full:
            image, target = synthetic(
                patches.clean[rng.integers(len(patches.clean))], device, lab, rng
            )
            anchor = fidelity(net(image), target)
        total = loss + texture + 1.2 * anchor
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        agg += torch.stack(
            (total.detach(), loss.detach(), texture.detach(), anchor.detach())
        )
        count += 1
        if step == 1 or step % 100 == 0:
            print(
                domain,
                step,
                round(total.item(), 6),
                round(norm.item(), 4),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if step % args.every == 0 or step == args.steps:
            m = dev_score(net, validation, identity, lab)
            ratio = m["aligned_dn"] / baseline["aligned_dn"]
            score = (
                m["objective"]
                - 0.35 * m["hp_ncc"]
                + 0.45 * max(0, 1.04 - ratio)
                + 0.8 * m["identity_error"]
                + 0.02 * m["chroma_hp"]
            )
            if not math.isfinite(score + total.item() + norm.item()):
                raise FloatingPointError(step)
            row = dict(
                step=step,
                lr=lr,
                seconds=round(time.monotonic() - start, 2),
                score=score,
                dev=m,
                train=dict(
                    zip(
                        ("total", "reconstruction", "texture", "identity_per_step"),
                        (agg / count).cpu().tolist(),
                    )
                ),
            )
            agg.zero_()
            count = 0
            meta["history"].append(row)
            print(json.dumps(row), flush=True)
            ckpt = dict(params=net.state_dict(), step=step, domain=domain, dev=m)
            if score < best:
                best = score
                meta["selected"] = row
                save(folder / "best_slim_101k.pth", ckpt)
            save(folder / "last.pth", {**ckpt, "optimizer": optimizer.state_dict()})
            tmp = folder / "progress.tmp"
            tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
            tmp.replace(folder / "progress.json")
    selected = torch.load(
        folder / "best_slim_101k.pth", weights_only=True, map_location="cpu"
    )["params"]
    meta["changed"] = sum(int((v != original_sd[k]).sum()) for k, v in selected.items())
    meta["max_abs_delta"] = max(
        float((v - original_sd[k]).abs().max()) for k, v in selected.items()
    )
    assert meta["changed"] > 0
    (folder / "train_summary.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    print(
        "FINISHED", domain, "step", meta["selected"]["step"], "changed", meta["changed"]
    )


if __name__ == "__main__":
    main()
