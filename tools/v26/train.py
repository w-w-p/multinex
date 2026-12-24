"""Train the full native V26 model. The 12 comparison views are never loaded here."""

from pathlib import Path
import argparse
import copy
import json
import math
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from network import V26
from photometry import gain_rgb


def read_view(directory, device):
    def load(name):
        return np.load(directory / (name + ".npy"), mmap_mode="r")

    one, five = load("one"), load("five")
    gains = torch.tensor(np.stack([gain_rgb(one), gain_rgb(five)]), device=device)
    data = np.concatenate(
        (five, one, load("gt"), load("support")[..., None], load("mask")[..., None]),
        axis=-1,
    )
    return torch.from_numpy(data).to(device), gains


def sample(data, b, s, device, dev=False, detail=False, mix=False):
    rand = random.Random(26) if dev else random
    stack = []
    gains = []
    modes = []
    for i in range(b):
        v, g = data[i % len(data)] if dev else rand.choice(data)
        y = rand.randrange(1081 - s)
        x = rand.randrange(1921 - s)
        a = v[y : y + s, x : x + s]
        if not dev:
            if rand.random() < 0.5:
                a = a.flip(1)
            if rand.random() < 0.25:
                a = a.flip(0)
        stack.append(a)
        mode = int(i >= len(data)) if dev else int(rand.random() > 0.35)
        gains.append(g[mode])
        modes.append(mode)
    a = torch.stack(stack).float().permute(0, 3, 1, 2) / 255.0
    scale = torch.stack(gains)[:, :, None, None]
    mf = torch.tensor(modes, device=device).view(-1, 1, 1, 1)
    ref, one, gt, support, mask = torch.split(a, (3, 3, 3, 1, 1), 1)
    support = support * mf
    ref = one + (ref - one) * mf
    if not dev:
        jitter = 0.008 if detail else 0.03
        scale = (
            scale
            * (0.94 + 0.12 * torch.rand(b, 1, 1, 1, device=device))
            * (1.0 - jitter + 2 * jitter * torch.rand(b, 3, 1, 1, device=device))
        )
        # Vary history availability in patches. An uncertain region must fall back to one.
        drop = F.interpolate(
            (torch.rand(b, 4, 4, device=device) < 0.09).float()[:, None],
            size=s,
            mode="nearest",
        )
        ref = ref + (one - ref) * drop
        support = support * (1 - drop)
    j = torch.cat((ref * scale, one * scale, support), 1)
    if mix and not dev:
        # Simulate a brighter, less noisy exposure with a measured noise residual.
        # Only same-split training targets are used. Keep one and history correlated.
        n = b // 3
        clean = gt[:n]
        tone = clean * (0.25 + 0.13 * torch.rand(n, 1, 1, 1, device=device))
        tone = tone * (
            1.0 + (luma(clean) - 0.37) * (0.45 * torch.rand(n, 1, 1, 1, device=device))
        )
        shared = torch.randn_like(tone) * 0.003
        eps = (one[:n] - a[:n, :3]) * (
            0.3 + 0.55 * torch.rand(n, 1, 1, 1, device=device)
        )
        current = tone + eps + shared
        hist = current - support[:n] * eps
        # Partial registration failures near a moving vertical boundary.
        shift = rand.choice((-9, -5, 4, 8))
        start = rand.randrange(s // 4, s * 3 // 4)
        region = slice(start, start + abs(shift) * 2)
        delta = hist.roll(shift, 3) - hist
        hist[:, :, :, region] += (
            0.22 * delta[:, :, :, region] * support[:n, :, :, region]
        )
        j[:n, :3] = hist.clamp(0, 1)
        j[:n, 3:6] = current.clamp(0, 1)
    return j.contiguous(memory_format=torch.channels_last), gt, (mask > 0.5).float()


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def loss_terms(p, g, m):
    def avg(x):
        return F.avg_pool2d(x, 2, 2)

    def err(x, w):
        return (torch.sqrt(x.square() + 1.0e-5) * w).mean() / w.mean().clamp_min(0.1)

    y, t = luma(p), luma(g)
    rgb = err(p - g, m)
    color = err((p - y) - (g - t), m)
    grad = 0.0
    band = 0.0
    a, b, w = y, t, m
    for k in (1.0, 0.85, 0.7, 0.45):
        d = a - b
        grad = grad + k * (
            err(d[:, :, :, 1:] - d[:, :, :, :-1], w[:, :, :, 1:] * w[:, :, :, :-1])
            + err(d[:, :, 1:] - d[:, :, :-1], w[:, :, 1:] * w[:, :, :-1])
        )
        # Match local contrast on registered structures; no adversarial texture target.
        ma = F.avg_pool2d(a, 5, 1, 2, count_include_pad=False)
        mb = F.avg_pool2d(b, 5, 1, 2, count_include_pad=False)
        band = band + k * err((a - ma) - (b - mb), w)
        a, b, w = avg(a), avg(b), avg(w)
    low = err(a - b, w)
    return torch.stack([rgb, color, grad, band, low])


def objective(z):
    return z[0] + 0.36 * z[1] + 0.22 * z[2] + 0.55 * z[3] + 0.24 * z[4]


def structure(p, g, m):
    """Local contrast and true colour. Mask non-corresponding edges and invalid areas."""
    y, t = luma(p), luma(g)

    def avg(x):
        return F.avg_pool2d(x, 2, 2)

    def mean(x):
        return F.avg_pool2d(x, 7, 1, 3, count_include_pad=False)

    cp, ct = avg(avg(p - y)), avg(avg(g - t))
    valid = avg(avg(m))
    saturation = (ct.abs().mean(1, keepdim=True) * 26.0).clamp(0, 3)
    chroma = ((cp - ct).abs() * (1.0 + saturation) * valid).mean()
    penalty = 0.0
    for weight in (0.7, 1.0, 1.0, 0.8, 0.6):
        my, mt = mean(y), mean(t)
        var_g = (mean(t * t) - mt * mt).clamp_min(0.0)
        var_p = (mean(y * y) - my * my).clamp_min(0.0)
        cov = mean(y * t) - my * mt
        similarity = (2.0 * cov + 0.0009) / (var_g + var_p + 0.0009)
        penalty = penalty + weight * ((1.0 - similarity) * m).mean()
        if weight <= 0.8:
            flat = (var_g < 0.00015).float()
            penalty = penalty + 2.0 * (flat * m * (y - my).abs()).mean()
        y, t, m = avg(y), avg(t), avg(m)
    return 1.8 * chroma + 0.11 * penalty


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = args.device
    dtype = (
        torch.bfloat16
        if device == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    model = V26().to(device=device, memory_format=torch.channels_last)
    print(
        "device",
        torch.cuda.get_device_name() if device == "cuda" else device,
        "dtype",
        dtype,
        "parameters",
        sum(x.numel() for x in model.parameters()),
    )
    if args.init:
        model.load_state_dict(
            torch.load(args.init, map_location="cpu", weights_only=True)["state"]
        )
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    params = list(model.parameters())
    shadows = list(ema.parameters())
    optim = torch.optim.AdamW(
        params,
        lr=args.lr,
        weight_decay=0.001,
        betas=(0.9, 0.99),
        fused=device == "cuda",
    )
    root = args.cache / "train"
    keys = json.loads((args.cache / "splits.json").read_text())["train"]
    dev = [k for k in keys if k.startswith("pos08_")]
    keys = [k for k in keys if k not in dev]
    assert len(dev) == 4 and len(keys) == 32
    args.out.mkdir(exist_ok=True, parents=True)
    record = dict(
        train=keys, dev=dev, args=vars(args), parameters=sum(x.numel() for x in params)
    )
    (args.out / "config.json").write_text(json.dumps(record, default=str, indent=2))
    data = [read_view(root / k, device) for k in keys]
    valid = [read_view(root / k, device) for k in dev]
    check = sample(valid, 8 if not args.detail else 16, 320, device, True)
    del valid
    best = math.inf
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        x, g, m = sample(
            data, args.batch, args.patch, device, detail=args.detail, mix=args.mix
        )
        lr = (
            args.lr
            * min(1.0, step / 80.0)
            * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / args.steps)))
        )
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=dtype, enabled=dtype != torch.float32):
            pred = model(x)
        terms = loss_terms(pred.float(), g, m)
        loss = objective(terms)
        if args.detail:
            loss = loss + structure(pred.float(), g, m)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        with torch.no_grad():
            torch._foreach_lerp_(shadows, params, max(0.025, 2.0 / (step + 1)))
            if step in [1, 10] or step % 50 == 0 or step == args.steps:
                metrics = dict(
                    step=step,
                    train=round(loss.item(), 6),
                    elapsed=round(time.monotonic() - start, 1),
                )
                if not math.isfinite(metrics["train"]):
                    raise ValueError(metrics)
                if step % args.eval_every == 0 or step == args.steps:
                    vx, vg, vm = check
                    pred = ema(vx).clip(0, 1)
                    dev_loss = objective(loss_terms(pred, vg, vm)).item()
                    if args.detail:
                        dev_loss += structure(pred, vg, vm).item()
                    score = -10 * torch.log10(
                        ((pred - vg).square() * vm).mean() / vm.mean()
                    )
                    metrics.update(
                        dev=round(dev_loss, 6), dev_psnr=round(score.item(), 3)
                    )
                    if dev_loss < best:
                        best = dev_loss
                        metrics["best"] = True
                        torch.save(
                            dict(state=ema.state_dict(), step=step, dev_loss=best),
                            args.out / "tmp.pt",
                        )
                        (args.out / "tmp.pt").replace(args.out / "best.pt")
                print(json.dumps(metrics), flush=True)
                with (args.out / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(metrics) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--detail", action="store_true")
    p.add_argument("--mix", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=26)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--lr", type=float, default=0.00018)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--patch", type=int, default=256)
    train(p.parse_args())
