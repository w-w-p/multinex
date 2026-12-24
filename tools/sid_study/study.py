"""Paired SID Sony subset. Fixed validation crops, no test access during training."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from benchmark_multinex import build_model
from burst_net import BurstNet
from samples import ROOT

CACHE = ROOT / "rgb16"
OUT = Path("experiments/sid_study")
REPORT = Path("video_outputs/sid_study")
PAIRS = json.loads((ROOT / "pairs.json").read_text())
assert len(PAIRS) == len(set(p["scene"] for p in PAIRS)) == 56
assert len({f for p in PAIRS for f in [*p["short"], p["gt"]]}) == 336
assert all(
    p["scene"][0] == dict(train="0", test="1", val="2")[p["split"]] for p in PAIRS
)
H, W = 1424, 2128
B = 8
P = 192
SEED = 121617
SRC = {
    "mx": "pretrained_weights/Multinex_LOL-v2-real.pth",
    "v": "experiments/v261/texture_match/best.pt",
}
KEYS = ["psnr", "ssim", "hp_corr", "hp_scale", "hp_gain", "mae_dn"]
TARGET = (30.0, 0.90, 0.80)


def selected(split):
    return [p for p in PAIRS if p["split"] == split]


def matrix(p):
    return np.asarray(
        json.loads((CACHE / (p["scene"] + ".json")).read_text())["matrix"], np.float32
    )


def initialize():
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    global MAT, KERNEL
    mat = matrix(PAIRS[0])
    assert all(np.allclose(mat, matrix(q)) for q in PAIRS)
    MAT = torch.tensor(mat, device="cuda").view(3, 3, 1, 1)
    g = torch.arange(-5, 6, device="cuda").float()
    g = torch.softmax(-g.square() / 4.5, 0)
    KERNEL = torch.outer(g, g)[None, None]


def render(cam):
    # Common rendering of the black-subtracted, white-balanced linear signals.
    s = F.conv2d(cam.float(), MAT).clamp(0, 1)
    return torch.where(s <= 0.0031308, 12.92 * s, 1.055 * s.pow(1 / 2.4) - 0.055)


def load(p):
    a = np.load(CACHE / (p["scene"] + ".npy"))
    assert a.shape == (6, H, W, 3)
    return torch.from_numpy(a).cuda().permute(1, 2, 0, 3).reshape(H, W, 18)


def unpack(t):
    a = t.permute(0, 3, 1, 2).float()
    return a[:, :15], render(a[:, 15:])


def inputs(x, name, j=0):
    if name == "mx1":
        x = x[:, 3 * j : 3 * j + 3]
    if name == "mx5":
        x = x.reshape(x.size(0), 5, 3, *x.shape[-2:]).mean(1)
    # Same fixed affine encoding for both checkpoints, no fit on GT.
    return (
        (0.07 + 0.22 * x).clamp(0.0001, 1).contiguous(memory_format=torch.channels_last)
    )


def model(name):
    isv = name == "v5"
    net = BurstNet() if isv else build_model("multinex")
    src = SRC["v" if isv else "mx"]
    ini = torch.load(src, map_location="cpu", weights_only=True)
    net.load_state_dict(ini["state" if isv else "params"], strict=True)
    return net.cuda().to(memory_format=torch.channels_last), src


def predict(net, x, name):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p = net(x)
        if name == "v5":
            p = p[0]
    return p.float()


def Y(x):
    return 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def hp(a, k=5):
    r = k // 2
    return a[:, :, r:-r, r:-r] - F.avg_pool2d(a, k, 1)


def metrics(p, t):
    p = p.clamp(0, 1)
    y, g = Y(p), Y(t)
    a, b = hp(y), hp(g)

    def avg(x):
        return x.mean((1, 2, 3))

    a = a - a.mean((2, 3), True)
    b = b - b.mean((2, 3), True)
    xy = avg(a * b)
    xx = avg(a * a).clamp_min(1e-12)
    yy = avg(b * b).clamp_min(1e-12)
    u, v, uu, vv, uv = F.conv2d(
        torch.cat([y, g, y * y, g * g, y * g], dim=0), KERNEL
    ).chunk(5)
    ssim = ((2 * u * v + 0.0001) * (2 * (uv - u * v) + 0.0009)) / (
        (u * u + v * v + 0.0001) * (uu - u * u + vv - v * v + 0.0009)
    )
    return torch.stack(
        [
            -10 * avg((p - t).square()).clamp_min(1e-12).log10(),
            avg(ssim),
            xy / (xx * yy).sqrt(),
            (xx / yy).sqrt(),
            xy / yy,
            255 * avg((p - t).abs()),
        ],
        1,
    )


def meets(values):
    return all(values[k] >= thr for k, thr in zip(KEYS, TARGET))


def lossfn(p, g):
    # Explicit pixel and band alignment to the matched long exposure. No perceptual generator.
    y, t = Y(p), Y(g)
    err = p - g
    e = y - t
    return (
        err.abs().mean()
        + 0.5 * err.square().mean()
        + 0.22 * hp(e).abs().mean()
        + 0.16 * hp(F.avg_pool2d(e, 3), 7).abs().mean()
        + 0.18 * F.avg_pool2d(err, 8).abs().mean()
    )


def getbank(split):
    rows = selected(split)
    if split == "train":
        bank = torch.empty((len(rows), H, W, 18), device="cuda", dtype=torch.float16)
        for i, p in enumerate(rows):
            bank[i].copy_(load(p))
        return bank
    assert split == "val"
    tiles = []
    for q in rows:
        a = load(q)
        for r, c in ((240, 272), (520, 872), (800, 1472)):
            tiles.append(a[r : r + 384, c : c + 384])
    return [unpack(a) for a in torch.stack(tiles).split(3)]


@torch.no_grad()
def validate(net, name, dev):
    net.eval()
    a = torch.cat([metrics(predict(net, inputs(x, name), name), g) for x, g in dev])
    return dict(zip(KEYS, a.mean(0).tolist()))


def score(m):
    return m["psnr"] + 5 * m["ssim"] + 5 * m["hp_corr"]


def run(name, n, steps, bank, dev, out):
    d = out / f"{name}_{n}"
    d.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    net, src = model(name)
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.permutation(n) for _ in range(math.ceil(steps * B / n))])[
        : steps * B
    ].reshape(steps, B)
    # Shared crop coordinates and augmentations at a given n across branches.
    crop = np.random.default_rng(SEED + 1)
    top = crop.integers(0, H - P + 1, (steps, B))
    left = crop.integers(0, W - P + 1, (steps, B))
    aug = crop.integers(0, 8, steps)
    ids, rr, cc = [
        torch.as_tensor(a, dtype=torch.long, device="cuda")[:, :, None, None]
        for a in (idx, top, left)
    ]
    z = torch.arange(P, device="cuda", dtype=torch.long)
    rr = rr + z[None, :, None]
    cc = cc + z[None, None, :]
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0001, betas=(0.9, 0.99), weight_decay=0.0001, fused=True
    )
    peak = 1.5e-4 if name == "v5" else 8e-4
    conf = dict(
        name=name,
        scenes=[p["scene"] for p in selected("train")[:n]],
        valid=[p["scene"] for p in selected("val")],
        start=src,
        sha256=hashlib.sha256(Path(src).read_bytes()).hexdigest(),
        params=sum(p.numel() for p in net.parameters()),
        batch=B,
        patch=P,
        steps=steps,
        peak_lr=peak,
        seed=SEED,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        target=TARGET,
    )
    (d / "config.json").write_text(json.dumps(conf, indent=2))
    print(d, conf["params"], conf["device"], flush=True)
    use = [
        x
        for x in [
            0,
            50,
            100,
            250,
            500,
            750,
            1000,
            1250,
            1500,
            2000,
            2500,
            3000,
            3500,
            4000,
            4500,
            5000,
            5500,
            6000,
            steps,
        ]
        if x <= steps
    ]
    best = -math.inf
    seen = set()
    losses = []
    seconds = 0.0
    with (d / "metrics.jsonl").open("w") as log:
        torch.cuda.synchronize()
        start = last = time.perf_counter()
        for i in range(steps + 1):
            if i in use:
                torch.cuda.synchronize()
                seconds += time.perf_counter() - last
                losses_avg = torch.stack(losses).mean().item() if losses else 0
                losses.clear()
                m = validate(ema, name, dev)
                assert all(math.isfinite(x) for x in [*m.values(), losses_avg]), m
                v = score(m)
                better = v > best
                if better:
                    best = v
                    torch.save(
                        dict(state=ema.state_dict(), step=i, metrics=m), d / "best.pt"
                    )
                s = dict(
                    step=i,
                    train_seconds=round(seconds, 3),
                    wall_seconds=round(time.perf_counter() - start, 3),
                    tiles=i * B,
                    unique_short=len(seen),
                    unique_gt=len(set(e[0] for e in seen)),
                    loss=losses_avg,
                    score=v,
                    best=better,
                    near_gt=meets(m),
                    **m,
                )
                print(json.dumps(s), file=log, flush=True)
                print(
                    d.name,
                    i,
                    round(seconds, 1),
                    round(m["psnr"], 2),
                    round(m["ssim"], 4),
                    round(m["hp_corr"], 4),
                    better,
                    flush=True,
                )
                if i == steps:
                    break
                last = time.perf_counter()
            net.train()
            # All data budgets follow exactly the same schedule through 1,500 steps.
            opt.param_groups[0]["lr"] = (
                peak
                * min(1, (i + 2) / 60)
                * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(i, 5000) / 5000)))
            )
            t = bank[ids[i], rr[i], cc[i]]
            if aug[i] & 1:
                t = t.flip(1)
            if aug[i] & 2:
                t = t.flip(2)
            if aug[i] & 4:
                t = t.transpose(1, 2)
            x, g = unpack(t)
            j = i % 5
            seen.update(
                (int(k), h)
                for k in idx[i]
                for h in ([j] if name == "mx1" else range(5))
            )
            opt.zero_grad(set_to_none=True)
            p = predict(net, inputs(x, name, j), name)
            loss = lossfn(p, g)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()),
                    list(net.parameters()),
                    max(0.035, 2 / (i + 2)),
                )
                for a, b in zip(ema.buffers(), net.buffers()):
                    a.copy_(b)
    print("complete", d, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="+", help="name,n,steps")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    initialize()
    bank = getbank("train")
    dev = getbank("val")
    for task in args.tasks:
        name, n, steps = task.split(",")
        assert name in ["mx1", "mx5", "v5"] and int(n) in [8, 20, 40]
        run(name, int(n), int(steps), bank, dev, args.out)


if __name__ == "__main__":
    main()
