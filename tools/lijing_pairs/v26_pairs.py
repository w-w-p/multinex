"""Train original seven-channel V26 Lab directly on the registered 540p Lijing PNG pairs."""

from pathlib import Path
import argparse
import copy
import hashlib
import json
import math
import sys
import time
import itertools

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/v26"))
from network import V26  # noqa: E402
from photometry import pack as pack_v26, ramp  # noqa: E402
from train import luma as y  # noqa: E402


def box(v, k):
    return F.avg_pool2d(v, k, 1, k // 2, count_include_pad=False)


DATA = ROOT / "datasets/lijing_0lc009b2_pairs_20261214"
NAME = "v26_lab_pairs_20261221"
EXP = ROOT / "experiments" / NAME
OUT = ROOT / "video_outputs" / NAME
LAB = ROOT / "experiments/v26/lab3/best.pt"
FIVE = (0, 1, 2, 3, 4)
ALL = np.array(list(itertools.combinations(range(8), 5)))
SEED = 26221


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def model(path):
    ck = read(path)
    net = V26()
    net.load_state_dict(ck["state"], strict=True)
    assert sum(a.numel() for a in net.parameters()) == 16350531
    return net.eval().cuda().to(memory_format=torch.channels_last)


def split():
    def paths(folder):
        return sorted(f.stem for f in (DATA / folder / "gt").glob("*.png"))

    train = paths("train")
    s = dict(
        train=[k for k in train if not k.startswith("pos08_")],
        dev=[k for k in train if k.startswith("pos08_")],
        compare=paths("val"),
    )
    orig = json.loads((LAB.parent / "config.json").read_text())
    assert all(sorted(orig[k]) == s[k] for k in ("train", "dev"))
    assert list(map(len, s.values())) == [32, 4, 12]
    assert len({k.rsplit("_v", 1)[0] for keys in s.values() for k in keys}) == 12
    return s


def sample(k, folder):
    d = DATA / folder

    def load(path, gray=False):
        a = cv2.imread(str(path), 0 if gray else 1)
        assert a is not None and a.shape[:2] == (540, 960) and a.dtype == np.uint8, path
        return a[:, :, None] if gray else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)

    frames = np.stack([load(d / "dark_1f" / f"{k}_f{i * 8:02d}.png") for i in range(8)])
    gt = load(d / "gt" / f"{k}.png")
    mask = load(d / "mask" / f"{k}.png", True)
    dark = load(d / "dark_mfnr" / f"{k}_64f.png")
    return frames, gt, mask, dark


def protect(one, history, support):
    # Identical residual motion check to tools/v26/replay.py.
    diff = cv2.cvtColor(one - history, cv2.COLOR_RGB2GRAY)
    motion = ramp((np.abs(cv2.blur(diff, (5, 5))) - 2.5) / 4.0)
    motion = cv2.dilate(motion, np.ones((5, 5), np.uint8))
    return history + (one - history) * motion[:, :, None], support * (1 - motion)


def pack(a, ids=FIVE):
    frames, gt, m, dark = a
    inp = frames[list(ids)].astype(np.float32)
    hist, conf = protect(inp[-1], inp.mean(0), np.ones((540, 960), np.float32))
    x = pack_v26(inp[-1], hist, conf)

    def t(z):
        return (
            torch.as_tensor(z, device="cuda").permute(2, 0, 1).unsqueeze(0).float()
            / 255
        )

    return (
        t(x),
        t(gt),
        t(m),
        t(dark),
        t(frames[list(set(range(8)) - set(ids))].mean(0).astype(np.float32)),
    )


class Crops:
    def __init__(self, keys):
        rows = []
        gains = []
        for k in keys:
            f, g, m, d = sample(k, "train")
            rows.append(np.concatenate([*f, g, m, d], axis=2))
            # Full-image statistics are shared by all crops of this view.
            probe = f[:, ::8, ::8].astype(np.float32)
            gains.append(
                np.stack(
                    [
                        np.clip(
                            22
                            / np.maximum(
                                np.minimum(probe[idx].mean(0), 86).mean((0, 1)), 1
                            ),
                            0.48,
                            1.65,
                        )
                        for idx in ALL
                    ]
                )
            )
        self.images = torch.tensor(np.stack(rows), device="cuda")
        self.gains = torch.tensor(np.stack(gains), device="cuda")
        self.count = np.zeros((len(keys), 8), int)
        self.rng = np.random.default_rng(SEED)
        self.combinations = np.zeros(len(ALL), int)
        self.ids = []
        self.coords = torch.arange(224, device="cuda")

    def batch(self):
        n = 8
        rng = self.rng
        if not self.ids:
            self.ids = rng.permutation(len(self.count)).tolist()
        sel = np.array(self.ids[:n])
        self.ids = self.ids[n:]
        which = rng.integers(len(ALL), size=n)
        ix = ALL[which]
        np.add.at(self.combinations, which, 1)
        self.count[sel[:, None], ix] += 1

        def dev(z):
            return torch.as_tensor(z, device="cuda")

        start = dev(rng.integers([0, 0], [540 - 224 + 1, 960 - 224 + 1], size=(n, 2)))
        row = start[:, 0, None, None] + self.coords[None, :, None]
        col = start[:, 1, None, None] + self.coords[None, None, :]
        ids = dev(sel)
        frames = dev(ix)
        batch = self.images[ids[:, None, None], row, col]
        if rng.random() < 0.5:
            batch = batch.flip(2)
        if rng.random() < 0.5:
            batch = batch.flip(1)
        if rng.random() < 0.5:
            batch = batch.transpose(1, 2)
        batch = batch.contiguous().float() / 255
        gain = self.gains[ids, dev(which)]
        channels = (frames[:, :, None] * 3 + torch.arange(3, device="cuda")).reshape(
            n, 1, 1, 15
        )
        x = batch.gather(-1, channels.expand(-1, 224, 224, -1))
        burst = x.view(n, 224, 224, 5, 3)
        one = burst[:, :, :, 4]
        hist = burst.mean(3)
        diff = y((one - hist).permute(0, 3, 1, 2)) * 255
        motion = ((box(diff, 5).abs() - 2.5) / 4).clamp(0, 1)
        motion = F.max_pool2d(motion.square() * (3 - 2 * motion), 5, 1, 2).permute(
            0, 2, 3, 1
        )
        support = 1 - motion
        hist = one + support * (hist - one)
        scale = gain[:, None, None, :]
        x = torch.cat([hist * scale, one * scale, support], dim=-1)
        return tuple(
            z.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
            for z in (x, batch[..., 24:27], batch[..., 27:28], batch[..., 28:])
        )


def weighted(z, m):
    return (z * m).mean() / m.mean().clamp_min(0.01)


def dist(a, b, m):
    return weighted(((a - b).square() + (0.5 / 255) ** 2).sqrt(), m)


def corr(a, b, m):
    def mu(v):
        return weighted(v, m)

    a = a - mu(a)
    b = b - mu(b)
    return mu(a * b) / ((mu(a.square()) * mu(b.square())).sqrt() + 1e-10)


def objective(p, g, m, d, kind):
    # All 64-frame targets are used as training guidance only, never concatenated to inputs.
    yp, yg, yd = y(p), y(g), y(d)
    loss = 0.46 * dist(p, g, m) + 0.58 * dist(
        F.avg_pool2d(p, 8), F.avg_pool2d(g, 8), F.avg_pool2d(m, 8)
    )
    loss = loss + 0.35 * dist(box(p - yp, 5), box(g - yg, 5), m)
    for ds, k, w in [(1, 5, 1.0), (2, 7, 0.75), (4, 7, 0.4)]:
        u = torch.cat([yp, yg, yd], dim=1)
        if ds > 1:
            u = F.avg_pool2d(u, ds)
        hp, hg, hd = (u - box(u, k)).chunk(3, 1)
        a = F.avg_pool2d(m, ds)
        if kind == "lit":
            loss = loss + w * (1.1 * dist(hp, hg, a) + 0.024 * (1 - corr(hp, hg, a)))
        else:
            # Match exposure changes only at edges whose direction agrees across illuminations.
            v = box(hd.square(), 7)
            common = box(hd * hg, 7).relu()
            denom = v + (0.38 / 255) ** 2
            match = (
                common / (denom * (box(hg.square(), 7) + (1.8 / 255) ** 2)).sqrt()
            ).clamp(0, 1)
            gain = (common / denom).clamp(0, 12)
            base = (1.04 / (box(u[:, 2:], 9) + 0.145)).clamp(1, 7)
            amp = base * (0.4 + 0.6 * match) + match * (gain - base).relu()
            target = (hd * amp * v / denom).clamp(-0.26, 0.26)
            loss = loss + w * (
                1.7 * dist(hp, target, a) + 0.025 * (1 - corr(hp, target, a))
            )
    return loss


@torch.no_grad()
def validate(net, dev):
    scores = []
    for x, g, m, d, ref in dev:
        p = net(x)[:, :, :540].clamp(0, 1)

        def h(a):
            return y(a) - box(y(a), 5)

        flat = box(h(d).square(), 9) < (0.7 / 255) ** 2
        scores.append(
            torch.stack(
                [
                    -10 * torch.log10(weighted((p - g).square(), m)),
                    corr(h(p), h(g), m),
                    corr(h(p), h(ref), m),
                    weighted(h(p).square(), m * flat).sqrt() * 255,
                ]
            )
        )
    psnr, lit, night, flat = torch.stack(scores).mean(0).tolist()
    return dict(
        psnr=psnr,
        lit_corr=lit,
        night_corr=night,
        flat=flat,
        score=psnr + 4 * lit + 4 * night - 0.25 * flat,
    )


def train(args):
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    start = time.monotonic()
    dst = EXP / args.tag
    dst.mkdir(parents=True, exist_ok=False)
    src = LAB
    net = model(src)
    net.train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    splits = split()
    rates = {"all": 3e-5}
    params = [dict(params=list(net.parameters()), peak=rates["all"], lr=rates["all"])]
    opt = torch.optim.AdamW(params, betas=(0.9, 0.99), weight_decay=0.001, fused=True)
    meta = dict(
        **vars(args),
        seed=SEED,
        init_path=str(src.relative_to(ROOT)),
        sha256=sha(src),
        script_sha256=sha(Path(__file__)),
        init_step=read(src)["step"],
        split=splits,
        device=torch.cuda.get_device_name(),
        dataset=str(DATA.relative_to(ROOT)),
        rates=rates,
        patch=224,
        batch=8,
        params=sum(a.numel() for a in net.parameters()),
        updated=sum(a.numel() for a in net.parameters() if a.requires_grad),
    )
    (dst / "config.json").write_text(json.dumps(meta, indent=2))
    print(args.tag, src, meta["device"], flush=True)
    bank = Crops(splits["train"])
    dev = [pack(sample(k, "train")) for k in splits["dev"]]
    best = -math.inf
    losses = []
    with (dst / "log.jsonl").open("w") as f:
        for i in range(0, args.steps + 1):
            if i % 150 == 0 or i == args.steps:
                rec = validate(ema, dev)
                assert all(math.isfinite(v) for v in rec.values())
                rec.update(
                    step=i,
                    seconds=round(time.monotonic() - start, 2),
                    loss=torch.stack(losses).mean().item() if losses else None,
                )
                losses.clear()
                ck = dict(
                    state=ema.state_dict(),
                    step=i,
                    dev_loss=-rec["score"],
                    dev_score=rec["score"],
                )
                if i and rec["score"] > best:
                    best = rec["score"]
                    torch.save(ck, dst / "best.pt")
                    rec["selected"] = True
                if i == args.steps:
                    torch.save(ck, dst / "last.pt")
                print(json.dumps(rec), file=f, flush=True)
                print(
                    args.tag,
                    i,
                    *[
                        round(rec[k], 4)
                        for k in (
                            "seconds",
                            "psnr",
                            "lit_corr",
                            "night_corr",
                            "flat",
                            "score",
                        )
                    ],
                    flush=True,
                )
            if i == args.steps:
                break
            ratio = min(1.0, (i + 1) / 100) * (
                0.12 + 0.88 * (1 + math.cos(math.pi * i / args.steps)) / 2
            )
            for group in opt.param_groups:
                group["lr"] = ratio * group["peak"]
            x, g, m, d = bank.batch()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = net(x)
            loss = objective(p.float(), g, m, d, args.kind)
            losses.append(loss.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), list(net.parameters()), 0.04
                )
    report = dict(
        frame_counts=dict(zip(splits["train"], bank.count.tolist())),
        combination_counts=bank.combinations.tolist(),
        best_step=read(dst / "best.pt")["step"],
        duration=time.monotonic() - start,
    )
    (dst / "coverage.json").write_text(json.dumps(report, indent=2))
    print("done", args.tag, report["best_step"], report["duration"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)

    ap.add_argument("--kind", choices=["lit", "matched"], default="matched")
    ap.add_argument("--steps", type=int, default=2400)
    train(ap.parse_args())
