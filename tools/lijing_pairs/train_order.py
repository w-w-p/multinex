"""Paired fixed-budget matched continuation, differing only in regional luminance ordering."""

import argparse
import copy
import json
import math
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from scratch_d import data, splits, digest, coverage
from prepare_order import NAME, CACHE, A, B

ROOT = data.ROOT
EXP = ROOT / "experiments" / NAME
OUT = ROOT / "video_outputs" / NAME
SRC = ROOT / "experiments/v262d_scratch_20261221/matched/best.pt"
SOURCE_HASH = "ceb91be73ebc1cf9092d18cee5c4002df990c1d5013ff3b127de22461b827478"
SEEDS = [26221, 26222]
STEPS = 1200
WEIGHTS = {"control": 0.0, "order": 1.5}


def order_stats(yp, ref1, ref2, m):
    """Input planes [N,1,H,W] scaled to 0..1. Fixed support determined from references alone."""
    block = 32

    def pool(t):
        return F.avg_pool2d(t, block, block).flatten(1)

    support = pool(m)

    def diff(x):
        v = pool(x * m) / support.clamp_min(1.0e-6)
        return v.unsqueeze(-1) - v.unsqueeze(-2)

    dp, da, db = map(diff, (yp, ref1, ref2))
    mag = torch.minimum(da.abs(), db.abs())
    ok = support >= 0.8
    stable = (da * db > 0) & (mag >= 2.0 / 255.0) & (mag > (da - db).abs())
    valid = stable & ok.unsqueeze(-1) & ok.unsqueeze(-2)
    valid = valid.triu(diagonal=1)
    count = valid.sum((1, 2))
    signed = dp * da.sign()
    margin = (1.5 * mag).clamp_max(20.0 / 255.0)
    violations = (valid & (signed <= 0)).sum((1, 2))
    cost = ((margin - signed).relu() * valid).sum((1, 2)) / count.clamp_min(1)
    return cost.mean(), violations, count


def read_refs(k):
    r = np.load(CACHE / (k + ".npy"))
    assert r.dtype == np.uint16 and r.shape == (540, 960, 2)
    return r.astype("f") / 128.0


def initial():
    assert data.sha(SRC) == SOURCE_HASH
    ck = data.read(SRC)
    assert ck["step"] == 4800 and ck["kind"] == "matched"
    net = data.Lab(ck["calibration"], compact=True)
    net.load_state_dict(ck["state"], strict=True)
    return net, ck["calibration"]


def do_train(seed):
    t0 = time.monotonic()
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cv2.setNumThreads(1)
    split = splits()
    meta = json.loads((CACHE / "audit.json").read_text())
    assert meta["A"] == A and meta["B"] == B
    assert (
        sorted(
            r["view"]
            for r in meta["rows"]
            if r["group"] == "train" and not r["view"].startswith("pos08_")
        )
        == split["train"]
    )
    bank = data.Crops(split["train"])
    bank.rng = np.random.default_rng(seed)
    # Use spare channels in Crops so the same crop, reflection and transpose apply to both references.
    extra = np.stack(
        [np.load(CACHE / (k + ".npy")).view(np.uint8) for k in split["train"]]
    )
    assert extra.shape == (32, 540, 960, 4)
    bank.images = torch.cat((bank.images, torch.as_tensor(extra, device="cuda")), dim=3)
    dev = [data.pack(data.sample(k, "train")) for k in split["dev"]]
    net, cal = initial()
    trainable = sum(p.numel() for p in net.core.parameters())
    net.align.requires_grad_(False)
    net.detail.requires_grad_(False)
    peak = 4e-5
    cfg = dict(
        seed=seed,
        steps=STEPS,
        weight=WEIGHTS,
        batch=8,
        crop=224,
        peak_lr=peak,
        trainable=trainable,
        init_sha256=SOURCE_HASH,
        split=split,
        calibration=cal,
        frozen=["align", "detail"],
        script_sha=data.sha(Path(__file__)),
        data_sha=data.sha(Path(data.__file__)),
        refs_sha=data.sha(CACHE / "audit.json"),
        time_start=time.time(),
        gpu=torch.cuda.get_device_name(),
    )
    dest = EXP / str(seed)
    dest.mkdir(exist_ok=False)
    (dest / "config.json").write_text(json.dumps(cfg, indent=2))
    pairs = {}
    for label in WEIGHTS:
        model = copy.deepcopy(net).cuda().to(memory_format=torch.channels_last).train()
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        params = list(model.core.parameters())
        opt = torch.optim.AdamW(
            params, lr=peak, betas=(0.9, 0.99), weight_decay=0.001, fused=True
        )
        pairs[label] = (model, ema, params, opt, list(ema.core.parameters()))
    assert len({digest(p[0]) for p in pairs.values()}) == 1
    print("start", seed, trainable, flush=True)
    logs = []
    with (dest / "log.jsonl").open("w") as fp:
        for i in range(STEPS + 1):
            if i % 200 == 0:
                stats = torch.stack(logs).mean(0).tolist() if logs else None
                logs.clear()
                for idx, (key, (model, ema, params, opt, shadows)) in enumerate(
                    pairs.items()
                ):
                    rec = data.validate(ema, dev)
                    assert all(math.isfinite(v) for v in rec.values())
                    rec.update(
                        step=i, group=key, elapsed=round(time.monotonic() - t0, 1)
                    )
                    if stats:
                        rec.update(
                            train_matched=stats[idx][0],
                            train_order=stats[idx][1],
                            inverted=stats[idx][2],
                            valid_pairs=stats[idx][3],
                        )
                    print(json.dumps(rec), file=fp, flush=True)
                    print(i, key, round(rec["score"], 4), rec["elapsed"], flush=True)
            if i == STEPS:
                break
            x, g, m, aux = bank.batch()
            dark = aux[:, :3]
            raw = (aux[:, 3:] * 255.0).round()
            refs = (raw[:, ::2] + 256.0 * raw[:, 1::2]) / (255.0 * 128.0)
            lr = (
                peak
                * min(1, (i + 1) / 75)
                * (0.1 + 0.9 * (1 + math.cos(math.pi * i / STEPS)) / 2)
            )
            per = []
            first = None
            for key, (model, ema, params, opt, shadows) in pairs.items():
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = model(x)[0].float()
                if i == 0:
                    if first is not None:
                        assert torch.allclose(p.detach(), first, atol=1e-5)
                    first = p.detach()
                base = data.objective(p, g, m, dark, "matched")
                rank, wrong, total = order_stats(data.y(p), refs[:, :1], refs[:, 1:], m)
                loss = base + WEIGHTS[key] * rank
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(shadows, params, max(0.04, 2 / (i + 2)))
                per.append(
                    torch.stack(
                        [
                            base.detach(),
                            rank.detach(),
                            wrong.sum().float(),
                            total.sum().float(),
                        ]
                    )
                )
            logs.append(torch.stack(per))
    for tag, (_, ema, _, _, _) in pairs.items():
        assert digest(ema.align) == digest(net.align) and digest(ema.detail) == digest(
            net.detail
        )
        assert digest(ema.core) != digest(net.core)
        torch.save(
            dict(
                state=ema.state_dict(),
                calibration=cal,
                compact=True,
                step=STEPS,
                seed=seed,
                kind=tag,
                source=SOURCE_HASH,
            ),
            dest / (tag + ".pt"),
        )
    report = coverage(bank, split["train"])
    assert (
        min(report["combination_counts"]) > 0
        and min(min(row) for row in report["frame_counts"].values()) > 0
    )
    report["seconds"] = time.monotonic() - t0
    (dest / "done.json").write_text(json.dumps(report, indent=2))
    print("done", seed, report["seconds"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int, choices=SEEDS)
    do_train(ap.parse_args().seed)
