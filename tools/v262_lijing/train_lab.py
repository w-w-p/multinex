"""Matched A1/A2 comparison. Selection sees only pos08. B & D inherit the selected stage."""

import argparse
import copy
import hashlib
import json
import math
import time
import torch
from calibrate import CACHE, EXP, ROOT, SOURCE, splits
from data import Bank
from fit_texture import validate, select
from texture_loss import texture_terms, cost, luma, down, box, robust
from lab_model import Lab

BASE = ROOT / "experiments/v261/texture_match/best.pt"
SID = ROOT / "experiments/v262/A/best.pt"


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def load_model(tag):
    ck = read(EXP / tag / "best.pt")
    net = Lab(ck["calibration"], ck["compact"])
    net.load_state_dict(ck["state"], strict=True)
    return net.eval().cuda().to(memory_format=torch.channels_last)


def pick(tags):
    return min(tags, key=lambda t: read(EXP / t / "best.pt")["dev"])


def init(tag, calib):
    net = Lab(calib, tag in ("D", "D2"))
    if tag in ("A1", "A2"):
        src = BASE
        miss, extra = net.load_state_dict(read(src)["state"], strict=False)
        assert not extra and set(miss) == {"tail"} | {
            "detail." + k for k in net.detail.state_dict()
        }
        if tag == "A2":
            sd = read(SID)["state"]
            net.detail.load_state_dict(
                {k[7:]: v for k, v in sd.items() if k.startswith("detail.")},
                strict=True,
            )
        rates = {"detail": 4e-4}
    else:
        prev = pick(["A1", "A2"] + (["B"] if tag in ("D", "D2") else []))
        if tag == "D2":
            prev = "D"
        src = EXP / prev / "best.pt"
        miss, extra = net.load_state_dict(read(src)["state"], strict=False)
        assert all(k.startswith("core.center.") for k in miss + extra)
        if tag not in ("D", "D2"):
            assert not miss and not extra
        rates = {"detail": 1.0e-4, "core": 2.5e-5}
        if tag in ("D", "D2"):
            rates["center"] = 3.0e-4
    if tag in ("Edge", "Sharp"):
        rates = {"detail": 2.0e-4}
    net.requires_grad_(False)
    net.detail.requires_grad_(True)
    if "core" in rates:
        net.core.requires_grad_(True)
    return net.eval().cuda().to(memory_format=torch.channels_last), src, rates


def bands_loss(out, gt, mask, pair):
    # True textures: positive correlation between the two independent dark averages.
    # Synthetic targets: full high-frequency labels including color-neutral text.
    extra = 0
    for k, scale in [(5, 1.0), (13, 0.65)]:
        v = torch.cat([luma(out), luma(gt), pair[:, :2]], 1)
        v = v - box(v, k)
        pred, lit, a, b = v.chunk(4, 1)
        common = box(a * b, 9).relu()
        energy = 0.5 * box(a * a + b * b, 9)
        rel = common / (energy + (0.55 / 255) ** 2)
        ref = 0.5 * (a + b)
        cross = box(ref * lit * mask, 9).relu()
        match = (cross / (energy + (0.45 / 255) ** 2)).clamp(0, 14)
        # The dark observations set the sign. A bright-only reflection has no support.
        target = ref * (match * rel).detach()
        stable = mask * rel.square() * (1 - pair[:, 2:])
        extra = extra + scale * 0.85 * robust(pred, target, stable)
        u, w = (pred * mask)[8:], (lit * mask)[8:]

        def power(z):
            return z.square().mean((2, 3))

        cross = (u * w).mean((2, 3))
        corr = (cross + 1e-5) / ((power(u) + 1e-5) * (power(w) + 1e-5)).sqrt()
        extra = extra + scale * (
            0.027 * (1 - corr.mean()) + 0.45 * (u - w).abs().mean()
        )
    return extra


def contrast_loss(p, g, m, d):
    # Only on the real crops. Accept edge direction and amplitude from separate dark averages.
    z = torch.cat((luma(p[:8]), luma(g[:8]), d[:8, :2]), 1)
    loss = 0
    for res, k in [(1, 7), (2, 11)]:
        a = down(z, res)
        pred, ref, u, v = (a - box(a, k)).chunk(4, 1)
        mid = (u + v) * 0.5
        energy = box(mid.square(), 9) + (0.28 / 255) ** 2
        reliable = (
            box(u * v, 9).relu() / (0.5 * box(u * u + v * v, 9) + (0.28 / 255) ** 2)
        ).clamp(0, 1)
        cross = box(ref * mid, 9).relu()
        agree = (
            cross / (energy * (box(ref.square(), 9) + (2 / 255) ** 2)).sqrt()
        ).clamp(0, 1)
        mask = down(m[:8], res) * reliable.square() * agree.square()
        gain = (cross / energy).clamp(0, 12)
        # Weight weak, repeatable dark edges that have reliable contrast in the lit view.
        w = mask * (0.1 + (gain / 5).clamp(0, 1))
        target = (mid * gain).clamp(-0.22, 0.22)
        loss = loss + robust(pred, target, w)
    return loss


def train(tag, steps):
    start = time.monotonic()
    dst = EXP / tag
    dst.mkdir(exist_ok=False)
    seed = 26218
    torch.manual_seed(seed)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    split = splits()
    calib = json.loads((EXP / "calibration.json").read_text())
    calib = {k: calib[k] for k in ("tail", "tolerance")}
    net, src, rates = init(tag, calib)
    ema = copy.deepcopy(net).requires_grad_(False)
    teacher = (
        load_model(src.parent.name).requires_grad_(False) if tag in ("B", "D") else None
    )
    if tag == "D2":
        teacher = load_model("B").requires_grad_(False)
        feats = {}

        def capture(key):
            def save_feature(module, inp, out):
                feats[key] = out

            return save_feature

        teacher.core.center.register_forward_hook(capture("ref"))
        net.core.center.register_forward_hook(capture("student"))
    groups = {k: [] for k in rates}
    for k, p in net.named_parameters():
        if p.requires_grad:
            kind = (
                "center"
                if tag in ("D", "D2") and k.startswith("core.center.")
                else k.split(".")[0]
            )
            groups[kind].append(p)
    opt = torch.optim.AdamW(
        [dict(params=ps, lr=rates[k], peak=rates[k]) for k, ps in groups.items()],
        betas=(0.9, 0.99),
        weight_decay=0.001,
        fused=True,
    )
    params = [v for v in net.parameters() if v.requires_grad]
    avg = [v for k, v in ema.named_parameters() if net.get_parameter(k).requires_grad]
    conf = dict(
        tag=tag,
        device=torch.cuda.get_device_name(),
        seed=seed,
        source=str(src),
        source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        sid_detail=tag == "A2",
        steps=steps,
        rates=rates,
        patch=256,
        real=8,
        synth=4,
        calibration=calib,
        split=split,
        params=sum(p.numel() for p in net.parameters()),
        updated=sum(p.numel() for p in params),
    )
    if tag == "A2":
        conf["sid_sha256"] = hashlib.sha256(SID.read_bytes()).hexdigest()
    (dst / "config.json").write_text(json.dumps(conf, indent=2))
    print(tag, conf["params"], conf["updated"], src, flush=True)
    devbank = Bank(CACHE, SOURCE, split, dev=True, texture=True)
    dev = [
        devbank.batch(384, 4, dev=True, dev_start=k) for k in [0, 12, 24, 36, 48, 59]
    ]
    del devbank
    bank = Bank(CACHE, SOURCE, split, texture=True, seed=seed)
    torch.manual_seed(seed)
    best = math.inf
    losses = []
    with (dst / "metrics.jsonl").open("w") as log:
        for i in range(steps + 1):
            if i % 250 == 0 or i == steps:
                v = validate(ema, dev)
                score = select(v)
                assert math.isfinite(score)
                report = bank.report()
                full = min(min(r["per_start"]) for r in report["coverage"].values()) > 0
                record = dict(
                    step=i,
                    seconds=round(time.monotonic() - start, 2),
                    loss_train=torch.stack(losses).mean().item() if losses else None,
                    score=score,
                    all_windows=full,
                    best=score < best and ((i == 0 and tag != "Sharp") or full),
                    **v,
                )
                losses.clear()
                if record["best"]:
                    best = score
                    torch.save(
                        dict(
                            step=i,
                            dev=score,
                            state=ema.state_dict(),
                            compact=tag in ("D", "D2"),
                            calibration=calib,
                        ),
                        dst / "pending.pt",
                    )
                    (dst / "pending.pt").replace(dst / "best.pt")
                    (dst / "best_coverage.json").write_text(json.dumps(report))
                print(
                    tag,
                    i,
                    *(
                        round(record[k], 5)
                        for k in [
                            "seconds",
                            "score",
                            "psnr",
                            "fine_corr",
                            "medium_corr",
                            "flat",
                            "lit_corr",
                        ]
                    ),
                    record["best"],
                    flush=True,
                )
                log.write(json.dumps(record) + "\n")
                log.flush()
                if i == steps:
                    break
            x, g, m, d, _, _ = bank.batch(256, 8, 4)
            x = x.contiguous(memory_format=torch.channels_last)
            lr = min((i + 1) / 60, 1) * (
                0.18 + 0.41 * (1 + math.cos(math.pi * i / steps))
            )
            for group in opt.param_groups:
                group["lr"] = lr * group["peak"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(x)[0]
                if teacher is not None:
                    previous = teacher(x)[0]
            pred = pred.float()
            terms = texture_terms(pred, g, m, d, 1.28, True)
            loss = (
                cost(terms, 1.6)
                + bands_loss(pred, g, m, d)
                + 0.36 * terms[0]
                - 0.42 * terms[1]
            )
            if tag in ("Edge", "Sharp"):
                loss = loss + 3.5 * contrast_loss(pred, g, m, d)
            if teacher is not None:
                delta = pred - previous.float()
                stable = robust(box(down(delta, 8), 5), 0.0, down(m, 8))
                chroma = robust(down(delta - luma(delta), 4), 0.0, down(m, 4))
                loss = loss + 0.85 * stable + 0.29 * chroma
                if tag in ("D", "D2"):
                    loss = loss + 0.4 * robust(pred, previous.float(), m)
            if tag == "D2":
                u = feats["student"].float()
                v = feats["ref"].float()
                loss = (
                    loss
                    + 0.12 * (u - v).abs().mean() / v.abs().mean().clamp_min(0.01)
                    + 3 * robust(pred, previous.float(), m)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1)
            opt.step()
            losses.append(loss.detach())
            with torch.no_grad():
                torch._foreach_lerp_(avg, params, max(0.03, 2.0 / (i + 2)))
    assert full
    (dst / "coverage.json").write_text(json.dumps(report, indent=1))
    (dst / "done.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                steps=steps,
                selected=read(dst / "best.pt")["step"],
                score=best,
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "tags", nargs="+", choices=["A1", "A2", "B", "D", "Edge", "Sharp", "D2"]
    )
    p.add_argument("--steps", type=int)
    args = p.parse_args()
    for tag in args.tags:
        train(tag, args.steps or (3000 if tag == "B" else 2500))
