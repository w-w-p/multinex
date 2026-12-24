"""Frozen weights, 12 historical views, identical crop/mask definitions to V26.1."""

import csv
import json
import argparse
import numpy as np
import cv2
import torch
from torch.nn import functional as F
from train_lab import BASE, load_model, pick, read as checkpoint
from calibrate import EXP, REPORT, CACHE, ROOT, SOURCE, splits
from data import decode, reference_blocks, split_luma
from burst_net import BurstNet
from prepare_full import frames, source_file, PAIRS
from texture_eval import cc, hp
from texture_windows import bands, corr
from runtime import pack5
from photometry import finish
from score import measure, read, slat_contrast_sigma, to_y, band
from texture_loss import luma, down

OLD = ROOT / "video_outputs/v261_texture"
TAGS = ["A1", "A2", "B", "D", "Sharp", "D2"]


def write(name, rows):
    with (REPORT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save(path, v):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert np.isfinite(v).all()
    assert cv2.imwrite(
        str(path),
        np.rint(v[:, :, ::-1]).clip(0, 255).astype("uint8"),
        [cv2.IMWRITE_PNG_COMPRESSION, 1],
    )


def setup():
    cv2.setNumThreads(2)
    REPORT.mkdir(exist_ok=True, parents=True)
    chosen = pick(TAGS)
    orig = BurstNet().eval()
    orig.load_state_dict(checkpoint(BASE)["state"])
    models = {"old": orig.cuda().to(memory_format=torch.channels_last)}
    results = {}
    for k in TAGS:
        folder = EXP / k
        status = json.loads((folder / "done.json").read_text())
        config = json.loads((folder / "config.json").read_text())
        rows = [
            json.loads(v) for v in (folder / "metrics.jsonl").read_text().splitlines()
        ]
        best = min(
            (v for v in rows if (v["step"] == 0 and k != "Sharp") or v["all_windows"]),
            key=lambda v: v["score"],
        )
        assert (
            status["selected"] == best["step"] == checkpoint(folder / "best.pt")["step"]
        )
        assert config["split"] == splits()
        net = load_model(k)
        assert all(
            torch.equal(a, b)
            for a, b in zip(net.align.parameters(), models["old"].align.parameters())
        )
        models[k] = net
        results[k] = dict(
            step=best["step"],
            params=config["params"],
            updated=config["updated"],
            seconds=status["seconds"],
            **{
                j: best[j]
                for j in [
                    "fine_corr",
                    "medium_corr",
                    "flat",
                    "lit_corr",
                    "score",
                    "psnr",
                ]
            },
        )
    print("validation choice", chosen, flush=True)
    return models, chosen, results


def run(net, x):
    with torch.autocast("cuda", dtype=torch.float16):
        return net(x)


def predict(net, x, gain, one):
    p, merged, s = run(net, x)

    def rgb(a):
        return a[0, :, :1080].float().permute(1, 2, 0).cpu().numpy() * 255

    out = rgb(p).clip(0, 255)
    post = finish(out, one, (rgb(merged) / gain).clip(0, 255))
    return out, post, s


def prepare(raw):
    one, gain, x = pack5(raw)
    x = torch.from_numpy(x).cuda().permute(2, 0, 1)[None] / 255
    return x, gain, one


def static(models, chosen, dev):
    (REPORT / "selection.json").write_text(
        json.dumps(dict(chosen=chosen, dev=dev), indent=2)
    )
    warps = json.loads(
        (ROOT / "video_outputs/isx031_static_check/registration.json").read_text()
    )
    assert set(warps) == set(splits()["compare"])
    rows = []
    regions = []
    for key in sorted(warps):
        folder = REPORT / "full" / key
        prev = OLD / key
        buf = frames(source_file(SOURCE, key, "off"))
        raw = np.array(buf[:5]).reshape(5, -1)
        x, gain, one = prepare(raw)
        assert np.abs(one - read(prev / "raw.png")).mean() < 0.6
        gt = read(prev / "gt.png")
        save(folder / "raw.png", one)
        save(folder / "gt.png", gt)
        save(
            folder / "mean.png",
            (
                x[0, :, :1080]
                .reshape(5, 3, 1080, 1920)
                .mean(0)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
                * 255
            )
            / gain,
        )
        lum = buf[..., ::2].reshape(64, 1080, 1920)
        dark = lum[8:].mean(0, dtype="f")
        gy = to_y(gt)
        spread = gt.max(2) - gt.min(2)
        m = cv2.imread(str(PAIRS / "val/mask" / (key + ".png")), 0)
        m = cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST)
        m = cv2.warpAffine(
            m,
            np.array(warps[key], dtype="f"),
            (1920, 1080),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        )
        m = cv2.erode(m, np.ones((19, 19), "uint8")) > 127
        flat = (
            m
            & (lum[:5].mean(0, dtype="f") < 25)
            & ((cv2.blur(gy * gy, (21, 21)) - cv2.blur(gy, (21, 21)) ** 2) < 6.25)
        )
        imgs = {}
        for name, net in models.items():
            p, post, s = predict(net, x, gain, one)
            if name == "old":
                support = s
            else:
                assert torch.equal(s, support)
            imgs[name] = np.rint(p)
            if name in ("old", chosen, "D"):
                imgs[name + "_post"] = np.rint(post)
        imgs["previousHQ"] = read(prev / "detail.png")
        for name, p in imgs.items():
            save(folder / (name + ".png"), p)
            q = to_y(p)
            mvals = measure(p, gt, m, flat, m & (spread < 10), m & (spread > 30))
            b = band(q)
            row = {k: float(v) if v is not None else None for k, v in mvals.items()}
            rows.append(
                dict(
                    view=key,
                    model=name,
                    flat_std=float(hp(q)[flat].std()),
                    dark_hp=cc(hp(q)[m], hp(dark)[m]),
                    **row,
                )
            )
            roi = []
            if key == "office_02__pos01_20261212_194653_v0":
                roi = [("blinds", (140, 534, 208, 664)), ("mesh", (340, 536, 430, 610))]
            if key == "pos04_20261212_190612_v1":
                roi = [
                    ("floor", (750, 795, 1150, 966)),
                    ("seam", (1130, 732, 1516, 961)),
                ]
            for label, loc in roi:
                x0, y0, x1, y1 = loc
                z = np.s_[y0:y1, x0:x1]
                isfloor = label in ("floor", "seam")
                u, v, w = (
                    (b[z], band(gy)[z], band(dark)[z])
                    if isfloor
                    else (hp(q[z]), hp(gy[z]), hp(dark[z]))
                )
                regions.append(
                    dict(
                        view=key,
                        model=name,
                        roi=label,
                        dark_corr=cc(u, w),
                        lit_corr=cc(u, v),
                        contrast=None
                        if isfloor
                        else float(slat_contrast_sigma(p, gt, loc)),
                    )
                )
        print(key, flush=True)
    write("per_view", rows)
    write("regions", regions)
    table = []
    for tag in imgs:
        sub = [r for r in rows if r["model"] == tag]
        r = dict(
            model=tag,
            **{
                k: np.nanmean([s[k] for s in sub], dtype=float)
                for k in sub[0]
                if k not in ["view", "model", "color_mae"]
            },
        )
        for q in regions:
            if q["model"] == tag:
                r[q["roi"] + "_corr"] = q["lit_corr"]
                if q["contrast"] is not None:
                    r[q["roi"] + "_dn"] = q["contrast"]
        table.append(r)
    write("summary", table)
    print("static done", flush=True)


def windows(models):
    rows = []
    for key in splits()["compare"]:
        raw = frames(source_file(SOURCE, key, "off"))
        buf = torch.tensor(raw, device="cuda")
        sums = split_luma(buf)
        rgb = torch.cat([decode(buf[i : i + 8]) for i in range(0, 64, 8)])
        m = (
            torch.tensor(np.load(CACHE / key / "mask.npy"), device="cuda")
            .gt(127)
            .float()[None, None]
        )
        m = 1 - F.max_pool2d(1 - m, 17, 1, 8)
        low = down(m, 8)
        gains = (
            22 / rgb[:, :, ::8, ::8].clamp_max(86).mean((2, 3)).clamp_min(1)
        ).clamp(0.48, 1.65)
        values = []
        for t in range(60):
            a, b = reference_blocks(t)
            dark = sums[a + b].float().sum(0)[None, None] / 48
            f, broad = bands(dark)
            x = (rgb[t : t + 5] * gains[t + 4, :, None, None] / 255).reshape(
                1, 15, 1080, 1920
            )
            x = F.pad(x, (0, 0, 0, 8), mode="replicate").contiguous(
                memory_format=torch.channels_last
            )
            stats = []
            for net in models.values():
                out = run(net, x)[0].float()[:, :, :1080].clamp(0, 1) * 255
                h, q = bands(luma(out))
                stats.append(torch.stack([corr(h, f, m), corr(q, broad, low)]))
            values.append(torch.stack(stats))
        values = torch.stack(values).cpu().numpy()
        assert np.isfinite(values).all()
        for i, v in enumerate(values):
            for name, (fine, wide) in zip(models, v):
                rows.append(
                    dict(
                        view=key,
                        start=i,
                        model=name,
                        fine=float(fine),
                        broad=float(wide),
                    )
                )
        del buf, rgb
        print(key, "windows done", flush=True)
    write("windows", rows)
    result = []
    for tag in models:

        def vector(name, k):
            return np.array([r[k] for r in rows if r["model"] == name])

        row = dict(model=tag)
        for k in ("fine", "broad"):
            v = vector(tag, k)
            assert len(v) == 720
            base = vector("old", k)
            row[k] = v.mean()
            row[k + "_wins"] = int((v > base).sum())
            row[k + "_view_wins"] = int(
                (v.reshape(12, -1).mean(1) > base.reshape(12, -1).mean(1)).sum()
            )
        result.append(row)
    write("windows_summary", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["static", "windows"])
    with torch.inference_mode():
        nets, chosen, dev = setup()
        if parser.parse_args().action == "static":
            static(nets, chosen, dev)
        else:
            windows(nets)
