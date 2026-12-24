"""Evaluate the two released Lijing networks on the original independent YUYV takes."""

import argparse
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path
from contextlib import ExitStack, contextmanager
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from data import decode
from train_lab import load_model
from runtime import pack5
from photometry import finish

SRC = Path("datasets/lijing_0lc009b2_validation_20261218")
OUT = Path("video_outputs/lijing_night_20261218")
TAGS = ["D", "Sharp"]
H, W = 1080, 1920
cv2.setNumThreads(1)


def to_rgb_u8(x):
    return x.round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()


def rgbfloat(x):
    return x.permute(1, 2, 0).contiguous().cpu().numpy()


def save(path, x):
    a = to_rgb_u8(x)
    assert cv2.imwrite(str(path), a[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])


def ramp(x):
    a = x.clamp(0, 1)
    return a * a * (3 - 2 * a)


def lum(x):
    return x[0] * 0.299 + x[1] * 0.587 + x[2] * 0.114


def blur(x, k, sigma=None):
    n = k // 2
    u = x.reshape(-1, 1, H, W)
    if sigma is None:
        return F.avg_pool2d(F.pad(u, (n, n, n, n), mode="reflect"), k, 1).reshape_as(x)
    a = torch.as_tensor(cv2.getGaussianKernel(k, sigma), device=x.device, dtype=x.dtype)
    v = F.conv2d(F.pad(u, (n, n, 0, 0), mode="reflect"), a.T[None, None])
    return F.conv2d(F.pad(v, (0, 0, n, n), mode="reflect"), a[None, None]).reshape_as(x)


def replay_finish(p, one, source, med):
    # photometry.finish in tensor form, checked against its OpenCV path on each take.
    y0 = lum(one)
    y = lum(source)
    day = ramp((med - 57) / 25)
    bright = ramp((med - 25) / 17)
    local = blur(y, 5, 0.85) * 0.55 + 0.45 * y
    mapped = local + 0.52 * local * (255 - local) / (local + 42)
    c = blur(source - y, 11, 2)
    c = c - 0.65 * c[:, ::8, ::8].mean((1, 2), keepdim=True).clamp(-6, 6)
    measured = mapped + c * (1 + 45 / (local + 35))
    p = p * (1 - 0.7 * bright) + measured * 0.7 * bright
    py = lum(p)
    core = blur(py, 9, 1.45)
    d = core - blur(core, 17)
    evidence = blur(y, 3) - blur(y, 17)
    accept = ramp((blur(d * evidence, 7) - 0.7) / 9)
    p = p + accept * (0.53 * (py - core) + 0.43 * d).clamp(-8, 8)
    light = torch.maximum(blur(y0, 13, 2), y0 * 0.86)
    a = torch.maximum(ramp((light - 106) / 96), day)
    return (p * (1 - a) + one * a).clamp(0, 255)


def correct(x, bias):
    # Preserve measured Y. Remove the global colour cast gradually below the highlights.
    y = lum(x)
    c = x - y
    corrected = c - bias[:, None, None] * (1 - ramp((y - 70) / 80))
    v = (y - 5).relu()
    out = v * 323 / (v + 68)
    return (out + corrected * (1 + 54 / (y + 42))).clamp(0, 255)


def piece(raw, lo, hi):
    return torch.from_numpy(np.array(raw[lo:hi])).to("cuda")


def meanraw(raw, lo, hi):
    total = torch.zeros((H, W // 2, 4), device="cuda")
    for j in range(lo, hi, 16):
        total += piece(raw, j, min(j + 16, hi)).sum(0, dtype=torch.float32)
    return total / (hi - lo)


def high(y):
    return y - blur(y, 5)


def corr(x, y):
    a = x - x.mean()
    b = y - y.mean()
    return (a * b).mean() / (a.square().mean() * b.square().mean()).sqrt().clamp_min(
        1e-9
    )


def stats(x, ref):
    y = lum(x)
    h = high(y)[16:-16, 16:-16]
    return [y.mean(), corr(h, ref), h.std(), (y > 250).float().mean()]


@contextmanager
def video(path, dev):
    tmp = path.with_suffix(".part.mp4")
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-filter_threads",
        "1",
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        "-c:v",
        "h264_nvenc",
        "-gpu",
        str(dev),
        "-preset",
        "p5",
        "-rc",
        "vbr",
        "-cq",
        "13",
        "-b:v",
        "0",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    proc = subprocess.Popen(args, stdin=subprocess.PIPE)
    try:
        yield proc.stdin
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(path)
        tmp.replace(path)
    finally:
        if proc.poll() is None:
            proc.stdin.close()
            proc.wait()


def run(take, cam, models, device):
    n = take["frames_per_camera"]
    assert n in [450, 64] and take["accepted"]
    s = take["streams"][cam]
    name = f"video{cam}"
    assert s["device"] == "/dev/" + name and s["file"] == name + ".yuyv"
    path = SRC / take["name"] / s["file"]
    assert path.stat().st_size == s["bytes"] == n * H * W * 2
    raw = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, H, W // 2, 4))
    assert hashlib.sha256(raw).hexdigest() == s["sha256"]
    folder = OUT / str(n) / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "done.json").exists():
        print("Already processed", folder, flush=True)
        return
    record = dict(take=take["name"], camera=cam, sha256=s["sha256"], windows=n - 4)
    start = time.time()
    first = piece(raw, 0, 5)
    refraw = meanraw(raw, 5, 325 if n == 450 else 64)
    ref = decode(refraw)
    hr = high(refraw[..., ::2].flatten(-2))[16:-16, 16:-16]
    # Estimate the display bias from the first 5 frames only.
    avg5 = decode(first.float().mean(0))
    level = lum(avg5)
    mids = (level > 16) & (level < 70)
    bias = (avg5 - level)[:, mids].mean(1).clamp(-12, 12)
    bias = bias - lum(bias)
    record["subtract_cast_rgb"] = bias.tolist()
    if n == 450:
        repeat = meanraw(raw, 325, 450)
        y2 = repeat[..., ::2].flatten(-2)
        record["reference_repeat_corr"] = float(corr(hr, high(y2)[16:-16, 16:-16]))
        # Store the sum in uint32 to retain fractional DN from 320 frames.
        total = (refraw * 320).round().int().cpu().numpy().astype(np.uint32)
        np.save(folder / "sum320_yuyv.npy", total)
        avg64 = decode(meanraw(raw, 5, 69))
        for k, x in [
            ("mean5", avg5),
            ("mean64", avg64),
            ("mean320", ref),
            ("repeat125", decode(repeat)),
        ]:
            save(folder / (k + ".png"), x)
            save(folder / (k + "_lit.png"), correct(x, bias))
        y = refraw[..., ::2].flatten(-2)
        delta = F.avg_pool2d((y - y2)[None, None], 16, 16).abs()
        record["block_delta_p50_p95_p99"] = torch.quantile(
            delta, torch.tensor([0.5, 0.95, 0.99], device="cuda")
        ).tolist()
    one0 = decode(first[-1])
    save(folder / "single.png", one0)
    save(folder / "single_lit.png", correct(one0, bias))
    if n == 64:
        save(folder / "mean59_lit.png", correct(ref, bias))
    record["checks"] = {}
    rows = []
    with ExitStack() as ctx:
        pipes = {
            k: ctx.enter_context(video(folder / (k + ".mp4"), device)) for k in TAGS
        }
        frames = decode(first)
        for i in range(4, n):
            if i > 4:
                frames = torch.cat([frames[1:], decode(piece(raw, i, i + 1))])
            one = frames[-1]
            gain = (
                22 / one[:, ::8, ::8].clamp_max(86).mean((1, 2)).clamp_min(1)
            ).clamp(0.48, 1.65)[:, None, None]
            x = F.pad(
                (frames * gain / 255).reshape(1, 15, H, W),
                (0, 0, 0, 8),
                mode="replicate",
            ).contiguous(memory_format=torch.channels_last)
            med = lum(one)[::8, ::8].flatten().quantile(0.5)
            if i == 4:
                v, g, orig = pack5(raw[:5].reshape(5, -1))
                check = float(
                    (x[0].permute(1, 2, 0) * 255 - torch.from_numpy(orig).cuda())
                    .abs()
                    .max()
                )
                record["checks"]["pack5_max_dn"] = check
                assert check < 0.02, check
            values = [lum(one).mean()]
            for k, model in models.items():
                with torch.autocast("cuda", dtype=torch.float16):
                    pred, merge, _ = model(x)
                direct = (pred[0, :, :H].float() * 255).clamp(0, 255)
                src = (merge[0, :, :H].float() * 255 / gain).clamp(0, 255)
                post = replay_finish(direct, one, src, med)
                if i == 4:
                    refpost = finish(rgbfloat(direct), v, rgbfloat(src))
                    d = np.abs(refpost - rgbfloat(post))
                    record["checks"][k] = dict(
                        finish_mae=float(d.mean()), finish_max=float(d.max())
                    )
                    assert d.mean() < 0.01 and d.max() < 0.2, (k, d.mean(), d.max())
                    save(folder / (k + "_direct.png"), direct)
                    save(folder / (k + ".png"), post)
                if n == 450 and i == 329:
                    save(folder / (k + "_holdout.png"), post)
                values.extend(stats(post, hr))
                pipes[k].write(memoryview(to_rgb_u8(post)))
            rows.append([i] + torch.stack(values).tolist())
            if i in [4, 99, 199, 299, 399, n - 1]:
                print(
                    folder,
                    i,
                    round(time.time() - start, 2),
                    record["checks"],
                    flush=True,
                )
    assert len(rows) == n - 4 and np.isfinite(rows).all()
    with (folder / "per_frame.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            ["index0", "raw_Y"]
            + [
                k + "_" + s
                for k in TAGS
                for s in ["Y", "hp_corr", "hp_std", "sat_ratio"]
            ]
        )
        w.writerows(rows)
    record["seconds"] = time.time() - start
    record["summary"] = {}
    for k, j in [("raw", 1), ("D", 2), ("Sharp", 6)]:
        # Only disjoint windows for scoring: zero based 325..449 for the long take.
        a = np.array(rows)[325:] if n == 450 else np.array(rows)[:1]
        m = np.array(rows)
        r = dict(mean_y=float(m[:, j].mean()), frame_mean_y_sd=float(m[:, j].std()))
        if k != "raw":
            r.update(
                hp_corr=float(a[:, j + 1].mean()),
                hp_std=float(a[:, j + 2].mean()),
                sat=float(a[:, j + 3].mean()),
            )
        record["summary"][k] = r
    (folder / "done.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("cameras", nargs="+", type=int)
    a = p.parse_args()
    torch.cuda.set_device(a.gpu)
    doc = json.loads((SRC / "validation.json").read_text())
    assert doc["gt"] is None
    with torch.inference_mode():
        nets = {k: load_model(k) for k in TAGS}
        for take in sorted(doc["takes"], key=lambda t: -t["frames_per_camera"]):
            for c in a.cameras:
                run(take, c, nets, a.gpu)
