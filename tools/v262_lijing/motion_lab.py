"""Four original YUYV sequences. Also measure sensitivity to displaced history on pos08."""

import argparse
from pathlib import Path
import subprocess
import cv2
import torch
import numpy as np
from eval_lab import setup, REPORT, save, write, prepare, predict, run, OLD
from data import Bank
from calibrate import CACHE, SOURCE, splits
from texture_loss import luma


def tile(im, name):
    bgr = (
        np.clip(
            cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)[:, :, ::-1], 0, 255
        )
        .round()
        .astype("uint8")
    )
    tile = cv2.copyMakeBorder(bgr, 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=(35, 24, 14))
    cv2.putText(
        tile,
        name,
        (16, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.67,
        (195, 236, 215),
        1,
        cv2.LINE_AA,
    )
    return tile


def stress(models):
    bank = Bank(CACHE, SOURCE, splits(), dev=True, texture=True)
    rows = []
    for start in [0, 12, 24, 36, 48, 59]:
        x, _, m, d, _, _ = bank.batch(384, 4, dev=True, dev_start=start)
        moved = x.clone()
        moved[:, :12] = moved[:, :12].roll(16, 3)
        dark = d[:, :2].mean(1, keepdim=True)
        mask = (dark - dark.roll(16, 3)).abs() > 0.018
        mask[:, :, :32] = mask[:, :, -32:] = mask[:, :, :, :32] = mask[
            :, :, :, -32:
        ] = False
        mask = mask & (m > 0.5)
        for key, net in models.items():
            a = run(net, x)[0].float().clamp(0, 1)
            b = run(net, moved)[0].float().clamp(0, 1)
            change = (luma(a) - luma(b)).abs()[mask] * 255
            rows.append(
                dict(
                    start=start,
                    model=key,
                    pixels=int(change.numel()),
                    change_mean_dn=change.mean().item(),
                    p95_dn=torch.quantile(change, 0.95).item(),
                )
            )
    write("shift", rows)


def render(path, models, chosen):
    raw = np.memmap(path, mode="r", dtype="uint8", shape=(4, 34, 1920 * 1080 * 2))
    assert path.stat().st_size == raw.size
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1920x1160",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "fast",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(REPORT / "motion.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    rows = []
    for j, start in enumerate([44, 151, 257, 336]):
        for t in range(30):
            f = start + t
            x, gain, one = prepare(raw[j, t : t + 5])
            old, p0, s0 = predict(models["old"], x, gain, one)
            new, p1, s1 = predict(models[chosen], x, gain, one)
            sharp, p2, s2 = predict(models["Sharp"], x, gain, one)
            assert torch.equal(s0, s2)
            assert torch.equal(s0, s1)
            if f in [59, 166, 272, 351]:
                dst = REPORT / "clips" / ("f%03d" % f)
                for k, im in {
                    "raw": one,
                    "old": old,
                    "new": new,
                    "old_post": p0,
                    "new_post": p1,
                    "sharp": sharp,
                    "sharp_post": p2,
                }.items():
                    save(dst / (k + ".png"), im)
                prev = cv2.imread(str(OLD / dst.name / "raw.png"))
                assert np.abs(prev[:, :, ::-1].astype("f") - one).mean() < 0.6
            rows.append(
                dict(
                    frame=f,
                    mean_dn=float(one.mean()),
                    support=float(s0.mean()),
                    sharp_change=float(np.abs(sharp - old).mean()),
                    sharp_finished_change=float(np.abs(p2 - p0).mean()),
                    direct_change=float(np.abs(new - old).mean()),
                    finished_change=float(np.abs(p1 - p0).mean()),
                )
            )
            panel = np.vstack(
                [
                    np.hstack(
                        [
                            tile(one, "Frame %03d    I    Lijing YUYV" % f),
                            tile(p0, "V26.1 Texture Match    +    finish"),
                        ]
                    ),
                    np.hstack(
                        [
                            tile(p1, "V26.2 Lijing " + chosen + "    +    finish"),
                            tile(p2, "V26.2 Lijing Sharp    +    finish"),
                        ]
                    ),
                ]
            )
            process.stdin.write(panel.tobytes())
        print("motion through", f, flush=True)
    process.stdin.close()
    assert process.wait() == 0
    write("motion", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("/tmp/v262l_lab_136.yuyv"))
    with torch.inference_mode():
        nets, key, _ = setup()
        stress(nets)
        render(p.parse_args().raw, nets, key)
