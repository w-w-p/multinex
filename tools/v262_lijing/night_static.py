"""Static-camera baseline and matched-frame evaluation. No future frames for video."""

from night_replay import (
    OUT,
    SRC,
    W,
    H,
    decode,
    save,
    video,
    high,
    stats,
    to_rgb_u8,
    correct,
)
import numpy as np
import torch
import csv
import json
import argparse

# Bare desk or blank shelf. Coordinates are (x, y, width, height) on native images.
FLATS = [
    (390, 823, 335, 120),
    (770, 861, 280, 128),
    (1170, 913, 280, 105),
    (929, 867, 260, 128),
]


def noise(y, i):
    # Delta between equally long, non-overlapping blocks. Remove DC.
    x, t, w, h = FLATS[i]
    z = y[:, t : t + h, x : x + w].astype("f")
    ans = {}
    for k in [1, 5, 64]:
        g = z[: (len(z) // k) * k].reshape(-1, k, h, w).mean(1)
        n = (len(g) // 2) * 2
        s = (g[0:n:2] - g[1:n:2]).std(axis=(1, 2)) / np.sqrt(2.0)
        ans[str(k)] = float(np.median(s))
    return ans


def main(i, gpu):
    folder = OUT / "450" / f"video{i}"
    meta = json.loads((folder / "done.json").read_text())
    raw = np.memmap(
        SRC / meta["take"] / f"video{i}.yuyv",
        dtype="uint8",
        mode="r",
        shape=(450, H, W // 2, 4),
    )
    z = np.load(folder / "sum320_yuyv.npy")
    assert z.max() <= 320 * 255
    yy = torch.from_numpy(z.astype("f")).cuda()[..., ::2].flatten(-2) / 320.0
    target = high(yy)[16:-16, 16:-16]
    cast = torch.tensor(meta["subtract_cast_rgb"], device="cuda")
    out = dict(noise=noise(raw[..., ::2].reshape(450, H, W), i), flat=FLATS[i])
    # 64-frame running mean ramps from 5 to 64. All four methods start at index 4.
    buf = torch.from_numpy(np.array(raw)).cuda()
    acc = buf[:4].sum(0, dtype=torch.float32)
    scores = []
    with video(folder / "rolling64.mp4", gpu) as sink:
        for n in range(4, 450):
            acc.add_(buf[n])
            if n >= 64:
                acc.sub_(buf[n - 64])
            rgb = correct(decode(acc / min(n + 1, 64)), cast)
            if n in [63, 388]:
                save(folder / f"rolling64_{n + 1}.png", rgb)
            sink.write(memoryview(to_rgb_u8(rgb)))
            if n >= 388:
                assert n - 63 >= 325
                raw1 = decode(buf[n])
                avg5 = correct(decode(buf[n - 4 : n + 1].float().mean(0)), cast)
                vals = []
                for v in [raw1, correct(raw1, cast), avg5, rgb]:
                    vals.extend(stats(v, target)[:3])
                scores.append(torch.stack(vals))
    arr = torch.stack(scores).cpu().numpy()
    assert arr.shape == (62, 12) and np.isfinite(arr).all()
    with (folder / "per_frame.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["index0"]) >= 388]
    assert [int(r["index0"]) for r in rows] == list(range(388, 450))
    out["frames_1based"] = [389, 450]
    out["results"] = {}
    for j, k in enumerate(
        ["original", "one_lit", "five_lit", "rolling64", "D", "Sharp"]
    ):
        if j < 4:
            a = arr[:, 3 * j : 3 * j + 3]
        else:
            a = np.array(
                [
                    [float(r[k + "_" + m]) for m in ("Y", "hp_corr", "hp_std")]
                    for r in rows
                ]
            )
        out["results"][k] = dict(zip(["y", "hp_corr", "hp_std"], map(float, a.mean(0))))
    print(i, out, flush=True)
    (folder / "comparison.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, required=True)
    args = p.parse_args()
    torch.cuda.set_device(args.gpu)
    with torch.inference_mode():
        for i in [args.gpu, args.gpu + 2]:
            main(i, args.gpu)
