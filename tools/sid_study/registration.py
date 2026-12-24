"""Check alignment with only the five-exposure linear average and reference.
This diagnostic never modifies the original scores or the images.
"""

from pathlib import Path
import csv
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor

DEST = Path("video_outputs/sid_study")


def read(scene, name):
    a = cv2.imread(str(DEST / "full" / scene / (name + ".png")), cv2.IMREAD_GRAYSCALE)
    assert a is not None
    return a.astype(np.float32)


def shift(low, gt, r=16):
    def feature(x):
        return cv2.GaussianBlur(x, (0, 0), 1.6) - cv2.GaussianBlur(x, (0, 0), 6.0)

    f, g = feature(low), feature(gt)
    m = cv2.matchTemplate(f, g[r:-r, r:-r], cv2.TM_CCOEFF_NORMED)
    _, v, _, (i, j) = cv2.minMaxLoc(m)
    return (i - r, j - r, m[r, r], v)


def corr(x, y):
    x = x - x.mean()
    y = y - y.mean()
    return float((x * y).mean() / np.sqrt((x * x).mean() * (y * y).mean()))


def run(scene, models):
    gt = read(scene, "gt")
    avg = read(scene, "avg")
    dx, dy, orig, best = shift(avg, gt)

    def hi(y):
        return y - cv2.blur(y, (5, 5))

    def crop(a, x=0, y=0):
        return a[24 + y : gt.shape[0] - 24 + y, 24 + x : gt.shape[1] - 24 + x]

    t = crop(hi(gt))
    row = dict(scene=scene, dx=dx, dy=dy, raw_band0=orig, raw_band_shift=best)
    for m in models:
        x = hi(read(scene, m))
        row[m + "_corr0"] = corr(crop(x), t)
        row[m + "_aligned"] = corr(crop(x, dx, dy), t)
    return row


def main(models, output):
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as ex:
        rows = list(
            ex.map(
                lambda scene: run(scene, models),
                sorted(d.name for d in (DEST / "full").iterdir() if d.is_dir()),
            )
        )
    with (DEST / output).open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(
            r["scene"], r["dx"], r["dy"], *[round(x, 3) for x in list(r.values())[3:]]
        )


if __name__ == "__main__":
    main(["mx1_40", "mx5_40", "v5_40"], "registration.csv")
