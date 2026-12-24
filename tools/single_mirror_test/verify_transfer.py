"""Check all sample IDs, compare frozen D passes and read out the blinds ROI."""

import csv
import json
import math
import statistics as s
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "video_outputs/single_mirror_test/transfer_20261219"


def read(f):
    return list(csv.DictReader((OUT / f).open()))


stages = read("stages.csv")
assert len(stages) == 96
for sn in ["train", "dev", "compare", "mid", "extreme"]:
    rs = [r for r in stages if r["split"] == sn]
    cols = [
        "ref_y",
        "avg5",
        "fused",
        "base",
        "D",
        "avg5_half",
        "fused_half",
        "base_half",
        "D_half",
        "D_y",
    ]
    print(
        sn,
        len(rs),
        " ".join(f"{j}={s.mean(float(r[j]) for r in rs):.4f}" for j in cols),
    )
    print("D>avg5", sum(float(r["D"]) > float(r["avg5"]) for r in rs))
for g in ("paired", "extreme", "mid"):
    d = read(g + "/metrics.csv")
    assert len(d) == (182 if g == "paired" else 336)
    assert json.load((OUT / g / "weights.json").open()) == json.load(
        (OUT / "extreme/weights.json").open()
    )
    keys = set(
        "raw avg5 D_fused D Sharp one_office one_floor LOL2_1 LOL2_5 LOL1_1 LOL1_5 NoRef_1 NoRef_5".split()
    )
    if g != "paired":
        keys.add("D_unit_gain")
    allid = {(r["view"], r["first"]) for r in d}
    assert len(allid) == (14 if g == "paired" else 24)
    for v, i in allid:
        z = {r["method"]: r for r in d if r["view"] == v and r["first"] == i}
        assert set(z) == keys
        assert all(
            math.isfinite(float(a))
            for r in z.values()
            for a in list(r.values())[4:]
            if a
        )
        if g == "paired" and i == "0":
            continue
        st = next(
            r
            for r in stages
            if r["view"] == v
            and r["first"] == i
            and r["split"] == ("compare" if g == "paired" else g)
        )
        for m in ("avg5", "D_fused", "D"):
            assert (
                abs(float(z[m]["texture"]) - float(st[m.replace("D_fused", "fused")]))
                < 1e-5
            )
    print(g, "OK")
    if g == "paired":
        continue
    for m in sorted(keys):
        r = [t for t in d if t["method"] == m]
        print(
            m,
            "%.4f" % s.mean(float(t["texture"]) for t in r),
            "%.1f" % s.mean(float(t["mean_y"]) for t in r),
            " ".join(
                "%.3f"
                % s.mean(
                    float(t["texture"]) for t in r if t["view"] == "video" + str(i)
                )
                for i in range(4)
            ),
        )


def patch(path):
    rgb = cv2.imread(str(path)).astype("f")
    y = rgb @ np.array([0.114, 0.587, 0.299], dtype="f")
    return (y - cv2.blur(y, (5, 5)))[534:664, 140:208].ravel()


office = OUT / "paired/office_02__pos01_20261212_194653_v0"
gt = patch(office / "gt.png")
rows = []
for i in (0, 30):
    for x in sorted(office.glob(f"*_{i}.png")):
        p = patch(x)
        rows.append(
            dict(
                first=i,
                method=x.stem.rsplit("_", 1)[0],
                lit_corr=np.corrcoef(gt, p)[0, 1],
                relative_std=p.std() / gt.std(),
                aligned_contrast=np.mean(p * (gt - gt.mean())) / gt.var(),
            )
        )
with (OUT / "blinds.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
