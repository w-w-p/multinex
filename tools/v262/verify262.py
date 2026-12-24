"""Audit file integrity, scene separation and reproduction of the previous baselines."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from paths262 import REPORT as out
from paths262 import ROOT as exp
from PIL import Image

base = Path(os.environ.get("SID_ROOT", "/data/wwp/data/SID_Sony_20261216"))
pairs = json.loads((base / "pairs.json").read_text()) + json.loads(
    (base / "pairs_v262.json").read_text()
)
assert len(pairs) == len(set(p["scene"] for p in pairs)) == 96
items = [f for p in pairs for f in [*p["short"], p["gt"]]]
assert len(set(items)) == len(items) == 576 and all((base / f).is_file() for f in items)
assert all(len(p["short"]) == 5 for p in pairs)
test = {p["scene"] for p in pairs if p["split"] == "test"}
assert len(test) == 18
for k in ["A", "B", "C", "C2", "D"]:
    folder = exp / k
    c = json.loads((folder / "config.json").read_text())
    assert hashlib.sha256(Path(c["src"]).read_bytes()).hexdigest() == c["sha256"]
    assert not set(c["train"] + c["dev"]) & test
    assert not set(c["train"]) & set(c["dev"])
    assert json.loads((folder / "done.json").read_text())["seen"] == len(c["train"])
    for name in ["best.pt", "burst.onnx"]:
        assert (folder / name).stat().st_size > 1e6
rows = list(csv.DictReader((out / "scenes.csv").read_text().splitlines()))
models = set(r["model"] for r in rows)
assert len(rows) == 108 and len(models) == 6
for scene in test:
    assert {r["model"] for r in rows if r["scene"] == scene} == models
    for key in models | {"gt", "mean", "input"}:
        with Image.open(out / "full" / scene / (key + ".png")) as im:
            assert im.size == (2128, 1424) and im.mode == "RGB"
            im.verify()
diff = {}
for tag, baseline in [("v261", "v5_40"), ("mx5", "mx5_40")]:
    old = json.loads(
        Path("experiments/sid_study/test_" + baseline + ".json").read_text()
    )
    paired = [
        (r, s)
        for r in rows
        for s in old
        if r["scene"] == s["scene"] and r["model"] == tag
    ]
    assert len(paired) == 10
    diff[tag] = {
        k: max(abs(float(r[k]) - s[k]) for r, s in paired)
        for k in ("psnr", "ssim", "hp_corr")
    }
    print(tag, diff[tag])
    assert (
        diff[tag]["psnr"] < 0.005
        and diff[tag]["hp_corr"] < 0.0005
        and diff[tag]["ssim"] < 0.0005
    )
for r in json.loads((out / "summary.json").read_text()):
    sub = [
        s
        for s in rows
        if s["model"] == r["model"]
        and (s["group"] == r["group"] or r["group"] == "all18")
    ]
    for k in r.keys() - {"group", "model", "n", "near_gt"}:
        assert abs(np.mean([float(s[k]) for s in sub]) - r[k]) < 1e-6
    assert r["near_gt"] == sum(s["near_gt"] == "True" for s in sub)
for n in ["motion", "texture", "stages", "new", "hard", "lights", "orin"]:
    with Image.open(out / (n + ".png")) as im:
        im.verify()
with (out / "pairs.csv").open("w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(
        [
            "scene",
            "split",
            "set",
            "ratio",
            "short1",
            "short2",
            "short3",
            "short4",
            "short5",
            "long",
        ]
    )
    for i, p in enumerate(pairs):
        wr.writerow(
            [
                p["scene"],
                p["split"],
                "original" if i < 56 else "additional",
                p["ratio"],
                *p["short"],
                p["gt"],
            ]
        )
(out / "audit.json").write_text(
    json.dumps(
        {
            "scenes": len(pairs),
            "files": len(items),
            "test": len(test),
            "png": 9 * len(test),
            "max_baseline_diff": diff,
        },
        indent=2,
    )
)
print("96 disjoint scenes, 576 ARWs, 162 PNGs, 7 comparisons and metrics verified.")
