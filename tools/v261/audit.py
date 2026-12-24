"""Validate dataset separation, window coverage, selected checkpoints and augmentation counts."""

import hashlib
import json
import csv
from collections import Counter
from prepare_full import ROOT

runs = ROOT / "experiments/v261"
out = ROOT / "video_outputs/v261_lab"


def read(path):
    return json.loads(path.read_text())


def check():
    manifest = read(runs / "manifest.json")
    splits = manifest["split"]
    keys = sum(splits.values(), [])
    assert len(keys) == len(set(keys))
    groups = [{x.rsplit("_v", 1)[0] for x in group} for group in splits.values()]
    assert len(set.union(*groups)) == sum(map(len, groups))
    recordings = [r[k] for r in manifest["items"] for k in ("on", "off") if k in r]
    assert len(set(r["path"] for r in recordings)) == 108
    assert sum(r["frames"] for r in recordings) == 6912
    report = {
        "recordings": len(recordings),
        "frames": manifest["frames"],
        "training_frames_including_aux": (32 * 2 + 4 * 2 + 4) * 64,
    }
    ids = splits["train"] + splits["unpaired"]
    rows = []
    for how in ["best_coverage", "coverage"]:
        transforms = Counter()
        visits = {k: [0] * 60 for k in ids}
        aux = Counter()
        which = {}
        for stage in ["burst", "wide"]:
            cov = read(runs / stage / (how + ".json"))
            assert set(cov["coverage"]) == set(ids)
            transforms.update(cov["aug"])
            aux.update(cov["aux_bright"])
            for k, v in cov["coverage"].items():
                assert v["frames_seen"] == 64 and min(v["per_start"]) > 0
                visits[k] = [a + b for a, b in zip(visits[k], v["per_start"])]
            steps = cov["real_windows"] // 8
            assert steps * 2 == cov["noise_windows"]
            which[stage] = steps
            if how == "best_coverage":
                parity = read(runs / stage / "parity.json")
                assert steps == parity["step"]
        assert min(aux.values()) > 0 and len(aux) == 8
        counts = [n for k in splits["train"] for n in visits[k]]
        report[how] = dict(
            steps=which,
            real_windows=sum(counts),
            distinct_windows=len(counts),
            min_draws=min(counts),
            max_draws=max(counts),
            augmentations=transforms,
            synthetic=sum(aux.values()),
        )
        for key, nums in visits.items():
            rows.append(
                [how, key, "paired" if key in splits["train"] else "noise", *nums]
            )
    with (out / "coverage.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope", "key", "role"] + ["start_%02d" % i for i in range(60)])
        w.writerows(rows)
    with (out / "windows.csv").open() as f:
        windows = list(csv.DictReader(f))
    actual = {(x["key"], int(x["start"])) for x in windows}
    expected = {
        (k, i)
        for split in ["train", "dev", "compare"]
        for k in splits[split]
        for i in range(60)
    }
    assert len(windows) == len(expected) == 2880 and actual == expected
    report["network_windows"] = len(windows)
    report["sha256"] = hashlib.sha256(
        (runs / "wide/burst.onnx").read_bytes()
    ).hexdigest()
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    check()
