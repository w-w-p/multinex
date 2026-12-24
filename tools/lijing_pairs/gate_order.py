"""Check the first-stage order trial against the predeclared tolerances."""

import csv
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "video_outputs/lijing_order_20261221"


def assess(root, guard=False):
    with (root / "per_view.csv").open(encoding="utf-8-sig") as fp:
        data = list(csv.DictReader(fp))

    def get(scene, method):
        rs = [r for r in data if r["scene"] == scene and r["method"] == method]
        assert len(rs) == 12 and len({(r["view"], r["start"]) for r in rs}) == 12
        return rs

    def mean(rs, key):
        return sum(float(r[key]) for r in rs) / len(rs)

    checks = []
    for seed in ("matched", "26221", "26222") if guard else ("26221", "26222"):
        for scene in ("extreme", "mid", "paired"):
            direct = "matched" if seed == "matched" else "control_" + seed
            trial = get(scene, "guard_" + direct if guard else "order_" + seed)
            for reference in (direct,) if guard else (direct, "matched"):
                other = get(scene, reference)
                for a, b in zip(trial, other):
                    assert all(a[k] == b[k] for k in ("view", "start", "valid_pairs"))
                dy = max(
                    abs(float(a["mean_y"]) - float(b["mean_y"]))
                    for a, b in zip(trial, other)
                )
                dc = mean(trial, "corr") - mean(other, "corr")
                df = 100 * (mean(trial, "flat") / mean(other, "flat") - 1)
                do = mean(trial, "inversion_pct") - mean(other, "inversion_pct")
                wd = [
                    float(r["window"]) - float(r["floor"]) for r in trial if r["window"]
                ]
                if scene == "extreme":
                    assert len(wd) == 3
                conditions = {
                    "order": do < 0,
                    "window": all(v > 0 for v in wd),
                    "level": dy <= 3,
                    "detail": dc >= -0.01,
                    "flat": df <= 5,
                }
                checks.append(
                    dict(
                        seed=seed,
                        scene=scene,
                        reference=reference,
                        max_abs_mean_delta=dy,
                        worst_window_corr_delta=min(
                            float(a["corr"]) - float(b["corr"])
                            for a, b in zip(trial, other)
                        ),
                        worst_window_flat_increase_pct=max(
                            100 * (float(a["flat"]) / float(b["flat"]) - 1)
                            for a, b in zip(trial, other)
                        ),
                        corr_delta=dc,
                        flat_pct_change=df,
                        inversion_delta_pp=do,
                        window_gaps=wd,
                        passed=all(conditions.values()),
                        tests=conditions,
                    )
                )
    (root / "gates.json").write_text(json.dumps(checks, indent=2))
    for r in checks:
        print(
            r["seed"],
            r["scene"],
            r["reference"],
            *[
                round(r[k], 4)
                for k in (
                    "max_abs_mean_delta",
                    "corr_delta",
                    "flat_pct_change",
                    "inversion_delta_pp",
                )
            ],
            [k for k, v in r["tests"].items() if not v],
        )


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    assess(root)
    for path in ("guard", "smooth"):
        if (root / path / "per_view.csv").exists():
            print(path, "on matched and the two control checkpoints")
            assess(root / path, guard=True)
