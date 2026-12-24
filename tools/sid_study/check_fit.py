"""Full-frame scores on all 56 scenes, independently recheck the held-out measurements."""

import csv
import json
from statistics import mean
import torch
import study as s
from evaluate import predict, weight


@torch.inference_mode()
def main():
    s.initialize()
    models = {k: weight(k, 40) for k in ("mx1", "mx5", "v5")}
    summary = []
    records = []
    for split in ("train", "val", "test"):
        for row in s.selected(split):
            x, g = s.unpack(s.load(row)[None])
            for tag, net in models.items():
                p = predict(net, tag, x).clamp(0, 1)
                torch.backends.cudnn.allow_tf32 = False
                m = dict(zip(s.KEYS, s.metrics(p, g)[0].tolist()))
                torch.backends.cudnn.allow_tf32 = True
                if split == "test":
                    out = json.loads((s.OUT / f"test_{tag}_40.json").read_text())
                    prev = next(r for r in out if r["scene"] == row["scene"])
                    assert max(abs(prev[k] - m[k]) for k in s.KEYS) < 0.001, (prev, m)
                records.append(
                    dict(
                        split=split,
                        model=tag,
                        scene=row["scene"],
                        near_gt=s.meets(m),
                        **m,
                    )
                )
        for tag in models:
            a = [r for r in records if r["model"] == tag and r["split"] == split]
            values = {k: mean(r[k] for r in a) for k in s.KEYS}
            summary.append(
                dict(
                    split=split,
                    model=tag,
                    images=len(a),
                    pass_count=sum(r["near_gt"] for r in a),
                    **values,
                )
            )
            print(summary[-1], flush=True)
    for key, rows in [("splits", summary), ("all_scenes", records)]:
        with (s.REPORT / (key + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
