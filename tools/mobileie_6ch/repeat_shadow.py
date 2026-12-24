"""Repeat the extreme3 wall check on 12 independent, single-frame predictions."""

import json

import cv2
import numpy as np
import torch

if __package__:
    from . import eval_shadow, roi_shadow as roi
else:
    import eval_shadow
    import roi_shadow as roi

base = eval_shadow.base


def stats(frames, reference, support):
    inside = np.s_[20:-20, 20:-20]
    ref = {k: v[inside][support] for k, v in roi.bands(reference).items()}
    rows, pixels = [], []
    for patch in frames:
        selected = patch[inside][support]
        pixels.append(selected)
        row = {"mean_y": float(selected.mean())}
        for band, values in roi.bands(patch).items():
            z = values[inside][support]
            scores = roi.projection(z, ref[band])
            row.update({f"{band}_{key}": value for key, value in scores.items()})
        rows.append(row)
    summary = base.average(rows)
    sequence = np.stack(pixels)
    summary["pixel_temporal_std"] = float(sequence.std(axis=0).mean())
    summary["mean_y_temporal_std"] = float(sequence.mean(axis=1).std())
    summary["frame_abs_change"] = float(np.abs(np.diff(sequence, axis=0)).mean())
    for band in ref:
        samples = np.stack([roi.bands(f)[band][inside][support] for f in frames])
        summary[f"{band}_temporal_std"] = float(samples.std(axis=0).mean())
    return summary, rows


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    base.DEVICE = torch.device("cpu")
    old, identity = base.load_pair("lijing")
    nets = {
        "retrained": old["retrained"],
        "shadow": eval_shadow.load_model("lijing", identity),
    }
    saved = json.loads((roi.NEW / "metrics.json").read_text())["weights"]["lijing"]
    if any(identity[k] != saved[k] for k in nets):
        raise ValueError(
            "Lijing checkpoint hash differs from the single-frame comparison"
        )

    ref = roi.wall_means().mean(0)
    support = (cv2.dilate(ref, np.ones((13, 13), np.uint8)) < 25)[20:-20, 20:-20]
    raw = np.memmap(roi.LAB, mode="r", dtype="uint8").reshape(192, 1080, 960, 4)
    x0, y0, x1, y1 = roi.WALL
    patches = {k: [] for k in ("input", *nets)}
    for i in range(12):
        x = base.decode(raw[i])
        for name, seq in patches.items():
            rgb = (
                x
                if name == "input"
                else base.infer_standard(nets[name], x, base.DEVICE)
            )
            if i == 5:
                path = roi.NEW / "frames" / "extreme3" / f"{name}.png"
                if not np.array_equal(np.rint(rgb), base.read(path)):
                    raise ValueError(f"Frame 5 mismatch for {name}")
            seq.append(base.to_y(rgb[y0 - 20 : y1 + 20, x0 - 20 : x1 + 20]))
    summaries, per_frame = {}, {}
    for name, seq in patches.items():
        summaries[name], per_frame[name] = stats(seq, ref, support)
    a, b = summaries["retrained"], summaries["shadow"]
    result = dict(
        protocol=dict(
            file=str(roi.LAB.relative_to(roi.ROOT)),
            frames=list(range(12)),
            inference="Independent CPU FP32 single-frame predictions, 960x540, checked frame 5 against PNGs",
            reference="Raw camera Y mean of frames 64-191. Exclude 13x13 neighborhoods of mean Y >= 25.",
            wall_xyxy=roi.WALL,
            pixels=int(support.sum()),
            detail="Average of per-frame projections on independent reference bands. High = Y minus Gaussian sigma 1.2; mid = Gaussian sigma 1.2 minus sigma 5.",
            temporal="Population standard deviation at each pixel over 12 frames, then spatial mean. Values in float 8-bit units. Temporal change includes scene and ISP variation.",
        ),
        weights={k: identity[k] for k in nets},
        summary=summaries,
        per_frame=per_frame,
        change_pct={key: 100 * (b[key] / a[key] - 1) for key in a},
        mid_contrast_increase_count=sum(
            y["mid_aligned_dn"] > x["mid_aligned_dn"]
            for x, y in zip(per_frame["retrained"], per_frame["shadow"])
        ),
    )
    (roi.NEW / "repeat.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(summaries, result["change_pct"], result["mid_contrast_increase_count"])


if __name__ == "__main__":
    main()
