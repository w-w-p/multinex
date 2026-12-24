"""Run both original Multinex models on the full images used by the shadow audit."""

import hashlib
import json
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from . import diagnose_shadow, roi_shadow as roi
else:
    import diagnose_shadow
    import roi_shadow as roi

sys.path.insert(0, str(roi.ROOT / "tools/model_shootout_20261221"))
import run_grand_benchmark as benchmark  # noqa: E402


OUT = roi.OUTPUTS / "mobileie_6ch_audit_20261222/multinex"
MODELS = {
    "lol": ("Multinex_Orig", "Multinex_LOL-v2-real.pth"),
    "noref": ("Multinex_NoRef", "Multinex_dagger_NoRef.pth"),
}


def describe(path):
    return dict(
        path=str(path.relative_to(roi.ROOT)),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def color_metrics(path, bounds):
    rgb = roi.crop(diagnose_shadow.read(path), bounds)
    r, g, b = rgb.mean((0, 1), dtype=np.float64)
    return dict(
        mean_rgb=[r, g, b],
        green_excess_dn=g - 0.5 * (r + b),
        clipped_pct=float(100 * (rgb.max(axis=2) >= 255).mean()),
    )


def compare_crops(report):
    """Keep the unadjusted 8-bit values. Enlarge the smaller crop by exact replication."""
    paths = (("shadow", "MobileIE-6Ch  /  Dec 22"), ("lol", "Multinex  /  LOL-v2-real"))
    canvas = Image.new("RGB", (1574, 747), "#10161b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
    small = ImageFont.truetype("DejaVuSans.ttf", 19)
    for row, (domain, scene, metric) in enumerate(
        [("avm", "ET 000165    1x", "floor"), ("lijing", "Lijing 3    2x", "wall")]
    ):
        src = report["sources"][domain]
        top = (0, 338)[row]
        for col, (key, title) in enumerate(paths):
            path = (
                roi.NEW / "frames" / src["frame"] / "shadow.png"
                if key == "shadow"
                else OUT / key / (domain + ".png")
            )
            with Image.open(path) as im:
                tile = im.crop(tuple(src["bounds"])).convert("RGB")
            if row:
                tile = tile.resize(
                    (2 * tile.width, 2 * tile.height), Image.Resampling.NEAREST
                )
            left = 16 + 779 * col + (763 - tile.width) // 2
            level = report[metric][key]["mean_y"]
            draw.text((left, top + 38), title, font=font, fill="#eff5fa", anchor="lm")
            draw.text(
                (left + tile.width, top + 38),
                f"{scene}    Y {level:.1f}",
                font=small,
                fill="#a8c0d1",
                anchor="rm",
            )
            canvas.paste(tile, (left, top + 73))
    canvas.save(OUT / "comparison.png")


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    specs = {s["id"]: s for s in benchmark.build_all_model_runners(torch.device("cpu"))}
    previous = json.loads((roi.NEW / "roi.json").read_text())
    report = dict(
        protocol=previous["protocol"],
        inference="run_grand_benchmark CPU FP32, full RGB /255, reflect101 to multiple of 32, crop, clip and round to PNG. One frame per camera. No exposure matching.",
        config=describe(roi.ROOT / "Options/Multinex_LOL-v2-real.yaml"),
        weights={},
        sources={},
        color={},
    )
    for domain, name, bounds, frame, _ in diagnose_shadow.examples():
        old = roi.NEW / "frames" / name
        paths = {
            m: old / f"{m}.png" for m in ("input", "stage4", "retrained", "shadow")
        }
        if not np.array_equal(np.rint(frame), diagnose_shadow.read(paths["input"])):
            raise ValueError(f"Input mismatch: {name}")
        report["sources"][domain] = dict(
            frame=name,
            bounds=bounds,
            shape=frame.shape,
            input=describe(paths["input"]),
            sha256_float32=hashlib.sha256(frame.tobytes()).hexdigest(),
        )
        for tag, (model_id, filename) in MODELS.items():
            net, count, infer = specs[model_id]["build_" + domain]()
            path = roi.ROOT / "pretrained_weights" / filename
            state = torch.load(path, map_location="cpu", weights_only=True)
            expected = state.get("params", state)
            if any(
                not torch.equal(t, expected[k]) for k, t in net.state_dict().items()
            ):
                raise ValueError(
                    f"Benchmark uses a different checkpoint for {model_id}"
                )
            report["weights"][tag] = dict(
                model=model_id, params=count, **describe(path)
            )
            prediction = infer(frame)
            if prediction.shape != frame.shape or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid output for {model_id}, {name}")
            paths[tag] = OUT / tag / f"{domain}.png"
            paths[tag].parent.mkdir(exist_ok=True, parents=True)
            Image.fromarray(np.rint(prediction).astype("uint8")).save(paths[tag])
            print(paths[tag], flush=True)
            del net, infer
        channels = {m: roi.channels(path) for m, path in paths.items()}
        report["color"][domain] = {
            m: color_metrics(path, bounds) for m, path in paths.items()
        }
        if domain == "avm":
            report["floor"] = {
                m: roi.floor_metrics(*values) for m, values in channels.items()
            }
        else:
            report["wall"] = roi.wall_metrics(channels)
    for region in ("floor", "wall"):
        for name in ("input", "stage4", "retrained", "shadow"):
            if report[region][name] != previous[region][name]:
                raise ValueError(f"Original ROI protocol changed: {region}/{name}")
    (OUT / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    compare_crops(report)


if __name__ == "__main__":
    main()
