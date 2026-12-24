"""Run the new Slim weights on the same single-frame and leave-one-out tests."""

import hashlib
import io
import json

import cv2
import numpy as np
import torch

if __package__:
    from . import eval_retrain as base
else:
    import eval_retrain as base


RUN = base.ROOT / "experiments/mobileie_6ch_shadow_20261222"
OUT = base.ROOT / "video_outputs" / RUN.name


def load_model(domain, identity):
    previous, recorded = base.load_pair(domain)
    for key in previous:
        if recorded[key] != identity[key]:
            raise ValueError(f"{domain}/{key} checkpoint differs from the saved evaluation")
    path = RUN / domain / "best_slim_101k.pth"
    data = path.read_bytes()
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    model = base.MobileIE6ChSlim()
    model.load_state_dict(state["params"], strict=True)
    model = model.eval().to(base.DEVICE)
    changed = sum(int((a != b).sum()) for a, b in
                  zip(previous["retrained"].parameters(), model.parameters()))
    if not changed:
        raise ValueError(f"{domain} shadow weights equal the previous model")
    identity["shadow"] = dict(path=str(path.relative_to(base.ROOT)),
                              sha256=hashlib.sha256(data).hexdigest())
    identity["shadow_changed_vs_retrained"] = changed
    return model


def copy_aligned(name, x):
    src = base.OUT / "frames" / name
    dst = OUT / "frames" / name
    dst.mkdir(parents=True, exist_ok=True)
    for key in ("input", "stage4", "retrained"):
        path = src / f"{key}.png"
        data = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != x.shape:
            raise ValueError(f"Missing or mismatched frame {path}")
        if key == "input" and not np.array_equal(image[:, :, ::-1], np.rint(x)):
            raise ValueError(f"Input pixels changed for {name}")
        (dst / path.name).write_bytes(data)
    return dst / "shadow.png"


def check_reference(name, previous, current):
    # Check floating-point inputs and their scoring references before sharing
    # historical results. Comparing a rounded PNG alone misses sub-DN changes.
    for key, value in current.items():
        if not np.isclose(previous[key], value, rtol=2e-5, atol=2e-5):
            raise ValueError(f"Reference metric changed for {name}/{key}")


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    metrics = json.loads((base.OUT / "metrics.json").read_text(encoding="utf-8"))
    rows, summary = metrics["per_image"], metrics["summary"]
    nets = {d: load_model(d, metrics["weights"][d]) for d in ("avm", "lijing")}
    expected = {(g, n) for g, group in rows.items() if g != "roi" for n in group}
    if len(expected) != 33:
        raise ValueError("Expected 33 original test frames")
    crops = {}
    for group, name, x, gt, mask in base.examples():
        expected.remove((group, name))
        row = rows[group][name]
        check_reference(name, row["input"], base.score(group, x, x, gt, mask))
        dest = copy_aligned(name, x)
        model = nets["lijing" if group in ("lijing", *base.NIGHTS) else "avm"]
        out = base.infer_standard(model, x, base.DEVICE)
        if out.shape != x.shape or not np.isfinite(out).all():
            raise ValueError(f"Invalid output for {name}")
        if not cv2.imwrite(str(dest), np.rint(out[:, :, ::-1]).astype(np.uint8)):
            raise OSError(dest)
        row["shadow"] = base.score(group, x, out, gt, mask)
        if name == "extreme0":
            y = base.to_y(out)
            row["shadow"].update(window_y=float(y[191:304, 302:517].mean()),
                                 floor_y=float(y[360:461, 369:600].mean()))
        for key, roi in base.ROIS.items():
            if name == f"pos05_cam{roi[0]}":
                crops[key] = {"input": base.region(x, roi), "shadow": base.region(out, roi)}
        print(name, flush=True)
    if expected:
        raise ValueError(f"Missing original frames {sorted(expected)}")

    for key, score in base.roi_scores({"shadow": nets["avm"]}, crops).items():
        check_reference(key, rows["roi"][key]["input"], score["input"])
        rows["roi"][key]["shadow"] = score["shadow"]
    for group, items in rows.items():
        shared = [{k: v for k, v in row["shadow"].items() if k not in ("floor_y", "window_y")}
                  for row in items.values()]
        summary[group]["shadow"] = base.average(shared)
    summary["pos05"]["shadow"].update(summary["roi"]["shadow"])
    metrics["protocol"].update(
        shadow_device=str(base.DEVICE),
        baseline_metrics=str((base.OUT / "metrics.json").relative_to(base.ROOT)),
        alignment="Original input PNG pixels, reference metrics and baseline checkpoint hashes verified.",
    )
    (OUT / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
