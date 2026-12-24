"""Measure the three additive brightness contributions on two original single frames."""

import argparse
import hashlib
import json

import cv2
import numpy as np
import torch
from PIL import Image

if __package__:
    from .arch_mobileie_6ch import MobileIE6Ch, MobileIE6ChSlim
    from .eval_retrain import DATA, ET, ROOT, decode, read
else:
    from arch_mobileie_6ch import MobileIE6Ch, MobileIE6ChSlim
    from eval_retrain import DATA, ET, ROOT, decode, read


RUN = "mobileie_6ch_shadow_20261222"
OUTPUT = ROOT / "video_outputs" / RUN / "decomposition.json"
BOUNDS = (0, 3, 6, 10, 14, 20, 26, 45, 256)
PERCENTILES = (0, 1, 10, 25, 50, 75, 90, 99, 100)


def examples():
    et = ET / "000165_1796801790726.png"
    yield "avm", et.stem, (127, 440, 890, 705), read(et, Image.Resampling.BOX), None
    path = DATA / "lijing_0lc009b2_validation_20261219/val_20261219_003307_192f/video3.yuyv"
    raw = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 1080, 960, 4)
    if len(raw) < 96:
        raise ValueError(f"Incomplete Lijing capture: {path}")
    # The scoring reference is independent of frame 5. No averaging in the network input.
    ref_y = raw[64:96, :, :, ::2].mean(axis=0, dtype=np.float32).reshape(1080, 1920)
    ref_y = cv2.resize(ref_y, (960, 540), interpolation=cv2.INTER_AREA)
    yield "lijing", "extreme3", (88, 260, 422, 420), decode(raw[5]), ref_y


def luma(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def levels(y):
    values = np.percentile(y, PERCENTILES)
    return dict(mean=float(y.mean(dtype=np.float64)), std=float(y.std(dtype=np.float64)),
                percentiles={str(p): float(v) for p, v in zip(PERCENTILES, values)})


def means(channels, mask=None):
    return {k: float((value if mask is None else value[mask]).mean(dtype=np.float64))
            for k, value in channels.items()}


def bands(channels):
    """Measure signed contrast along the output and independent reference directions."""
    data = np.stack(list(channels.values()), axis=-1)
    low = cv2.GaussianBlur(data, (0, 0), 1)
    results = {}
    for a, b in ((1, 5), (5, 18), (18, 40)):
        smooth = cv2.GaussianBlur(data, (0, 0), b)
        signal = (low - smooth).reshape(-1, len(channels)).astype(np.float64)
        low = smooth
        signal -= signal.mean(axis=0)
        deviation = signal.std(axis=0)
        stats = {"std": dict(zip(channels, deviation.tolist()))}
        for target in ("output", "reference"):
            if target in channels:
                idx = list(channels).index(target)
                projection = signal.T @ signal[:, idx] / (len(signal) * max(deviation[idx], 1e-10))
                stats[f"onto_{target}"] = dict(zip(channels, projection.tolist()))
        results[f"{a}-{b}"] = stats
    return results


def measure(path, x, region, q, ref):
    net = MobileIE6ChSlim().eval()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["params"], strict=True)
    pred, gain, pedestal, residual = MobileIE6Ch.forward_6ch(net, x)
    slim = net(x)
    error = (pred - slim).abs().max().item()
    if not np.isfinite(error) or error > 1e-5:
        raise ValueError(f"{path}: forward_6ch differs from Slim by {error}")

    def y(tensor):
        return luma(tensor[0].permute(1, 2, 0).numpy()[region] * 255)

    # Compute Y(x * gain) on the RGB product; Y(x) * Y(gain) would be incorrect.
    channels = dict(input=q, multiplied=y(x * gain), pedestal=y(pedestal),
                    residual=y(residual), output=y(slim))
    channels["clip_delta"] = channels["output"] - y(x * gain + pedestal + residual)
    if ref is not None:
        channels["reference"] = ref
    gain_y = luma(gain[0].permute(1, 2, 0).numpy()[region])
    summary = {**channels, "gain_y": gain_y}
    bins = {}
    for lo, hi in zip(BOUNDS, BOUNDS[1:]):
        mask = (q >= lo) & (q < hi)
        bins[f"{lo}-{hi}"] = dict(count=int(mask.sum()), pct=float(mask.mean() * 100),
                                  mean=means(summary, mask) if mask.any() else None)
    if sum(v["count"] for v in bins.values()) != q.size:
        raise ValueError("Input bins do not cover every ROI pixel")
    return dict(
        checkpoint=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        max_abs_diff=error, max_abs_diff_dn=255 * error,
        mean=means(summary), std={k: float(v.std(dtype=np.float64)) for k, v in summary.items()},
        output_levels=levels(channels["output"]), bins=bins, bands=bands(channels),
    )


@torch.inference_mode()
def diagnose(baseline=False):
    result = {"protocol": {
        "model": "CPU FP32 Slim on the full image. Reflect101 bottom padding to a multiple of 32.",
        "source": "ET original RGB PNG resized to 960x768 with BOX. Lijing video3 YUYV frame 5 "
                  "(zero-based), full-range BT.601 RGB clipped before area resize to 960x540.",
        "reference": "Only Lijing has a reference: raw Y mean of frames 64-95, for diagnostics only.",
        "units": "BT.601 Y in 0-255 DN before PNG rounding. gain_y is dimensionless. "
                 "output = multiplied + pedestal + residual + clip_delta, with multiplied = Y(x * gain).",
        "regions": "Half-open xyxy. Bins use unrounded input Y, lower bound inclusive, upper exclusive.",
        "bands": "Gaussian sigma pairs in pixels on each ROI. Signed projections are covariance "
                 "divided by the target's standard deviation, in DN. They may include noise.",
        "parity": "Maximum normalized RGB error, forward_6ch vs Slim on all pixels including padding.",
    }}
    for domain, name, box, im, reference in examples():
        left, top, right, bottom = box
        roi = np.s_[top:bottom, left:right]
        y = luma(im)
        q = y[roi]
        ref = None if reference is None else reference[roi]
        padded = cv2.copyMakeBorder(im, 0, -len(im) % 32, 0, 0, cv2.BORDER_REFLECT_101)
        x = torch.from_numpy((padded / 255).transpose(2, 0, 1)).unsqueeze(0)
        folders = {"stage4": f"mobileie_6ch_20261221/{domain}_stage4",
                   "retrained": f"mobileie_6ch_retrain_20261221/{domain}"}
        if not baseline:
            folders["shadow"] = f"{RUN}/{domain}"
        row = dict(name=name, box_xyxy=box, input_roi=levels(q), input_frame=levels(y),
                   reference_roi=levels(ref) if ref is not None else None)
        for tag, folder in folders.items():
            path = ROOT / "experiments" / folder / "best_slim_101k.pth"
            row[tag] = measure(path, x, roi, q, ref)
        result[domain] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true", help="Check only Stage4 and Retrained, without writing")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    report = json.dumps(diagnose(args.baseline), allow_nan=False, indent=2) + "\n"
    if not args.baseline:
        OUTPUT.parent.mkdir(exist_ok=True, parents=True)
        OUTPUT.write_text(report, encoding="utf-8")
    print(report, end="")
