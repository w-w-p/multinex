"""Frozen-checkpoint diagnostics. No optimization or edits to saved models.

Projection is linear in the measured image, so the signed contributions sum to
the reported value. Mean-matched tests use a measured ROI to control brightness
only for analysis. They are neither deployable models nor trained comparisons.
"""

import hashlib
import json
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from . import diagnose_shadow as diag, roi_shadow as roi
else:
    import diagnose_shadow as diag
    import roi_shadow as roi

OUT = diag.ROOT / "video_outputs/mobileie_6ch_audit_20261222"


def spatial_mean(y, k):
    return cv2.blur(y, (k, k), borderType=cv2.BORDER_REFLECT_101)


def projection(signal, target):
    a, b = (z.astype("d") - z.mean(dtype="d") for z in (signal, target))
    template = b / max(b.std(), 1e-12)
    return float(np.mean(a * template))


def floor_band(z):
    return np.stack(
        [
            spatial_mean(a, 9) - spatial_mean(a, 45)
            for x, y in roi.PATCHES
            for a in [z[y : y + 64, x : x + 64]]
        ]
    )


class Probe:
    def __init__(self, domain, box):
        self.domain = domain
        self.bounds = box
        if domain == "lijing":
            ref = roi.wall_means().mean(0)
            self.support = (cv2.dilate(ref, np.ones((13, 13), np.uint8)) < 25)[
                20:-20, 20:-20
            ]
            self.ref = roi.bands(ref)["mid"][20:-20, 20:-20][self.support]

    def crop(self, z):
        return roi.crop(z, self.bounds)

    def band(self, z):
        if self.domain == "avm":
            return floor_band(z)
        return self.crop(roi.bands(z)["mid"])[self.support]

    def signed(self, z, target):
        if self.domain == "avm":
            return float(
                np.mean(
                    [projection(a, b) for a, b in zip(self.band(z), self.band(target))]
                )
            )
        return projection(self.band(z), self.ref)

    def score(self, z):
        q = self.crop(z)
        info = dict(mean=float(q.mean()), black_pct=float(100 * (q <= 20).mean()))
        if self.domain == "avm":
            grain = [
                roi.bands(z[y : y + 64, x : x + 64])["high"].std()
                for x, y in roi.PATCHES
            ]
            info.update(
                floor_blotch=float(self.band(z).std(axis=(1, 2)).mean()),
                grain=float(np.mean(grain)),
                **roi.edge_strength(z),
            )
        else:
            info.update(roi.projection(self.band(z), self.ref))
        return info

    def matched(self, z, goal, by_gain=False):
        # Bisection on the reference crop, with clipping included in the objective.
        q = self.crop(z).astype("d")
        lo, hi = (0.0, 100.0) if by_gain else (-300.0, 300.0)
        for _ in range(30):
            mid = (lo + hi) / 2
            pred = q * mid if by_gain else q + mid
            if pred.clip(0, 255).mean() < goal:
                lo = mid
            else:
                hi = mid
        result = (z * mid if by_gain else z + mid).clip(0, 255)
        report = self.score(result)
        if abs(report["mean"] - goal) > 0.001:
            raise ValueError("Unable to match ROI mean")
        report["gain" if by_gain else "offset"] = mid
        return report


def lowpass_feature(value, k):
    # At H/2, windows of 5 and 23 samples correspond to 10 and 46 input pixels.
    # The average includes only valid samples at the image border.
    return F.avg_pool2d(value, k, 1, k // 2, count_include_pad=False)


def edited_residual(net, x, which):
    def filter_feature(module, args, out):
        return out - lowpass_feature(out, 5) + lowpass_feature(out, 23)

    layer = net.up2_proj if which == "quarter" else net.dec2_act
    handle = layer.register_forward_hook(filter_feature)
    try:
        return diag.MobileIE6Ch.forward_6ch(net, x)[3]
    finally:
        handle.remove()


def single(im, name, weights, probe, goal, crops):
    path = diag.ROOT / weights["path"]
    assert weights["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    net = diag.MobileIE6ChSlim().eval()
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["params"]
    )
    padded = cv2.copyMakeBorder(im, 0, -len(im) % 32, 0, 0, cv2.BORDER_REFLECT_101)
    x = torch.from_numpy(padded / 255).permute(2, 0, 1)[None]
    p, g, b, r = diag.MobileIE6Ch.forward_6ch(net, x)

    def rgb(t):
        return t[0].permute(1, 2, 0).numpy()[: len(im)] * 255

    def lum(t):
        return diag.luma(rgb(t))

    refpng = diag.read(roi.NEW / "frames" / name / (weights["tag"] + ".png"))
    assert np.array_equal(rgb(p).round(), refpng)
    out = lum(p)
    parts = dict(
        product=lum(x * g),
        pedestal=lum(b),
        residual=lum(r),
        clip=out - lum(x * g + b + r),
    )
    signed = {k: probe.signed(z, out) for k, z in parts.items()}
    assert abs(sum(signed.values()) - probe.signed(out, out)) < 0.0002
    y = diag.luma(im)
    stats = dict(
        sha256=weights["sha256"],
        actual=probe.score(out),
        means={k: float(probe.crop(z).mean()) for k, z in parts.items()},
        gain_y=float(probe.crop(diag.luma(rgb(g) / 255)).mean()),
        pedestal_above_49_pct=float(100 * (probe.crop(parts["pedestal"]) >= 49).mean()),
        signed=signed,
    )
    if weights["tag"] == "stage4":
        return stats
    # Clamp only after changing one component. Keep the original gain and other
    # terms fixed even when the feature intervention changes the raw gain logits.
    outputs = dict(
        original=out,
        constant_pedestal=diag.luma(
            (rgb(x * g + r) + probe.crop(rgb(b)).mean((0, 1), dtype="d")).clip(0, 255)
        ),
        without_residual=lum((x * g + b).clamp(0, 1)),
        highpass_residual=diag.luma(
            (rgb(x * g + b + r) - spatial_mean(rgb(r), 9)).clip(0, 255)
        ),
    )
    for branch in ["quarter", "half"]:
        residual = edited_residual(net, x, branch)
        outputs[branch + "_band_removed"] = lum((x * g + b + residual).clamp(0, 1))
    stats["matched"] = {key: probe.matched(a, goal) for key, a in outputs.items()}
    for key in ("original", "highpass_residual"):
        adjusted = outputs[key] + stats["matched"][key]["offset"]
        crops[weights["tag"], key] = (
            probe.crop(adjusted).clip(0, 255).round().astype("uint8")
        )
    if weights["tag"] == "shadow":
        # The gain-only controls have no learned denoising. Reuse the existing
        # low-frequency map to check a coarse gain constraint in isolation.
        controls = {}
        coarse = F.interpolate(
            F.avg_pool2d(g, 32, 32),
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        coarse_y = diag.luma(rgb(coarse) / 255)
        for black in [0, 1, 2, 4]:
            z = np.maximum(y - black, 0)
            controls[str(black)] = dict(
                zero_pct=100 * float((probe.crop(z) == 0).mean()),
                scalar=probe.matched(z, goal, True),
                coarse=probe.matched(z * coarse_y, goal, True),
            )
        stats["gain_controls"] = controls
        scaled = y * controls["0"]["scalar"]["gain"]
        crops["shadow", "gain_only"] = (
            probe.crop(scaled).clip(0, 255).round().astype("uint8")
        )
    return stats


def draw_comparisons(rows):
    """Diagnostic grayscale only. Use exact crops and avoid overlaying labels on data."""
    for filename, views in [
        (
            "matched_luma",
            [("retrained", "original", "Dec 21"), ("shadow", "original", "Dec 22")],
        ),
        (
            "controls",
            [
                ("shadow", "original", "Dec 22"),
                ("shadow", "highpass_residual", "Residual HP 9x9"),
                ("shadow", "gain_only", "Input x scalar"),
            ],
        ),
    ]:
        canvas = Image.new("RGB", (16 + len(views) * 779, 759), "#10161b")
        draw = ImageDraw.Draw(canvas)
        bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
        small = ImageFont.truetype("DejaVuSans.ttf", 20)
        for top, dom, label in [
            (0, "avm", "ET 000165    1x"),
            (336, "lijing", "Lijing 3    2x"),
        ]:
            for col, (tag, kind, title) in enumerate(views):
                tile = Image.fromarray(rows[dom][tag, kind])
                if dom == "lijing":
                    tile = tile.resize(
                        (2 * tile.width, 2 * tile.height), Image.Resampling.NEAREST
                    )
                left = 16 + 779 * col + (763 - tile.width) // 2
                draw.text(
                    (left, top + 36), title, font=bold, fill="#eff5fa", anchor="lm"
                )
                draw.text(
                    (left + tile.width, top + 36),
                    label,
                    font=small,
                    fill="#a8c0d1",
                    anchor="rm",
                )
                canvas.paste(tile, (left, top + 71))
        draw.text(
            (16, 740),
            "Luma test only     /     Matched ROI means     /     No retraining",
            fill="#bed0dc",
            anchor="lm",
            font=small,
        )
        canvas.save(OUT / (filename + ".png"))


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    metrics = json.loads((roi.NEW / "metrics.json").read_text())
    data = json.loads(diag.OUTPUT.read_text())
    results = {
        "method": dict(
            signed="AVM: average signed projection of 13 floor bands on output bands. Lijing: signed projection onto disjoint 128-frame reference excluding lights. Each sum equals blotch SD or aligned contrast in DN.",
            matched="Float Y diagnostic only. Common mean of the latest model ROI after clipping. Change the DC offset, or fit a scalar gain for gain-only controls. No model retrained.",
            interventions="Hold gain and pedestal fixed in residual tests. Quarter removes the 5 minus 23 sample mean band on up2_proj output, half on dec2_act output. Both at H/2. Not a retrained branch deletion.",
            gain_controls="Fit a single gain on the nonnegative input Y after subtracting B DN. Coarse also multiplies by the existing gain field pooled to 1/32 and bilinearly resized. Neither includes learned denoising. Black offsets are hypothetical.",
            highpass="Axis-aligned sinusoid in the interior. Magnitude after subtracting the centered 9 by 9 box mean, relative to the input amplitude.",
        ),
        "box9_response": {
            p: abs(1 - math.sin(9 * math.pi / p) / (9 * math.sin(math.pi / p)))
            for p in (10, 15, 20, 30, 40, 50)
        },
    }
    rows = {}
    for dom, name, bounds, im, _ in diag.examples():
        rows[dom] = {}
        probe = Probe(dom, bounds)
        goal = data[dom]["shadow"]["mean"]["output"]
        report = dict(roi=bounds, target_mean=goal, source=probe.score(diag.luma(im)))
        for tag in ["stage4", "retrained", "shadow"]:
            report[tag] = single(
                im,
                name,
                dict(tag=tag, **metrics["weights"][dom][tag]),
                probe,
                goal,
                rows[dom],
            )
            print(dom, tag, report[tag]["signed"], flush=True)
        results[dom] = report
    draw_comparisons(rows)
    (OUT / "head_audit.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
