"""V26.1 texture fine-tuning. Dark observations define real detail locations."""

import torch
from torch.nn import functional as F
from train import luma


def box(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def down(x, k):
    return F.avg_pool2d(x, k, k)


def spread(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def reliability(a, b, floor, k):
    """Local coherent energy divided by total power with a small fixed-pattern floor."""
    total = box(a.square() + b.square(), k) * 0.5
    common = box(a * b, k).clamp_min(0)
    return (common / (total + (floor / 255.0) ** 2)).clamp(0, 1)


def teacher(pair, strength=1.0):
    # Pair contains unnormalized-by-gain Y/255 from disjoint temporal sums.
    a, b, synth = pair.split(1, 1)
    both = torch.cat((a, b), 1)
    fine = both - box(both, 5)
    small = down(both, 2)
    medium = small - box(small, 7)
    coarse = down(both, 8)
    band = coarse - box(coarse, 7)
    light = box(coarse.mean(1, keepdim=True), 7)
    gain = (1.0 + 36.0 / 255.0) / (light + 36.0 / 255.0)
    exposure = light * gain

    def target(v, k, floor, boost):
        x, y = v.chunk(2, 1)
        r = reliability(x, y, floor, k)
        local_gain = spread(gain, x.shape[-2:])
        dark = spread((1 - synth[:, :, ::8, ::8]), x.shape[-2:])
        factor = (1 + (boost * strength - 1) * r) * local_gain
        amp = torch.minimum(factor, 0.29 / (0.016 + (x + y).abs() * 0.5))
        # Suppress nonrepeatable residuals. Synthetic positives are exactly known.
        support = (0.10 + 0.90 * r) * dark + (1 - dark)
        goal = (x + y) * 0.5 * support * amp
        return goal, r

    return (
        target(fine, 7, 0.68, 1.95),
        target(medium, 5, 0.38, 1.48),
        target(band, 3, 0.16, 1.08),
        exposure,
    )


def weighted(err, weight):
    return (weight * err).mean() / weight.mean().clamp_min(0.01)


def robust(a, b, w):
    return weighted(torch.sqrt((a - b).square() + (0.40 / 255.0) ** 2), w)


def matched_band(pred, lit, pair, ref, m, k, support, sigma):
    """Estimate a gain only. An isolated lit edge cannot set the dark target."""
    a, b, synth = pair.chunk(3, 1)
    u = a - box(a, k)
    v = b - box(b, k)
    measured = (u + v) * 0.5
    bright = lit - box(lit, k)
    cross = box(measured * bright * m, support).relu()
    energy = box((u.square() + v.square()) * 0.5 * m, support) + (sigma / 255.0) ** 2
    bright_power = box(bright.square() * m, support) + (1.5 / 255.0) ** 2
    similarity = (cross / (energy * bright_power).sqrt()).clamp(0, 1)
    gain = (cross / energy).clamp(0, 16.0)
    expected, r = ref
    # Real detail must be observed in the dark. Cap contrast, taper weak correlations.
    scaled = (measured * gain).clamp(-0.27, 0.27)
    w = similarity.square()
    dark_target = expected * (0.25 + 0.75 * similarity) * (1 - w) + scaled * w
    target = torch.lerp(dark_target, bright, synth)
    return robust(pred - box(pred, k), target, m * (1 + 3 * r + 6 * w))


def texture_terms(output, lit, mask, pair, strength=1.0, matched=False):
    y = luma(output)
    t = luma(lit)
    fine, medium, band, exposure = teacher(pair, strength)
    m = mask
    synth = pair[:, 2:3]
    # Lit pairs supply tone and color here. Matched bands also calibrate contrast.
    valid8 = down(m, 8)

    def coarse(v):
        return box(down(v * m, 8), 7) / box(valid8, 7).clamp_min(0.01)

    low = coarse(y)
    lit_tone = coarse(t)
    synthetic8 = down(synth, 8)
    anchor = robust(low, lit_tone, valid8)
    tone = robust(low, exposure, valid8 * (1 - synthetic8))
    color = robust(down(output - y, 4), down(lit - t, 4), down(m, 4))
    color_hf = robust((output - y) - box(output - y, 5), 0.0, m)
    # Real frames have no correspondence to specular highlights introduced by room lights.
    syn_loss = robust(output, lit, synth * m)

    def level(v, ref, k, mask):
        goal, r = ref
        return robust(v - box(v, k), goal, mask * (1 + 3 * r))

    detail = level(y, fine, 5, m)
    middle = level(down(y, 2), medium, 7, down(m, 2))
    broad = level(down(y, 8), band, 7, valid8)
    if matched:
        detail = matched_band(y, t, pair, fine, m, 5, 11, 0.45)
        middle = matched_band(
            down(y, 2), down(t, 2), down(pair, 2), medium, down(m, 2), 7, 7, 0.25
        )
        fine_dark = (fine[1] < 0.24).float()
        detail = detail + 0.25 * robust(y - box(y, 5), 0.0, m * fine_dark)
        broad = 0.52 * broad + 0.48 * matched_band(
            down(y, 8), down(t, 8), down(pair, 8), band, valid8, 7, 5, 0.12
        )
    return torch.stack((anchor, tone, color, color_hf, syn_loss, detail, middle, broad))


def cost(terms, strong=1.0):
    weights = terms.new_tensor(
        [0.65, 0.48, 0.50, 0.26, 0.20, 1.55 * strong, 1.38 * strong, 1.12]
    )
    return (terms * weights).sum()
