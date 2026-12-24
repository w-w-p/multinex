"""Optional two-model quality preset. Uses camera evidence only, never a target or ROI."""

import cv2
import numpy as np
from photometry import ramp


def _luma(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _directional(band):
    # Test for locally repeating / collinear responses across several orientations.
    # Select a direction over a neighbourhood, never the largest per-pixel residual.
    k = 19
    energy = cv2.blur(band * band, (k, k))
    peak = np.zeros_like(energy)
    signal = np.zeros_like(energy)
    for angle in np.arange(0.0, np.pi, np.pi / 12):
        kernel = np.zeros((11, 11), np.float32)
        for step in range(-5, 6):
            x, y = 5.0 + np.cos(angle) * step, 5.0 + np.sin(angle) * step
            i, j = int(x), int(y)
            for u in range(i, min(i + 2, 11)):
                for v in range(j, min(j + 2, 11)):
                    kernel[v, u] += (
                        (1.0 - abs(u - x)) * (1.0 - abs(v - y)) * (6.0 - abs(step))
                    )
        filt = cv2.filter2D(band, -1, kernel / kernel.sum())
        power = cv2.blur(filt * filt, (k, k))
        signal = np.where(power > peak, filt, signal)
        peak = np.maximum(peak, power)
    reliability = ramp((peak / (energy + 0.04) - 0.39) / 0.32) * ramp(
        (peak - 0.14) / 0.52
    )
    return signal, cv2.blur(reliability, (5, 5))


def hq(one, source, prior, enhanced, support):
    # The native standalone model is sufficient at higher light levels.
    dim = 1.0 - float(ramp((np.median(_luma(one)[::8, ::8]) - 24.0) / 10.0))
    if dim < 0.001:
        return enhanced.copy()
    y = _luma(source)
    current = _luma(enhanced)
    previous = _luma(prior)
    # Restrict the V25 contribution to slowly varying luminance. Keep V26 chroma.
    delta = cv2.GaussianBlur(previous - current, (25, 25), 4.5)
    slow = 0.69 * np.clip(delta, -60.0, 60.0)
    # Recover narrow lines only when the input provides coherent evidence.
    band = cv2.GaussianBlur(y, (7, 7), 0.86) - cv2.GaussianBlur(y, (17, 17), 2.4)
    lines, weight = _directional(band)
    detail = current - cv2.GaussianBlur(current, (17, 17), 2.4)
    amount = weight * cv2.blur(ramp((support - 0.20) / 0.48), (5, 5))
    missing = lines * np.clip(8.5 - np.abs(detail) / (np.abs(lines) + 0.25), 0.0, 8.5)
    inc = np.clip(missing, -14.0, 14.0) * amount
    guard = 1.0 - ramp((_luma(one) - 75.0) / 70.0)
    return np.clip(enhanced + (dim * guard * (slow + inc))[:, :, None], 0.0, 255.0)
