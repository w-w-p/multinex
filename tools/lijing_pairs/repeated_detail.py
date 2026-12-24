"""Experimental 5-frame luminance detail. No access to reference frames."""

import cv2
import numpy as np
from brightness_guard import bounds


def add_detail(rgb, frames, *, fast=False):
    """Corrected output and unbalanced input, both full range RGB DN at 540p."""
    if frames.shape != (5, 540, 960, 3) or frames.dtype != np.float32:
        raise ValueError("expected 5 unpadded 960x540 float RGB frames")
    if rgb.shape != frames.shape[1:] or rgb.dtype != np.float32:
        raise ValueError("unexpected model output")

    def band(group):
        x = cv2.cvtColor(group.mean(axis=0), cv2.COLOR_RGB2GRAY)
        return x - cv2.blur(x, (5, 5))

    a, b = band(frames[::2]), band(frames[1::2])

    def local(z):
        return cv2.blur(z, (11, 11))

    # Similar structure must be visible in both interleaved subsets.
    confidence = np.clip(2 * local(a * b) / (local(a * a + b * b) + 1.0), 0, 1)
    same = np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)
    inc = np.clip(0.5 * confidence**2 * same, -6.0, 6.0)
    # Keep the adjustment neutral, bounded even near clipping.
    low, high = bounds(rgb, fast)
    inc = np.clip(inc, -0.5 * low, 0.5 * (255.0 - high))
    return rgb + inc[:, :, None]
