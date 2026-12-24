"""Optional luminance-only correction for V26.2 D matched at 960x540.

Input arrays are the clamped output and its accompanying fused RGB, HWC
float32 in 0..255 display units (the fused input can exceed 255).
No reference frames, camera identifiers or target statistics are required.
"""

import cv2
import numpy as np


def bounds(rgb, fast):
    if not fast:
        return rgb.min(2), rgb.max(2)
    r, g, b = cv2.split(rgb)
    return cv2.min(cv2.min(r, g), b), cv2.max(cv2.max(r, g), b)


def guard(rgb, fused, *, smooth=True, fast=False):
    if rgb.shape != (540, 960, 3) or rgb.shape != fused.shape:
        raise ValueError("Use unpadded 960x540 V26.2 D outputs")
    if rgb.dtype != np.float32 or fused.dtype != np.float32:
        raise TypeError("Expected float32 RGB")
    if not (np.isfinite(fused).all() and rgb.min() >= 0 and rgb.max() <= 255):
        raise ValueError("Invalid RGB or fused sample")
    lum = cv2.cvtColor(fused, cv2.COLOR_RGB2GRAY)

    # Mirror count_include_pad=False at the edges. No input from the network padding.
    def box(x):
        return cv2.boxFilter(
            x, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
        )

    lum = box(lum) / box(np.ones_like(lum))
    curve = (5.25 * lum / (1.0 + (2.48 / 255.0) * lum)).clip(0.0, 255.0)
    gap = cv2.GaussianBlur(curve - cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 12.0)
    delta = 0.5 * (gap - gap.mean())

    def headroom(room):
        if not smooth:
            return 0.5 * room
        # Each neighbourhood contributing to a pixel includes that pixel.
        # The mean of minima stays within its headroom and softens the transition.
        k = (15, 15)
        envelope = cv2.blur(cv2.erode(room, np.ones(k, np.uint8)), k)
        return 0.5 * np.minimum(room, envelope)

    # Use the same offset across channels, bounded by local headroom.
    low, high = bounds(rgb, fast)
    delta = np.clip(delta, -headroom(low), headroom(255.0 - high))
    return rgb + delta[:, :, None]
