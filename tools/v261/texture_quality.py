"""Optional V26.1 HQ detail recovery from the same five YUYV frames, without GT."""

import cv2
import numpy as np
from photometry import ramp
from quality import _directional


def blur(v, k):
    return cv2.blur(v, (k, k))


def gauss(v, s):
    k = 2 * int(np.ceil(3 * s)) + 1
    return cv2.GaussianBlur(v, (k, k), s)


def coherence(a, b, width, noise):
    cross = blur(a * b, width)
    power = blur((a * a + b * b) * 0.5, width)
    return np.clip(cross / (power + noise * noise), 0.0, 1.0)


def recover(raw, base):
    """Apply supported details to HQ and limit contributions near detected motion."""
    if raw.shape != (5, 1080 * 1920 * 2) or raw.dtype != np.uint8:
        raise ValueError(raw.shape)
    if base.shape != (1080, 1920, 3):
        raise ValueError(base.shape)
    y = raw.reshape(5, 1080, 1920, 2)[:, :, :, 0]
    dim = 1.0 - float(ramp((np.median(y[4, ::8, ::8]) - 24.0) / 10.0))
    if dim <= 0.0:
        return base.copy()
    y = y.astype("f")
    a = (y[0] + y[2]) * 0.5
    b = (y[1] + y[3] + y[4]) / 3.0
    z = (2 * a + 3 * b) * 0.2
    # Reject incoherent history, including changes on thin object boundaries.
    motion = np.zeros_like(z)
    for frame in y[:-1]:
        delta = frame - y[4]
        small = ramp((np.abs(blur(delta, 5)) - 7.0) / 5.0)
        wide = ramp((np.abs(blur(delta, 9)) - 3.2) / 3.5)
        motion = np.maximum(motion, np.maximum(small, wide))
    motion = cv2.dilate(motion, np.ones((9, 9), "uint8"))
    valid = dim * (1 - blur(motion, 5)) * (1 - ramp((y[4] - 54.0) / 42.0))
    cur = cv2.cvtColor(base.astype("f"), cv2.COLOR_RGB2GRAY)
    # Derive direction and strength from data only; isotropic speckle receives no boost.
    left = gauss(a, 0.76) - gauss(a, 2.4)
    right = gauss(b, 0.76) - gauss(b, 2.4)
    hi = (left * 2 + right * 3) * 0.2
    lines, weight = _directional(hi)
    match = coherence(left, right, 19, 0.12)
    # Structure tensor suppresses isolated hot pixels and non-directional grain.
    grad_x = cv2.Sobel(hi, -1, 1, 0, scale=0.125)
    grad_y = cv2.Sobel(hi, -1, 0, 1, scale=0.125)
    xx, yy, xy = blur(grad_x**2, 17), blur(grad_y**2, 17), blur(grad_x * grad_y, 17)
    shape = np.hypot(xx - yy, 2 * xy) / (xx + yy + 0.013)
    structure = ramp((shape - 0.25) / 0.40) * ramp((match - 0.07) / 0.35)
    # Measure the gain already delivered by HQ along the supported direction.
    cur_hi = cur - gauss(cur, 2.4)
    line_power = blur(lines * lines, 19)
    existing = blur(cur_hi * lines, 19) / (line_power + 0.02)

    # Keep shadows free of broad, artificial light and dark blobs.
    def medium(v):
        return gauss(v, 2.4) - blur(blur(v, 35), 35)

    u = medium(a)
    v = medium(b)
    mid = (2 * u + 3 * v) * 0.2
    mid_conf = coherence(u, v, 15, 0.19)
    broad = medium(cur)
    low = blur(z, 65)
    smooth = ramp((blur(mid * mid, 21) - 0.04) / 0.34)
    target = mid * np.clip(302.0 / (low + 32.0), 2.0, 7.0)
    # Restrain medium-scale blotches where the independent halves disagree.
    correction = np.clip(target * mid_conf - broad, -11.0, 11.0) * (
        0.52 + 0.26 * smooth
    )
    correction = gauss(correction, 1.5)
    # Suppress unsupported grain and prevent halos at strong edges and bright lights.
    weak = (1.0 - np.maximum(structure, weight)) * (1.0 - ramp((match - 0.12) / 0.42))
    weak = np.maximum(
        weak, (1.0 - ramp((blur(cur_hi**2, 9) - 1.0) / 12.0)) * (1.0 - structure)
    )
    noise = -0.90 * weak * (cur - gauss(cur, 1.58))
    narrow = (
        np.clip(lines * np.clip(16.0 - existing, 0.0, 10.0), -15.0, 15.0) * structure
    )
    change = np.clip(noise + correction + narrow, -22, 22) * valid
    return np.clip(base + change[:, :, None], 0.0, 255.0)


def render_texture(net, raw, prior):
    """Opt-in V26.1 preset. Existing HQ, standalone and core outputs are preserved."""
    from runtime import render

    images, support = render(net, raw, prior)
    images["detail"] = recover(raw, np.rint(images["hq261"]))
    return images, support
