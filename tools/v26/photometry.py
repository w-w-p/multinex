"""Shared training / replay photometry for full-range RGB in DN, NumPy + OpenCV only."""

import cv2
import numpy as np


def gain_rgb(img):
    # Use the entire frame, not per-tile auto white balance. Limit influence of lights.
    mid = np.minimum(img[::8, ::8].astype(np.float32), 86.0).mean((0, 1))
    return np.clip(22.0 / np.maximum(mid, 1.0), 0.48, 1.65).astype(np.float32)


def pack(one, history=None, support=None):
    if history is None:
        history = one
        support = np.zeros(one.shape[:2], np.float32)
    if history.shape != one.shape or support.shape != one.shape[:2]:
        raise ValueError("inconsistent spatial dimensions")
    gain = gain_rgb(history)
    x = np.empty((*one.shape[:2], 7), np.float32)
    x[:, :, :3] = history * gain
    x[:, :, 3:6] = one * gain
    x[:, :, 6] = support * 255.0
    return np.pad(
        x, ((0, (-len(x)) % 32), (0, (-x.shape[1]) % 32), (0, 0)), mode="edge"
    )


def ramp(x):
    v = np.clip(x, 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def finish(pred, one, history=None):
    # The dim paired captures have little true colour. For brighter exposures,
    # retain the camera's measured contrast and chroma, especially on moving people.
    p = pred[: one.shape[0], : one.shape[1]].copy()
    source = history if history is not None else one
    y0 = cv2.cvtColor(one, cv2.COLOR_RGB2GRAY)
    y = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    mid = float(np.median(y0[::8, ::8]))
    day = float(ramp((mid - 57.0) / 25.0))
    if day >= 1.0:
        return one.copy()
    bright = float(ramp((mid - 25.0) / 17.0))
    if bright > 0:
        # Limit the influence of an out-of-distribution prediction. The curve is
        # monotonic from black to white. Low-pass only the measured chroma.
        local_y = cv2.GaussianBlur(y, (5, 5), 0.85)
        local_y = 0.55 * local_y + 0.45 * y
        mapped = local_y + 0.52 * local_y * (255.0 - local_y) / (local_y + 42.0)
        c = cv2.GaussianBlur(source - y[:, :, None], (11, 11), 2.0)
        c -= 0.65 * np.clip(c[::8, ::8].mean((0, 1)), -6.0, 6.0)[None, None, :]
        measured = mapped[:, :, None] + c * (1.0 + 45.0 / (local_y + 35.0))[:, :, None]
        a = 0.7 * bright
        p = p * (1.0 - a) + measured * a
    # Contrast on supported lines only. Cap both the local gain and total overshoot.
    py = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
    core = cv2.GaussianBlur(py, (9, 9), 1.45)
    coarse = cv2.blur(core, (17, 17))
    d = core - coarse
    evidence = cv2.blur(y, (3, 3)) - cv2.blur(y, (17, 17))
    accept = ramp((cv2.blur(d * evidence, (7, 7)) - 0.7) / 9.0)
    inc = accept * np.clip(0.53 * (py - core) + 0.43 * d, -8.0, 8.0)
    p += inc[:, :, None]
    # Keep the current frame at light sources, even if they are smaller than the filter.
    light = np.maximum(cv2.GaussianBlur(y0, (13, 13), 2.0), y0 * 0.86)
    a = np.maximum(ramp((light - 106.0) / 96.0), day)[:, :, None]
    return np.clip(p * (1.0 - a) + one * a, 0.0, 255.0)
