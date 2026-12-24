"""Decode and infer. The same RGB gain is applied to all 5 sensor frames."""

import numpy as np
from photometry import gain_rgb, finish
from v25_native1080p_mf import unpack_yuyv_planes, yuv422_planes_to_rgb
from quality import hq


def pack5(raw):
    if raw.shape != (5, 1920 * 1080 * 2) or raw.dtype != np.uint8:
        raise ValueError(
            "Expected five native unpacked YUYV frames in chronological order"
        )

    def rgb(v):
        return yuv422_planes_to_rgb(*unpack_yuyv_planes(v))

    one = rgb(raw[-1])
    gain = gain_rgb(one)
    x = np.empty((1088, 1920, 15), np.float32)
    for i in range(5):
        x[:1080, :, i * 3 : i * 3 + 3] = (one if i == 4 else rgb(raw[i])) * gain
    x[1080:] = x[1079]
    return one, gain, x


def run_burst(runner, raw):
    one, gain, x = pack5(raw)
    if tuple(runner.in_shape) != (1, 15, 1088, 1920):
        raise ValueError(runner.in_shape)
    arrays, _ = runner._exec_raw(x)
    if not all(np.isfinite(y).all() for y in arrays.values()):
        raise ValueError("invalid inference output")
    net = arrays["output"][:1080] * 255.0
    merged = np.clip(arrays["merged"][:1080] * 255.0 / gain, 0.0, 255.0)
    support = np.clip(arrays["support"][:1080, :, 0], 0.0, 1.0)
    enhanced = finish(net, one, merged)
    return one, merged, support, enhanced, np.clip(net, 0.0, 255.0)


def render(runner, raw, prior):
    one, merged, support, enhanced, net = run_burst(runner, raw)
    base = prior.infer_rgb_f32(merged)[0]
    high = hq(one, merged, base, enhanced, support)
    return dict(raw=one, v261net=net, v261=enhanced, hq261=high), support
