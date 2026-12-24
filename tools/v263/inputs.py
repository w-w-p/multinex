"""Camera transforms are outside the network. The five frames are linear sRGB."""

import torch
from torch.nn import functional as F


def sid_input(raw, wb, ratio, mat):
    n, c, h, w = raw.shape
    sh = raw.reshape(n * 5, 3, h, w)
    pre = raw.reshape(n, 5, 3, h, w) / (wb[:, None] * ratio[:, None])
    sat = (
        ((pre.amin(2, keepdim=True) - 0.94) / 0.04).clamp(0, 1).reshape(n * 5, 1, h, w)
    )
    rgb = F.conv2d(sh, mat)
    rgb = rgb + sat * (rgb.mean(1, keepdim=True) - rgb)
    # Limit extreme outliers at preprocessing; do not clip weak negative color samples.
    scale = 4 / rgb.amax(1, keepdim=True).clamp_min(4)
    return (
        (rgb * scale)
        .clamp_min(-1.5)
        .reshape(n, c, h, w)
        .contiguous(memory_format=torch.channels_last)
    )


def lijing_input(yuyv):
    """Full-range BT.601 YUYV uint8 [5,H,W,2]. Requires Lijing noise fit and training."""
    assert (
        yuyv.dtype == torch.uint8
        and yuyv.ndim == 4
        and yuyv.size(0) == 5
        and yuyv.size(-1) == 2
    )
    _, h, w, _ = yuyv.shape
    assert w % 2 == 0
    pix = yuyv.float()
    y = pix[:, :, :, 0]
    cb = pix[:, :, ::2, 1].repeat_interleave(2, 2) - 128
    cr = pix[:, :, 1::2, 1].repeat_interleave(2, 2) - 128
    rgb = (
        torch.stack(
            (y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb), 1
        ).clamp(0, 255)
        / 255
    )
    return torch.where(
        rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4)
    ).reshape(1, 15, h, w)
