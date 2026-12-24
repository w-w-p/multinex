"""V26.2 SID model. Compatible external three-output graph, domain-specific input encoding."""

import torch
from burst_net import BurstNet
from network import Residual
from torch import nn
from torch.nn import functional as F


def box(v, k):
    return F.avg_pool2d(v, k, 1, k // 2, count_include_pad=False)


def y(v):
    return v[:, 0:1] * 0.299 + v[:, 1:2] * 0.587 + v[:, 2:3] * 0.114


def encode(x, protect):
    # Keep the ratios of bright short-exposure channels BEFORE clipping the network input.
    if protect:
        frames = x.reshape(x.shape[0], 5, 3, x.shape[2], x.shape[3])
        pk = frames.amax(2, keepdim=True).clamp_min(0.0)
        # Linear below 2; shoulder maps [2,infinity) to [2,4).
        scale = (2 + 2 * (pk - 2).relu() / pk.clamp_min(2)) / pk.clamp_min(2)
        x = (frames * scale).reshape_as(x)
    return (
        (0.07 + 0.22 * x)
        .clamp(0.0001, 1.0)
        .contiguous(memory_format=torch.channels_last)
    )


def highlight(f):
    # Short exposure in calibrated, white-balanced Sony camera space. Preserve colored lights.
    a = ((box(f, 3) - 0.07) / 0.22).clamp_min(0.0)
    r, g, b = a.split(1, 1)
    rgb = torch.cat(
        [
            1.9712268 * r - 0.6789218 * g - 0.2923051 * b,
            -0.2910482 * r + 1.748401 * g - 0.4573529 * b,
            0.0205128 * r - 0.5380369 * g + 1.5175241 * b,
        ],
        1,
    ).clamp_min(0.0)
    pk = rgb.amax(1, keepdim=True)
    w = ((a.amax(1, keepdim=True) - 1.12) / 1.2).clamp(0.0, 1.0)
    # Saturated on all channels even in short frames: color becomes unreliable.
    rgb = (rgb / pk.clamp_min(1.0)).clamp(0.001, 1.0).pow(1 / 2.4)
    # If the sensor is clipped, even white-balanced RGB can turn magenta.
    # The sensor clip mask is acquired before encoding in the host preprocessing.
    return w * w * (3.0 - 2.0 * w), rgb * 0.992


def sensor_safe(raw, wb, ratio):
    # Only for samples at or near full well on ALL channels of the short capture.
    # Use a neutral fallback instead of inventing the hue of a saturated emitter.
    sh = raw.reshape(raw.shape[0], 5, 3, *raw.shape[-2:])
    original = sh / (wb[:, None] * ratio[:, None])
    w = ((original.amin(2, keepdim=True) - 0.94) / 0.04).clamp(0.0, 1.0)
    return (sh + w * (sh.mean(2, keepdim=True) - sh)).reshape_as(raw)


class Detail(nn.Module):
    def __init__(self, c=24):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Conv2d(15, c, 3, padding=1),
            nn.LeakyReLU(0.1),
            Residual(c),
            Residual(c),
            Residual(c),
            nn.Conv2d(c, 2, 3, padding=1),
        )
        nn.init.zeros_(self.feat[-1].weight)
        nn.init.zeros_(self.feat[-1].bias)

    def forward(self, base, fusion, support, guide, noise, adapt):
        clean = base.clamp(0.0, 1.0)
        low = box(guide, 5)
        # Relative deviation keeps dim and well exposed patches in a similar range.
        hp = (guide - low) / ((low - 0.07).relu() + 0.014)
        lum = y(clean)
        h = lum - box(lum, 7)
        features = torch.cat(
            [
                hp,
                (guide - 0.07) * 6,
                (fusion - guide) * 50,
                lum,
                h * 8,
                noise * 50,
                support,
                (y(guide) - box(y(guide), 11)) * 30,
                (lum - box(lum, 15)) * 5,
            ],
            1,
        )
        raw = self.feat(features.clamp(-6, 6)).float()
        correction = 0.08 * raw[:, 0:1]
        if adapt:
            correction = correction * torch.sigmoid(raw[:, 1:2] + 2.0)
        # Remove only local DC from the predicted luminance change.
        return (clean + (correction - box(correction, 11))).clamp(0.0, 1.0)


class V262(BurstNet):
    def __init__(self, stage):
        super().__init__()
        assert stage in "ABCD" and len(stage) == 1
        self.stage = stage
        self.protect = stage != "A"
        self.detail = Detail()
        if stage == "D":
            # Keep the long skip at 1/32, replace the six 352-channel residual blocks.
            bottle = nn.Sequential(
                nn.Conv2d(352, 96, 1),
                nn.LeakyReLU(0.1),
                Residual(96),
                nn.Conv2d(96, 352, 1),
            )
            nn.init.zeros_(bottle[-1].weight)
            nn.init.zeros_(bottle[-1].bias)
            self.core.center = ShortCenter(bottle)

    def forward(self, x):
        fused, s, _, _ = self.aggregate(x)
        now = x[:, 12:]
        frames = x.reshape(x.size(0), 5, 3, x.size(2), x.size(3))
        mean = frames.mean(1)
        # Use unwarped pixels for fine detail when the burst is consistent.
        noise = (frames - mean[:, None]).abs().mean(2).mean(1, keepdim=True)
        if self.protect:
            mismatch = box(now - mean, 7).abs().mean(1, keepdim=True)
            # Local noise tolerance is capped so motion cannot inflate it without bound.
            tol = (0.0025 + 0.54 * box(noise, 7)).clamp(max=0.010)
            change = F.max_pool2d(
                ((mismatch - tol) / (0.004 + tol)).clamp(0.0, 1.0), 5, 1, 2
            )
            keep = (1.0 - change) * (0.45 + 0.55 * s)
            guide = fused + keep * (mean - fused)
        else:
            guide = mean
        base = self.core(torch.cat((fused, now, s), 1))
        out = self.detail(base, fused, s, guide, noise, self.protect)
        if self.protect:
            w, bright = highlight(fused)
            out = out + w * (bright - out)
        return out, fused, s


class ShortCenter(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.bottle = module

    def forward(self, x):
        return x + self.bottle(x)
