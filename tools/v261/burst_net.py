"""Native five-RGB-frame joint registration, rejection, fusion and reconstruction."""

import torch
from torch import nn
from torch.nn import functional as F
from network import V26, Residual


def shift_axis(x, d, dim):
    # Piecewise bilinear sampling, bounded to one pixel per axis.
    # Slices avoid normalized-grid rounding at 1080p on FP16 runtimes.
    if dim == 3:
        left = torch.cat((x[:, :, :, :1], x[:, :, :, :-1]), 3)
        right = torch.cat((x[:, :, :, 1:], x[:, :, :, -1:]), 3)
    else:
        left = torch.cat((x[:, :, :1, :], x[:, :, :-1, :]), 2)
        right = torch.cat((x[:, :, 1:, :], x[:, :, -1:, :]), 2)
    return x + F.relu(-d) * (left - x) + F.relu(d) * (right - x)


class BurstNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.align = nn.Sequential(
            nn.Conv2d(9, 20, 3, 1, 1),
            nn.LeakyReLU(0.1),
            Residual(20),
            Residual(20),
            nn.Conv2d(20, 3, 3, 1, 1),
        )
        nn.init.normal_(self.align[-1].weight, 0, 0.002)
        with torch.no_grad():
            self.align[-1].bias.copy_(torch.tensor([0.004, -0.004, 2.4]))
        self.core = V26()

    def aggregate(self, x):
        b, _, h, w = x.shape
        current = x[:, 12:]
        old = x[:, :12].reshape(b * 4, 3, h, w)
        anchor = current[:, None].expand(-1, 4, -1, -1, -1).reshape(b * 4, 3, h, w)
        a = F.avg_pool2d(old, 2)
        c = F.avg_pool2d(anchor, 2)
        features = torch.cat([(a - 0.086) * 8, (c - 0.086) * 8, (a - c) * 40], dim=1)
        field = F.interpolate(
            self.align(features).float(),
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )
        flow = torch.tanh(field[:, :2])
        warped = shift_axis(shift_axis(old, flow[:, 0:1], 3), flow[:, 1:2], 2)
        # Motion larger than the learned alignment range and scene changes fall back locally.
        delta = F.avg_pool2d(warped - anchor, 5, 1, 2, count_include_pad=False)
        diff = delta.abs().mean(1, keepdim=True) * 255.0
        cutoff = F.max_pool2d(((diff - 2.8) / 4.5).clamp(0.0, 1.0), 5, 1, 2)
        confidence = torch.sigmoid(field[:, 2:3]) * (1.0 - cutoff)
        weight = confidence.reshape(b, 4, 1, h, w).sum(1)
        fused = (current + (warped * confidence).reshape(b, 4, 3, h, w).sum(1)) / (
            1.0 + weight
        )
        return fused, weight * 0.25, flow, confidence

    def forward(self, x):
        fused, support, flow, confidence = self.aggregate(x)
        pred = self.core(torch.cat((fused, x[:, 12:], support), 1))
        if self.training:
            return pred, fused, flow, confidence
        return pred, fused, support
