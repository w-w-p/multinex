"""Five-frame linear RGB enhancement. No camera matrix or inherited model in this graph."""

import torch
from torch import nn
from torch.nn import functional as F


def luma(x):
    return x[:, 0:1] * 0.2126 + x[:, 1:2] * 0.7152 + x[:, 2:3] * 0.0722


def up(x, k=2):
    return F.interpolate(x, scale_factor=k, mode="bilinear", align_corners=False)


def deadzone(field):
    # Continuous, exactly zero on [-.15, .15]. Units are full-resolution pixels.
    return (F.relu(field - 0.15) - F.relu(-field - 0.15)) * (1 / 0.85)


def shift(x, flow):
    # Relative offsets avoid subtracting large, quantized FP16 absolute coordinates.
    dx, dy = flow.split(1, 1)
    a = torch.cat([x[:, :, :, :1], x[:, :, :, :-1]], 3)
    b = torch.cat([x[:, :, :, 1:], x[:, :, :, -1:]], 3)
    v = x + F.relu(-dx) * (a - x) + F.relu(dx) * (b - x)
    a = torch.cat([v[:, :, :1], v[:, :, :-1]], 2)
    b = torch.cat([v[:, :, 1:], v[:, :, -1:]], 2)
    return v + F.relu(-dy) * (a - v) + F.relu(dy) * (b - v)


def shoulder(rgb):
    rgb = rgb.clamp_min(0)
    pk = rgb.amax(1, keepdim=True)
    extra = F.relu(pk - 0.9)
    # Compress only the maximum channel, multiplying every channel by the same factor.
    return rgb * ((0.9 + extra / (1 + 10 * extra)) / pk.clamp_min(0.9))


def conv(i, o, k=3, stride=1):
    return nn.Conv2d(i, o, k, stride, padding=k // 2)


class DW(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, groups=c),
            nn.LeakyReLU(0.1),
            conv(c, c, 1),
            nn.LeakyReLU(0.1),
        )

    def forward(self, x):
        return x + self.body(x)


class Low(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Sequential(conv(8, width[0]), nn.LeakyReLU(0.1), DW(width[0]))
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        for i, j in zip(width[:-1], width[1:]):
            self.down.append(
                nn.Sequential(conv(i, j, 3, 2), nn.LeakyReLU(0.1), DW(j), DW(j))
            )
            self.up.insert(0, nn.Sequential(DW(j), conv(j, i, 1)))
        self.head = nn.Sequential(DW(width[0]), conv(width[0], 4))
        nn.init.normal_(self.head[-1].weight, 0, 0.004)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        v = self.stem(x)
        skips = []
        for layer in self.down:
            skips.append(v)
            v = layer(v)
        for layer, skip in zip(self.up, reversed(skips)):
            v = up(layer(v)) + skip
        return self.head(v)


class FiveFrame(nn.Module):
    def __init__(self, a=0.00046850538, b=0.00010525552, small=False):
        super().__init__()
        self.a, self.b = a, b
        self.align = nn.Sequential(
            conv(6, 16), nn.LeakyReLU(0.1), conv(16, 16), nn.LeakyReLU(0.1), conv(16, 3)
        )
        nn.init.normal_(self.align[-1].weight, 0, 0.002)
        with torch.no_grad():
            self.align[-1].bias.copy_(torch.tensor([0.0, 0.0, 1.5]))
        self.low = Low((16, 32, 64, 96) if small else (32, 64, 112, 192))
        c = 8 if small else 16
        self.detail = nn.Sequential(
            conv(4, c), nn.LeakyReLU(0.1), DW(c), DW(c), DW(c), conv(c, 1, 1)
        )
        nn.init.normal_(self.detail[-1].weight, 0, 0.01)
        nn.init.zeros_(self.detail[-1].bias)

    def aggregate(self, x):
        n, _, h, w = x.shape
        # One historical estimate. Reject inconsistent blocks BEFORE mixing with the anchor.
        old = x[:, :12].reshape(n, 4, 3, h, w).mean(1)
        cur = x[:, 12:]
        blocks = F.avg_pool2d(x, 4).reshape(n, 5, 3, h // 4, w // 4)
        lum = (
            blocks[:, :, 0] * 0.2126
            + blocks[:, :, 1] * 0.7152
            + blocks[:, :, 2] * 0.0722
        )
        now = lum[:, 4:]
        sigma = (self.a * now.clamp_min(0) + self.b).sqrt()
        diff = (lum[:, :4] - now) / sigma
        delta = diff.mean(1, keepdim=True)
        mx = diff.abs().amax(1, keepdim=True)
        broad = F.avg_pool2d(delta, 3, 1, 1, count_include_pad=False)
        features = torch.cat(
            [
                delta,
                mx,
                broad,
                now * 2,
                lum[:, :4].mean(1, keepdim=True) * 2,
                sigma * 60,
            ],
            1,
        )
        field = self.align(features.clamp(-12, 12))
        raw_flow = torch.tanh(field[:, :2])
        flow = deadzone(raw_flow)
        if self.training:
            # Straight-through gradient so a zero-initialized flow can leave the dead zone.
            flow = raw_flow + (flow - raw_flow).detach()
        # A saturated gate gives exact unit or zero support, including under FP16.
        learned = ((torch.sigmoid(field[:, 2:]) - 0.04) / 0.92).clamp(0, 1)
        reject = ((mx - 5.5) * 0.4).clamp(0, 1)
        s = learned * (1 - reject)
        s = 1 - F.max_pool2d(1 - s, 3, 1, 1)
        s = up(s, 4)
        # Use an explicitly static and an explicitly moving plateau after interpolation.
        s = ((s - 0.04) / 0.92).clamp(0, 1)
        warped = shift(old, up(flow, 4))
        mixed = cur + (warped - cur) * (0.8 * s)
        return mixed, s, flow, learned

    def forward(self, x):
        fused, s, flow, conf = self.aggregate(x)
        lo = F.avg_pool2d(fused, 2)
        coarse = F.avg_pool2d(lo, 2)
        smooth = up(coarse)
        y2 = luma(lo)
        y4 = luma(smooth)
        support = F.avg_pool2d(s, 2)
        f = torch.cat([lo * 3, smooth * 3, support, (y2 - y4) * 16], 1)
        pred = self.low(f.clamp(-6, 6))
        # Camera-independent display-light anchor. The network learns denoising and color.
        base = smooth.clamp_min(0.0004).sqrt() + pred[:, :3] * 0.25
        gain = torch.sigmoid(pred[:, 3:] + 0.5) * 0.22
        # Retain short-exposure color ratios in bright areas. Roll-off is applied at output.
        w = ((smooth.amax(1, keepdim=True) - 0.7) * 2).clamp(0, 1)
        base = base + w * (smooth.clamp_min(0.0004).sqrt() - base)
        hp = luma(fused) - up(torch.cat([y2, y4], 1))
        z = torch.cat([hp * 18, up(y2), s], 1)
        detail = self.detail(z.clamp(-6, 6))
        detail = detail - up(F.avg_pool2d(detail, 4), 4)
        bg = up(torch.cat([base, gain], 1))
        out = shoulder(bg[:, :3] + bg[:, 3:] * detail)
        if self.training:
            return out, conf, flow, s
        return out
