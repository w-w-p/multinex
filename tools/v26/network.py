"""V26 Lab. All weights trainable. Input/output at sensor sampling pitch."""

import torch
from torch import nn
from torch.nn import functional as F


def conv(a, b, s=1):
    return nn.Conv2d(a, b, 3, stride=s, padding=1)


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(conv(c, c), nn.LeakyReLU(0.1), conv(c, c))

    def forward(self, x):
        return x + 0.35 * self.body(x)


class V26(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (16, 32, 64, 112, 192, 352)
        self.stem = conv(7, widths[0])
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        for a, b in zip(widths[:-1], widths[1:]):
            self.down.append(
                nn.Sequential(Residual(a), conv(a, b, 2), nn.LeakyReLU(0.1))
            )
            self.up.insert(
                0,
                nn.Sequential(
                    nn.Conv2d(b, a, 1),
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                ),
            )
        self.center = nn.Sequential(*(Residual(widths[-1]) for _ in range(6)))
        self.decode = nn.ModuleList([Residual(a) for a in widths[-2::-1]])
        self.out = conv(widths[0], 3)
        nn.init.normal_(self.out.weight, 0.0, 0.006)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        # The prior is monotonic, without a black-level lift. Learn an unclipped correction.
        a = x[:, :3]
        y = 0.299 * a[:, 0:1] + 0.587 * a[:, 1:2] + 0.114 * a[:, 2:3]
        y = F.avg_pool2d(y, 3, 1, 1, count_include_pad=False)
        base = (5.25 * y) / (1 + 2.48 * y)
        z = self.stem(torch.cat(((x[:, :6] - 0.086) * 8, x[:, 6:] - 0.5), 1))
        skips = []
        for block in self.down:
            skips.append(z)
            z = block(z)
        z = self.center(z)
        for up, dec, s in zip(self.up, self.decode, reversed(skips)):
            z = dec(up(z) + s)
        return base + 0.25 * self.out(z).float()
