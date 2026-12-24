"""Lijing-domain V26.2. Input follows runtime.pack5, output follows run_burst."""

import torch
from torch.nn import functional as F
from model262 import V262, box, y


class Lab(V262):
    def __init__(self, calib, compact=False):
        super().__init__("D" if compact else "B")
        # Per-channel 1% dark tail after frame gains, not a physical sensor black level.
        self.register_buffer("tail", torch.tensor(calib["tail"]).reshape(1, 3, 1, 1))
        self.tol = calib["tolerance"]

    def forward(self, x):
        fused, s, _, _ = self.aggregate(x)
        now = x[:, 12:]
        stack = x.reshape(x.size(0), 5, 3, x.size(2), x.size(3))
        mean = stack.mean(1)
        mismatch = box(now - mean, 7).abs().mean(1, keepdim=True)
        motion = F.max_pool2d(((mismatch - self.tol) / self.tol).clamp(0, 1), 5, 1, 2)
        keep = (1 - motion) * s
        guide = fused + keep * (mean - fused)
        noise = (stack - mean[:, None]).abs().mean(2).mean(1, keepdim=True)
        clean = self.core(torch.cat([fused, now, s], 1)).clamp(0, 1)
        low = box(guide, 5)
        hp = (guide - low) / ((low - self.tail).relu() + 0.014)
        lum = y(clean)
        f = torch.cat(
            [
                hp,
                (guide - self.tail) * 6,
                (fused - guide) * 50,
                lum,
                (lum - box(lum, 7)) * 8,
                noise * 50,
                s,
                (y(guide) - box(y(guide), 11)) * 30,
                (lum - box(lum, 15)) * 5,
            ],
            1,
        )
        raw = self.detail.feat(f.clamp(-6, 6))
        delta = 0.08 * raw[:, :1] * torch.sigmoid(raw[:, 1:] + 2)
        delta = delta - box(delta, 11)
        # No SID matrix or additional gamma transform. Highlight protection lives in finish().
        output = (clean + delta).clamp(0, 1)
        return output, fused, s
