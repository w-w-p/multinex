"""Deterministic coverage of real 5-frame windows with coupled spatial augmentation."""

import itertools
import math
import random
import numpy as np
import torch
from torch.nn import functional as F
from prepare_full import frames, source_file


def decode(packed):
    """YUYV 4:2:2 -> full-range RGB. Centered chroma interpolation, like OpenCV."""
    x = packed.float()
    y = x[..., ::2].flatten(-2)

    def up(q):
        lo = torch.cat([q[..., :1], q[..., :-1]], -1)
        hi = torch.cat([q[..., 1:], q[..., -1:]], -1)
        return torch.stack([3 * q + lo, 3 * q + hi], -1).flatten(-2) * 0.25 - 128.0

    u = up(x[..., 1])
    v = up(x[..., 3])
    return torch.stack(
        [y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -3
    ).clamp(0.0, 255.0)


def coordinates(size, side, angle, zoom, flip):
    rad = angle * math.pi / 180.0
    c, s = math.cos(rad) * size / (side * zoom), math.sin(rad) * size / (side * zoom)
    return [[flip * c, -s, 0.0], [flip * s, c, 0.0]]


def schedule(count, rng):
    while True:
        ids = list(itertools.product(range(count), range(60)))
        rng.shuffle(ids)
        yield from ids


def reference_blocks(start):
    """Split six 8-frame blocks after excluding both blocks touched by a burst."""
    if not 0 <= start < 60:
        raise ValueError(start)
    first = start // 8
    blocks = [(first + j) % 8 for j in range(2, 8)]
    return blocks[:3], blocks[3:]


def split_luma(buf):
    # Sum integer YUYV luma in blocks before resampling, without decoding chroma.
    # 8 * 255 fits float16 exactly. Never subtract the input out of a rounded mean.
    if buf.shape[0] != 64:
        raise ValueError("need 64 original frames for split supervision")
    blocks = buf[..., ::2].reshape(8, 8, buf.shape[1], -1).sum(1, dtype=torch.float32)
    return blocks.half()


class Bank:
    def __init__(
        self, cache, source, splits, device="cuda", dev=False, seed=261, texture=False
    ):
        self.rng = random.Random(seed)
        self.real = splits["dev" if dev else "train"]
        self.aux = [] if dev else splits["unpaired"]
        self.bright = self.aux + ([] if dev else splits["bright_only"])
        self.device = device
        self.samples = schedule(len(self.real), self.rng)
        self.noise = schedule(len(self.aux), self.rng) if self.aux else None
        self.bright_idx = 0
        self.hits = np.zeros((len(self.real) + len(self.aux), 60), dtype=np.int32)
        self.uses = np.zeros(len(self.bright), dtype=np.int32)
        self.bank = {}
        self.texture = texture
        self.blocks = {}
        for key in self.real + self.bright:

            def read(name):
                return torch.from_numpy(np.load(cache / key / (name + ".npy"))).to(
                    device
                )

            gt = read("gt64").permute(2, 0, 1)
            if key not in self.real + self.aux:
                self.bank[key] = (None, gt, None, None, None)
                continue
            raw = frames(source_file(source, key, "off"))
            if dev and not texture:
                raw = raw[29:34]
            buf = torch.from_numpy(np.array(raw)).to(device)
            if texture and key in self.real:
                self.blocks[key] = split_luma(buf)
            dark = read("dark64").permute(2, 0, 1)
            m = read("mask") if key in self.real else None
            # Whole-frame gain computed from the current frame only.
            rgb = decode(buf[:, ::8])
            gain = (
                22.0 / rgb[:, :, :, ::8].clamp_max(86.0).mean((-2, -1)).clamp_min(1.0)
            ).clamp(0.48, 1.65)
            self.bank[key] = (buf, gt, dark, m, gain)
        self.aug = {
            "native": 0,
            "flip": 0,
            "rotate": 0,
            "scale": 0,
            "motion": 0,
            "occlusion": 0,
            "reverse": 0,
        }

    def batch(self, size, n, extra=0, dev=False, registration=False, dev_start=29):
        rng = self.rng
        b = n + extra
        side = size if dev else 2 * math.ceil(size * 0.80)
        xs, targets, means, ms, gains, theta = [], [], [], [], [], []
        for i in range(b):
            if dev:
                idx, t = i % len(self.real), dev_start if self.texture else 0
            elif i < n:
                idx, t = next(self.samples)
            else:
                j, t = next(self.noise)
                idx = len(self.real) + j
            key = (self.real + self.aux)[idx]
            self.hits[idx, t] += 1
            raw, gt, dark, mask, gain = self.bank[key]
            y = rng.randrange(1081 - side)
            x = rng.randrange(0, 1921 - side, 2)
            if i >= n:
                source_idx = self.bright_idx % len(self.bright)
                self.uses[source_idx] += 1
                self.bright_idx += 1
                gt = self.bank[self.bright[source_idx]][1]
            clip = raw[t : t + 5, y : y + side, x // 2 : (x + side) // 2]
            reverse = not dev and rng.random() < 0.35
            self.aug["reverse"] += int(reverse)
            xs.append(clip.flip(0) if reverse else clip)
            targets.append(gt[:, y : y + side, x : x + side])
            if self.texture and i < n:
                blocks = self.blocks[key][:, y : y + side, x : x + side]
                a, b2 = reference_blocks(t)

                def group(ids):
                    return (
                        blocks[ids[0]].float() + blocks[ids[1]] + blocks[ids[2]]
                    ) / 24

                pair = torch.stack((group(a), group(b2)))
                means.append(torch.cat([pair, torch.zeros_like(pair[:1])]))
            else:
                means.append(dark[:, y : y + side, x : x + side])
            ms.append(
                mask[y : y + side, x : x + side]
                if mask is not None
                else torch.full(
                    (side, side), 255, dtype=torch.uint8, device=self.device
                )
            )
            gains.append(gain[t if reverse else t + 4])
            flip = -1 if not dev and rng.random() < 0.5 else 1
            angle, zoom = 0.0, 1.0
            if not dev and rng.random() < 0.63:
                angle = rng.uniform(-14.0, 14.0) + rng.choice([0, 0, 0, 90, -90, 180])
                zoom = rng.uniform(0.80, 1.28)
            self.aug["flip"] += int(flip < 0)
            self.aug["native"] += int(angle == 0.0)
            self.aug["rotate"] += int(angle != 0.0)
            self.aug["scale"] += int(zoom != 1.0)
            theta.append(coordinates(size, side, angle, zoom, flip))
        rgb = decode(torch.stack(xs))
        gt = torch.stack(targets).float()
        dark = torch.stack(means).float()
        m = torch.stack(ms).float()[:, None]
        # A single grid per sample transforms every timestamp, target, mask and dark teacher.
        if not dev:
            affine = torch.tensor(theta, device=self.device)
            grid = F.affine_grid(affine, (b, 1, size, size), align_corners=False)
            joined = torch.cat([rgb.flatten(1, 2), gt, dark], 1)
            aligned = F.grid_sample(
                joined,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            m = F.grid_sample(
                m, grid, mode="nearest", padding_mode="zeros", align_corners=False
            )
            rgb, gt, dark = aligned.split([15, 3, 3], 1)
            rgb = rgb.reshape(b, 5, 3, size, size)
        gain = torch.stack(gains)[:, :, None, None]
        if not dev:
            gain = gain * torch.empty(b, 1, 1, 1, device=self.device).uniform_(
                0.93, 1.07
            )
            gain = gain * torch.empty(b, 3, 1, 1, device=self.device).uniform_(
                0.987, 1.013
            )
        burst = rgb * gain[:, None]
        target = dark * gain
        if self.texture:
            # Teachers use native luma, independent of input white balance and jitter.
            target[:n] = dark[:n]
        if extra:
            # Pos09 was shifted between lights on/off. Use its measured temporal residual only.
            # Bright targets are drawn separately, with no correspondence assumed.
            noise = rgb[n:] - dark[n:, None]
            tone = gt[n:] * torch.empty(extra, 1, 1, 1, device=self.device).uniform_(
                0.215, 0.415
            )
            target[n:] = tone
            if self.texture:
                mono = 0.299 * tone[:, :1] + 0.587 * tone[:, 1:2] + 0.114 * tone[:, 2:3]
                target[n:] = torch.cat([mono, mono, torch.ones_like(mono) * 255], 1)
            burst[n:] = tone[:, None] + noise * torch.empty(
                extra, 1, 1, 1, 1, device=self.device
            ).uniform_(0.38, 0.83)
        offsets = torch.zeros(b, 4, 2, device=self.device)
        visible = torch.ones(b, 4, 1, size, size, device=self.device)
        if not dev:
            # Perturb history only after joint augmentation, keeping current and GT registered.
            plan = []
            for i in range(b):
                if registration:
                    moving = rng.random() < 0.75
                    self.aug["motion"] += int(moving)
                    if not moving:
                        plan.append([[0.0, 0.0]] * 4)
                    elif rng.random() < 0.7:
                        directions = [[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0]]
                        rng.shuffle(directions)
                        plan.append(directions)
                    else:
                        plan.append(
                            [
                                [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]
                                for _ in range(4)
                            ]
                        )
                    continue
                moving = rng.random() < 0.32
                self.aug["motion"] += int(moving)
                vx, vy = (
                    (rng.uniform(-0.23, 0.23), rng.uniform(-0.23, 0.23))
                    if moving
                    else (0.0, 0.0)
                )
                plan.append([[vx * j, vy * j] for j in (4, 3, 2, 1)])
            offsets = torch.tensor(plan, device=self.device)
            base = torch.eye(2, 3, device=self.device).repeat(b * 4, 1, 1)
            base[:, :, 2] = -offsets.reshape(-1, 2) * 2.0 / size
            hist = burst[:, :4].reshape(-1, 3, size, size)
            grid = F.affine_grid(base, hist.shape, align_corners=False)
            warped = F.grid_sample(
                hist, grid, padding_mode="border", align_corners=False
            )
            burst[:, :4] = warped.reshape(b, 4, 3, size, size)
            # Simulate an object leaving the field or a mismatched patch from another view.
            for i in range(b):
                if rng.random() < 0.36:
                    self.aug["occlusion"] += 1
                    h, w = (
                        rng.randint(size // 7, size // 2),
                        rng.randint(size // 7, size // 2),
                    )
                    y, x = rng.randrange(size - h), rng.randrange(size - w)
                    count = rng.randint(1, 4)
                    burst[i, :count, :, y : y + h, x : x + w] = burst[
                        (i + 1) % b, -1, :, y : y + h, x : x + w
                    ]
                    visible[i, :count, :, y : y + h, x : x + w] = 0.0
        return (
            burst.flatten(1, 2).clamp(0, 255) / 255.0,
            gt / 255.0,
            (m > 127).float(),
            target / 255.0,
            offsets,
            visible,
        )

    def report(self):
        ids = self.real + self.aux
        rows = {}
        for k, h in zip(ids, self.hits):
            refs = np.convolve(h, np.ones(5, dtype=np.int32))
            rows[k] = dict(
                per_start=h.tolist(),
                min_frame_refs=int(refs.min()),
                frames_seen=int(np.count_nonzero(refs)),
            )
        return dict(
            real_windows=int(self.hits[: len(self.real)].sum()),
            noise_windows=int(self.hits[len(self.real) :].sum()),
            coverage=rows,
            aug=self.aug,
            aux_bright=dict(zip(self.bright, self.uses.tolist())),
        )
