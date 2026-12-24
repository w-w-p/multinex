"""Offline V26.2 D matched. Freeze the original weight file, choose cumulative changes."""

import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from eval_order import data, initial, get_frames, image, y
from brightness_guard import guard
from repeated_detail import add_detail

STAGES = ("matched", "smooth", "texture", "motion", "fallback")


def filter_past(frames, denoise=False):
    """Reduce old content only when its local brightness strongly disagrees with now."""
    current = frames[-1]
    replacement = cv2.GaussianBlur(current, (5, 5), 1.0) if denoise else current
    base = y(current)
    updated = frames.copy()
    for i in range(4):
        difference = np.abs(cv2.blur(y(frames[i]) - base, (7, 7)))
        strength = np.clip(
            (cv2.dilate(difference, np.ones((5, 5), np.uint8)) - 4.0) / 4.0, 0.0, 1.0
        )
        updated[i] += strength[:, :, None] * (replacement - frames[i])
    return updated


def load_net(device="cuda"):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net, _ = initial()
    return net.eval().to(device=device, memory_format=torch.channels_last)


@torch.inference_mode()
def forward(net, frames):
    gain = data.gain_rgb(frames[-1])
    x = torch.from_numpy(frames * gain / 255.0).to(next(net.parameters()).device)
    x = x.permute(0, 3, 1, 2).reshape(1, 15, 540, 960)
    x = F.pad(x, (0, 0, 0, 4), mode="replicate").contiguous(
        memory_format=torch.channels_last
    )
    rgb, fused, _ = net(x)

    def unpack(t):
        return t[0, :, :540].permute(1, 2, 0).cpu().numpy() * 255.0

    return unpack(rgb.clamp(0, 1)), unpack(fused)


def run(net, frames, stage, *, fast=False):
    if stage not in STAGES:
        raise ValueError(stage)
    source = (
        filter_past(frames, stage == "fallback")
        if stage in ("motion", "fallback")
        else frames
    )
    rgb, fused = forward(net, source)
    if stage == "matched":
        return rgb
    corrected = guard(rgb, fused, fast=fast)
    if stage == "smooth":
        return corrected
    # Keep evidence for repeated detail independent of any synthetic replacement.
    return add_detail(corrected, frames, fast=fast)


def all_stages(net, frames, *, fast=False):
    rgb, fused = forward(net, frames)
    corrected = guard(rgb, fused, fast=fast)
    return {
        "matched": rgb,
        "smooth": corrected,
        "texture": add_detail(corrected, frames, fast=fast),
        "motion": run(net, frames, "motion", fast=fast),
        "fallback": run(net, frames, "fallback", fast=fast),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Replay full-range 1920x1080 YUYV at 960x540"
    )
    parser.add_argument("yuyv", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--start", type=int, default=0, help="first input frame, zero based"
    )
    parser.add_argument(
        "--count", type=int, default=1, help="number of consecutive five-frame windows"
    )
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--fast", action="store_true", help="use OpenCV for RGB extrema only"
    )
    args = parser.parse_args()
    frames = np.memmap(args.yuyv, mode="r", dtype="uint8").reshape(-1, 1080, 960, 4)
    if args.start < 0 or args.count < 1 or args.start + args.count + 4 > len(frames):
        parser.error("requested window exceeds source")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = load_net(args.device)
    args.folder.mkdir(parents=True, exist_ok=False)
    for j in range(args.start, args.start + args.count):
        f = get_frames(frames, j)
        out = (
            all_stages(model, f, fast=args.fast)
            if args.stage == "all"
            else {args.stage: run(model, f, args.stage, fast=args.fast)}
        )
        for tag, output in (("raw", f[-1]), *out.items()):
            image(args.folder / f"{j + 4:06d}_{tag}.png", output)
