"""Audit a real training pair with deterministic examples of the training transform."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageFont, ImageDraw
from data import coordinates, decode
from prepare_full import SOURCE, ROOT, frames, build, source_file


def demo(args):
    key = "pos03_20261212_190259_v0"
    folder = args.cache / key
    if not (folder / "gt64.npy").exists():
        build(key, "train", args.cache, args.source)
    raw = frames(source_file(args.source, key, "off"))
    burst = decode(torch.from_numpy(np.array(raw[27:32, 260:772, 330:586])))
    teacher = torch.from_numpy(
        np.load(folder / "dark64.npy")[260:772, 660:1172]
    ).permute(2, 0, 1)
    gt = torch.from_numpy(np.load(folder / "gt64.npy")[260:772, 660:1172]).permute(
        2, 0, 1
    )
    joined = torch.cat([burst.flatten(0, 1), teacher.float(), gt.float()], dim=0)[None]
    samples = [
        (0, 1, 1, "原比例"),
        (12, 0.82, 1, "旋转 12°   /   0.82 倍"),
        (-10, 1.24, 1, "旋转 −10°   /   1.24 倍"),
        (90, 1, 1, "旋转 90°"),
        (0, 1, -1, "左右翻转"),
    ]
    canvas = Image.new("RGB", (1694, 1244), "#101b24")

    def font(n):
        return ImageFont.truetype(args.font, n)

    pen = ImageDraw.Draw(canvas)

    def label(x, y, s, n, color="#e4eff5"):
        pen.text((x, y), s, font=font(n), fill=color, anchor="lm")

    label(28, 44, "V26.1    /    同一块训练画面的同步几何变换", 32)
    label(
        28,
        93,
        "同一组参数作用于五帧输入、64 帧暗场参考和开灯目标。这里固定变换参数展示效果，训练时随机抽取。",
        20,
        "#a7bac8",
    )
    for j, desc in enumerate(
        [
            "当前暗帧   /   传感器 YUYV 转 RGB",
            "暗场 64 帧平均   /   仅为看清对齐位置，显示亮度乘 4",
            "开灯 64 帧参考   /   已配准至暗帧",
        ]
    ):
        label(28, 178 + 358 * j, desc, 18, "#80ddc9")
    for col, (angle, scale, flip, title) in enumerate(samples):
        x = 28 + col * 329
        label(x, 138, title, 21)
        a = torch.tensor([coordinates(320, 512, angle, scale, flip)])
        grid = F.affine_grid(a, (1, 1, 320, 320), align_corners=False)
        z = F.grid_sample(joined, grid, padding_mode="border", align_corners=False)[0]
        for row, data in enumerate([z[12:15], z[15:18] * 4, z[18:21]]):
            tile = Image.fromarray(
                data.round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
            )
            canvas.paste(tile, (x, 196 + 358 * row))
    canvas.save(args.out / "augmentation.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, default=ROOT / "video_outputs/v261_lab")
    p.add_argument("--font", required=True)
    demo(p.parse_args())
