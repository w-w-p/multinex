"""Visualize the validation perturbation, without selecting patches on model outputs."""

import torch
from eval262 import ROOT, build, devset, forward, sid, weight
from gallery262 import ACC, BG, FG, MUTE, OUT, A, text
from PIL import Image, ImageDraw


@torch.inference_mode()
def run():
    sid.initialize()
    h, w = 204, 296
    a = Image.new("RGB", (40 + 5 * (w + 8), 160 + 6 * (h + 44)), BG)
    d = ImageDraw.Draw(a)
    text(d, 24, 18, "模拟错位    /    保持第 5 帧不动，将前 4 帧向右平移 16 像素", 29)
    text(
        d,
        24,
        64,
        "每个验证场景从三个固定裁块里选 GT 对比度变化最大的区域。比较清晰度与双边、拖尾。",
        19,
        MUTE,
    )
    for i, name in enumerate(
        ["V26.1 错位", "V26.2 A 错位", "V26.2 D 错位", "V26.2 D 静止", "GT 长曝光"]
    ):
        text(d, 24 + i * (w + 8), 108, name, 21, [FG, A, ACC, ACC, FG][i])
    nets = [
        weight("v5", 40),
        build("A", ROOT / "A/best.pt").eval(),
        build("D", ROOT / "D/best.pt").eval(),
    ]
    for j, ((x, g, m), (p, _, _), info) in enumerate(
        zip(devset(False), devset(True), sid.selected("val"))
    ):
        v = sid.Y(g)
        delta = (v - v.roll(16, 3)).abs() * m
        win = delta[:, :, 90:294, 44:340]
        idx = win.mean((1, 2, 3)).argmax().item()
        y = 144 + j * (h + 44)
        text(d, 24, y, f"{info['scene']}    /    验证裁块 {idx + 1}", 17, MUTE)
        frames = []
        for net, original in zip(nets, [x, x, p]):
            pert = original.clone()
            pert[:, :12] = pert[:, :12].roll(16, 3)
            frames.append(forward(net, pert, False))
        frames.extend([forward(nets[-1], p, False), g])
        for i, im in enumerate(frames):
            pixels = (
                im[idx, :, 90:294, 44:340]
                .permute(1, 2, 0)
                .clamp(0, 1)
                .mul(255)
                .round()
                .byte()
                .cpu()
                .numpy()
            )
            a.paste(Image.fromarray(pixels), (24 + i * (w + 8), y + 26))
    text(
        d,
        24,
        a.height - 27,
        "SID  Sony     /     1:1 局部裁块，合成错位仅用于比较对历史帧的敏感性。",
        16,
        MUTE,
    )
    a.save(OUT / "motion.png")


if __name__ == "__main__":
    run()
