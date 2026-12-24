"""Side-by-side reference crops of the ungraded PNGs, including all ten scenes."""

import csv
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2

OUT = Path("video_outputs/sid_study")
DETAILS = {
    "10101": ("告示牌小字与木纹", 1160, 251),
    "10006": ("铁丝网与自行车", 816, 465),
    "10082": ("磨损的路面标线", 830, 812),
    "10105": ("灌木枝叶", 914, 770),
    "10054": ("书本封面", 934, 345),
    "10178": ("机器面板小字", 1315, 382),
    "10217": ("纸箱印字", 1128, 436),
    "10022": ("落叶与桌面", 784, 803),
    "10140": ("电话亭面板", 1110, 990),
    "10162": ("暗处的座椅", 916, 964),
}
TAGS = ["avg", "mx1_40", "mx5_40", "v5_40", "gt"]
TITLES = [
    "五帧平均提亮",
    "Multinex · 单帧",
    "Multinex · 五帧均值",
    "V26.1 · 五帧",
    "GT · 长曝光",
]
ACC = ["#93a6c0", "#e8bd77", "#5acbbb", "#92b8ff", "#e4ebf6"]
BG = "#101824"
WHITE = "#eff4fb"
MUTE = "#b1c1d7"


@lru_cache(None)
def font(px):
    return ImageFont.truetype(os.environ["SID_FONT"], px)


def txt(draw, xy, label, sz=20, fill=WHITE):
    draw.text(xy, label, font=font(sz), fill=fill, anchor="lt")


def read(scene, tag):
    with Image.open(OUT / "full" / scene / (tag + ".png")) as im:
        assert im.size == (2128, 1424)
        return im.convert("RGB")


def files(scene):
    return {key: read(scene, key) for key in TAGS}


def roi(a, x, y, w, h):
    return a.crop((x - w // 2, y - h // 2, x + w // 2, y + h // 2))


def detail(a, b):
    def band(im):
        y = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY).astype(np.float32)
        return (y - cv2.blur(y, (5, 5)))[2:-2, 2:-2]

    p, g = band(a), band(b)
    return np.corrcoef(p.ravel(), g.ravel())[0, 1], p.std() / g.std()


def board(scenes, title, n):
    w, h = 320, 240
    pitch = w + 9
    row = h + 65
    canvas = Image.new("RGB", (pitch * 5 + 47, 134 + row * len(scenes) + 47), BG)
    pen = ImageDraw.Draw(canvas)
    txt(pen, (28, 20), "SID   /   SONY      •      " + title, 28)
    txt(
        pen,
        (28, 64),
        "对照最右列长曝光，观察纹理、边缘和暗部颜色。第一列是提亮后的五帧平均。",
        18,
        MUTE,
    )
    for j, heading in enumerate(TITLES):
        xx = 28 + j * pitch
        txt(pen, (xx, 106), heading, 20, ACC[j])
        pen.line([(xx, 133), (xx + w - 1, 133)], fill=ACC[j], width=2)
    result = []
    for i, scene in enumerate(scenes):
        label, x, y = DETAILS[scene]
        im = {
            tag: Image.open(OUT / "crop" / (scene + "_" + tag + ".png")).convert("RGB")
            for tag in TAGS
        }
        top = 148 + i * row
        txt(pen, (28, top), f"{scene}   /   {label}", 18, WHITE)
        for j, tag in enumerate(TAGS):
            tile = roi(im[tag], 240, 160, w, h)
            canvas.paste(tile, (28 + j * pitch, top + 29))
            corr, scale = detail(tile, roi(im["gt"], 240, 160, w, h))
            result.append(
                dict(
                    scene=scene,
                    label=label,
                    model=tag,
                    left=x - w // 2,
                    top=y - h // 2,
                    width=w,
                    height=h,
                    corr=corr,
                    amplitude=scale,
                )
            )
    txt(
        pen,
        (28, canvas.height - 35),
        "每格 320 × 240，按 1:1 裁取，未锐化。各列取自同一场景，模型均用 40 个场景训练并按验证集选权重。",
        17,
        MUTE,
    )
    canvas.save(OUT / n)
    return result


def outputs(scene):
    f = files(scene)
    title, x, y = DETAILS[scene]
    for tag in TAGS:
        roi(f[tag], x, y, 480, 320).save(OUT / "crop" / (scene + "_" + tag + ".png"))
    pic = Image.new("RGB", (1616, 906), BG)
    pen = ImageDraw.Draw(pic)
    txt(pen, (22, 20), scene + "     " + title, 23)
    txt(
        pen,
        (840, 24),
        "同一画面全图缩略对照     /     相册可查看原比例 PNG",
        16,
        MUTE,
    )
    for i, (name, label) in enumerate(
        [("dark", "短曝光 · 无额外提亮"), *zip(TAGS, TITLES)]
    ):
        im = f.get(name) or read(scene, name)
        u, v = 22 + (i % 3) * 530, 68 + (i // 3) * 415
        txt(pen, (u, v), label, 20, ACC[i - 1] if i else MUTE)
        thumb = im.resize((512, 343), Image.Resampling.LANCZOS)
        pic.paste(thumb, (u, v + 32))
    pic.save(OUT / "scenes" / (scene + ".jpg"), quality=95, subsampling=0)


def main():
    for d in ["crop", "scenes"]:
        (OUT / d).mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(outputs, DETAILS))
    scenes = list(DETAILS)
    rows = board(scenes[:3], "文字、铁丝网和标线", "texture.png")
    rows += board(scenes[3:7], "树叶、书封、面板和纸箱", "texture_more.png")
    rows += board(scenes[7:], "桌面、电话亭和暗部", "texture_night.png")
    with (OUT / "crop_metrics.csv").open("w", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def matched():
    """Unresampled crops for the matched 5-frame comparison only."""
    tags = ["avg", "mx5_40", "v5_40", "gt"]
    sw, sh = 360, 252
    pic = Image.new("RGB", (1520, 1148), BG)
    d = ImageDraw.Draw(pic)
    txt(d, (24, 20), "SID  /  Sony     同样五帧，哪些细节留了下来？", 32)
    txt(
        d,
        (24, 74),
        "每格 360 × 252 像素，按原比例裁取。地面看标线缺口，文字看小字笔画，围栏看网格。",
        20,
        MUTE,
    )
    for k, key in enumerate(tags):
        j = TAGS.index(key)
        txt(d, (24 + 370 * k, 118), TITLES[j], 23, ACC[j])
    for i, scene in enumerate(["10082", "10101", "10006"]):
        label, x, y = DETAILS[scene]
        top = 175 + i * 315
        txt(d, (24, top), scene + "   /   " + label, 19)
        for k, tag in enumerate(tags):
            sample = roi(read(scene, tag), x, y, sw, sh)
            pic.paste(sample, (24 + k * 370, top + 33))
    txt(
        d,
        (24, 1100),
        "两款模型均用 40 个 SID 场景微调。第一列直接平均后按曝光时间提亮，最右列为同场景长曝光。",
        18,
        MUTE,
    )
    pic.save(OUT / "five_frames.png")


if __name__ == "__main__":
    main()
    matched()
