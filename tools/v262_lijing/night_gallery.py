"""Render reference tables and PNG contact sheets without touching original frames."""

from pathlib import Path
import os
import json
import csv
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache

p = Path("video_outputs/lijing_night_20261218")
ff = os.getenv("LAB_FONT", "/tmp/sid262_font.otf")


@lru_cache(10)
def font(size):
    return ImageFont.truetype(ff, size)


@lru_cache(32)
def get(i, k):
    return Image.open(p / "450" / f"video{i}" / (k + ".png")).convert("RGB")


fg = "#f3f6f9"
soft = "#adbdcc"
green = "#65ebc5"
amber = "#ffd085"


def page(w, h, title, sub):
    a = Image.new("RGB", (w, h), "#101920")
    dr = ImageDraw.Draw(a)
    dr.text((22, 10), title, font=font(31), fill=fg)
    dr.text((22, 60), sub, font=font(20), fill=soft)
    return a, dr


def store(a, name):
    a.save(p / (name + ".png"), compress_level=3)
    a.thumbnail((1380, 1070))
    a.save(p / (name + ".jpg"), quality=94, subsampling=0)


overview = [
    ("single", "相机原图"),
    ("D", "V26.2 D  ·  5 帧"),
    ("Sharp", "V26.2 Sharp  ·  5 帧"),
    ("mean320_lit", "320 帧提亮参考"),
]


def show_all():
    a, dr = page(
        2088,
        1350,
        "丽景夜间实拍    /    四路原图与增强效果",
        "按 video0 至 video3 从上往下排列。前三列对应第 5 帧，最右侧为另取 320 帧的静态参考。",
    )
    for j, (key, name) in enumerate(overview):
        x = 16 + 516 * j
        dr.text((x, 103), name, font=font(24), fill=[fg, green, green, amber][j])
        for i in range(4):
            y = 153 + 298 * i
            a.paste(get(i, key).resize((512, 288), Image.Resampling.LANCZOS), (x, y))
            if j == 0:
                dr.rectangle((x, y, x + 88, y + 32), fill="#162a34")
                dr.text((x + 8, y + 2), f"video{i}", font=font(18), fill=fg)
    store(a, "overview")


roi = [
    (0, 1384, 505, "椅背网孔"),
    (1, 441, 352, "数显与接线"),
    (2, 225, 432, "电源标签"),
    (3, 1300, 481, "散热片"),
    (0, 602, 770, "桌面与反光"),
]


def sheets():
    for lit in (False, True):
        suffix = "_lit" if lit else ""
        cols = [
            (k + suffix, label)
            for k, label in [
                ("single", "单帧"),
                ("mean5", "5 帧平均"),
                ("mean64", "64 帧平均"),
                ("mean320", "320 帧平均"),
            ]
        ] + [("D", "V26.2 D"), ("Sharp", "V26.2 Sharp")]
        a, dr = page(
            2030,
            1320,
            "实拍局部    /    1 ∶ 1 像素对比",
            (
                "前四列使用相同的提亮和去偏色方法。"
                if lit
                else "前四列保留相机的原始亮度。"
            )
            + "后两列为五帧模型与标准后处理。320 帧平均只供静态对照。",
        )
        for j, (_, label) in enumerate(cols):
            dr.text(
                (188 + j * 305, 108),
                label,
                font=font(23),
                fill=fg if j < 3 else amber if j == 3 else green,
            )
        for r, (i, x, y, title) in enumerate(roi):
            cy = 158 + 230 * r
            dr.text((18, cy + 66), title, font=font(22), fill=fg)
            dr.text((18, cy + 106), f"video{i}", font=font(19), fill=soft)
            for j, (k, _) in enumerate(cols):
                a.paste(get(i, k).crop((x, y, x + 300, y + 220)), (188 + j * 305, cy))
        store(a, "detail" if lit else "native")
    for i in range(4):
        a, dr = page(
            1952,
            1280,
            f"video{i}    /    固定机位夜间实拍",
            "第一排保留相机原始亮度。第二排为相同提亮和去偏色。第三排为模型输出和独立时段的静态参考。",
        )
        keys = ["single", "mean5", "mean64", "mean320"]
        for r, cols in enumerate(
            [
                keys,
                [k + "_lit" for k in keys],
                ["D", "Sharp", "rolling64_389", "repeat125_lit"],
            ]
        ):
            for j, k in enumerate(cols):
                name = (
                    (
                        ["单帧", "5 帧平均", "64 帧平均", "320 帧平均"][j]
                        + ("  ·  提亮" if r == 1 else "")
                    )
                    if r < 2
                    else [
                        "V26.2 D  ·  5 帧",
                        "V26.2 Sharp  ·  5 帧",
                        "滚动 64 帧  ·  提亮",
                        "另取 125 帧  ·  提亮",
                    ][j]
                )
                x = 16 + 481 * j
                y = 104 + r * 322
                dr.text((x, y), name, font=font(22), fill=[fg, amber, green][r])
                a.paste(
                    get(i, k).resize((476, 268), Image.Resampling.LANCZOS), (x, y + 41)
                )
        a = a.crop((0, 0, a.width, 1082))
        store(a, f"steps{i}")


if __name__ == "__main__":
    show_all()
    sheets()
    with (p / "metrics.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "video",
                "method",
                "start_frame_1based",
                "end_frame_1based",
                "mean_y",
                "hp_corr_to_320",
                "hp_std",
            ]
        )
        for i in range(4):
            d = json.loads((p / "450" / f"video{i}" / "comparison.json").read_text())
            for label, values in d["results"].items():
                w.writerow(
                    [
                        i,
                        label,
                        *d["frames_1based"],
                        values["y"],
                        values["hp_corr"],
                        values["hp_std"],
                    ]
                )
    print("gallery complete")
