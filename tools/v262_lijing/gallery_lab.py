"""Unretouched native crop boards and offline side-by-side comparison."""

from pathlib import Path
from functools import lru_cache
import os
import json
import csv
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "video_outputs/v262_lijing"
FULL = OUT / "full"
names = sorted(p.name for p in FULL.glob("*_v?") if p.is_dir())
labels = {
    "raw": "关灯单帧",
    "mean": "五帧均值",
    "old": "V26.1 纹理版",
    "A1": "A1 从零学细节",
    "A2": "A2 迁移细节",
    "B": "V26.2 B",
    "Sharp": "V26.2 加强纹理",
    "D": "V26.2 D",
    "D2": "V26.2 D2 轻量",
    "old_post": "V26.1 加后处理",
    "B_post": "B 加后处理",
    "D_post": "D 加后处理",
    "previousHQ": "旧 HQ 加纹理补偿",
    "gt": "开灯参考",
    "new": "V26.2 B",
    "new_post": "B 加后处理",
}


@lru_cache(None)
def font(n):
    return ImageFont.truetype(os.environ["LAB_FONT"], n)


def sheet(name, title, note, rows, tags, w, h, motion=False):
    a = Image.new(
        "RGB", (42 + (w + 7) * len(tags), 149 + (h + 45) * len(rows)), "#101923"
    )
    d = ImageDraw.Draw(a)

    def txt(x, y, msg, size, col="#e9f2ff"):
        d.text((x, y), msg, font=font(size), fill=col, anchor="lt")

    txt(24, 19, title, 30)
    txt(24, 64, note, 18, "#b1c5d9")
    for i, t in enumerate(tags):
        txt(
            24 + i * (w + 7),
            107,
            labels[t],
            21,
            {
                "B": "#72e2ce",
                "B_post": "#72e2ce",
                "new": "#72e2ce",
                "new_post": "#72e2ce",
                "Sharp": "#ffcf87",
            }.get(t, "#e9f2ff"),
        )
    for j, (n, label, origin) in enumerate(rows):
        k = n if motion else names[n]
        folder = (OUT / "clips" if motion else FULL) / k
        top = 143 + j * (h + 45)
        for i, t in enumerate(tags):
            with Image.open(folder / (t + ".png")) as im:
                assert im.size == (1920, 1080)
                if origin is None:
                    tile = im.resize((w, h), Image.Resampling.LANCZOS)
                else:
                    x, y = origin
                    assert 0 <= x <= 1920 - w and 0 <= y <= 1080 - h
                    tile = im.crop((x, y, x + w, y + h))
                a.paste(tile, (24 + i * (w + 7), top))
        txt(24, top + h + 9, label, 17, "#b1c5d9")
    a.save(OUT / (name + ".png"))


def viewer():
    template = (ROOT / "tools/v262/viewer.html").read_text()
    meta = {key: [f"{i + 1:02} 路", 960, 540] for i, key in enumerate(names)}
    for i, x, y in [(0, 184, 605), (5, 1160, 828), (10, 923, 825)]:
        meta[names[i]][1:] = [x, y]
    tags = {
        k: v for k, v in labels.items() if k not in ("new", "new_post", "sharp_post")
    }
    values = {key: {} for key in names}
    for r in csv.DictReader((OUT / "per_view.csv").read_text().splitlines()):
        values[r["view"]][r["model"]] = [
            float(r[k]) for k in ("psnr", "ssim", "dark_hp")
        ]
    data = json.dumps(dict(scenes=meta, tags=tags, table=values), ensure_ascii=False)
    start = template.index("<nav")
    end = template.index("</nav>") + 6
    template = (
        template[:start]
        + """<nav class="links"><a href="detail.png">细节</a><a href="overview.png">全景</a><a href="post.png">后处理</a><a href="motion.png">走动</a><a href="motion.mp4">视频</a></nav>"""
        + template[end:]
    )
    for a, b in [
        ("SID Sony", "丽景 ISX031"),
        ("SID 五帧对照", "丽景实验室对比"),
        ("2128", "1920"),
        ("1424", "1080"),
        ("value='10101'", "value='" + names[0] + "'"),
        ("value='v261'", "value='old'"),
        ("value='D'", "value='B'"),
        (
            "灯箱区域的长曝光存在饱和偏色。",
            "细纹分数参考其它关灯帧，PSNR 和 SSIM 参考开灯画面。",
        ),
        (
            "每个像素来自一个 RGGB 单元。输入为第 5 张短曝光直接显色预览。",
            "单帧为第 5 张 YUYV 解码图。五帧共用该帧的增益。",
        ),
        ("/*DATA*/null", data),
    ]:
        template = template.replace(a, b)
    (OUT / "index.html").write_text(template)
    rows = [
        "# 丽景实验室原图",
        "",
        "每张均为 1920×1080 原始尺寸。",
        "",
        "|机位|" + "|".join(tags.values()) + "|",
        "|---|" + "---|" * len(tags),
    ]
    for i, key in enumerate(names):
        for tag in tags:
            with Image.open(FULL / key / (tag + ".png")) as im:
                assert im.size == (1920, 1080)
                im.verify()
        rows.append(
            f"|{i + 1:02} {key}|"
            + "|".join(f"[{tag}](full/{key}/{tag}.png)" for tag in tags)
            + "|"
        )
    (OUT / "images.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    assert (
        len(names) == 12
        and json.loads((OUT / "selection.json").read_text())["chosen"] == "B"
    )
    positions = [
        (0, "01    百叶窗与椅背网孔", (65, 472)),
        (5, "06    地面中央，观察平坦区域的斑块", (730, 735)),
        (5, "06    地面接缝", (1110, 708)),
        (10, "11    散热片与线缆", (760, 707)),
    ]
    cols = ["old", "B", "Sharp", "D2", "gt"]
    sheet(
        "detail",
        "丽景实验室   /   同一组五帧输入，比较网络直出",
        "5090  ·  原尺寸裁块，未叠加锐化和 HQ 补偿。开灯后的反光和阴影有变化。",
        positions,
        cols,
        384,
        232,
    )
    sheet(
        "overview",
        "关灯单帧、模型输出和开灯参考",
        "同一机位的 1080P 全景等比例缩小。原始单帧没有经过五帧平均。",
        [
            (i, desc, None)
            for i, desc in [
                (0, "01    办公室"),
                (5, "06    地面"),
                (10, "11    设备台"),
            ]
        ],
        ["raw", "old", "B", "gt"],
        480,
        270,
    )
    sheet(
        "init",
        "只换细节分支的起点，效果有什么不同",
        "A1 和 A2 都从丽景主干出发，各训练 2500 步后按同一验证集选点。",
        positions,
        ["old", "A1", "A2", "B", "gt"],
        384,
        232,
    )
    sheet(
        "post",
        "后处理对照   /   旧 HQ 另外使用辅助引擎与纹理补偿",
        "旧 HQ 一列取自上一轮 Orin 存档，其余增强列均由 5090 按相同五帧回放。",
        positions,
        ["old_post", "B", "B_post", "previousHQ", "gt"],
        384,
        232,
    )
    motions = [
        ("f059", "059    手电筒斜照", (766, 55)),
        ("f166", "166    暗处", (662, 126)),
        ("f272", "272    近距离强光", (1080, 16)),
        ("f351", "351    背身走动", (632, 155)),
    ]
    labels["raw"] = "相机单帧"
    labels["sharp_post"] = "加强纹理版加后处理"
    sheet(
        "motion",
        "走动和手电筒   /   相同的原始录像，逐帧回放",
        "Orin 采集，5090 上推理。取原尺寸局部，三版均使用同一套亮场保护。无同步开灯参考。",
        motions,
        ["raw", "old_post", "new_post", "sharp_post"],
        565,
        405,
        True,
    )
    viewer()
