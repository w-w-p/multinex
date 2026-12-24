"""Contact sheets, native crops and offline comparison viewer for real inference outputs."""

import argparse
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont

labels = {
    "raw": "原始单帧",
    "v25": "V25 Recon",
    "v26": "V26 独立版",
    "hq": "V26 HQ 组合版",
    "gt": "开灯参考",
    "v26single": "V26 单帧",
    "v26net": "V26 网络直出",
}
cols = ["raw", "v25", "v26", "hq", "gt"]
ink = "#f2f5f7"
accent = "#88ecce"
sub = "#b2bece"


def draw(out, rows, columns, caption, filename, size, font):
    w, h = size
    gap = 5
    margin = 24
    width = 2 * margin + len(columns) * (w + gap) - gap
    height = 140 + len(rows) * (h + 48) + margin
    page = Image.new("RGB", (width, height), "#111922")
    d = ImageDraw.Draw(page)

    def label(x, y, s, n, color):
        d.text((x, y), s, fill=color, font=ImageFont.truetype(font, n), anchor="lm")

    label(margin, 42, caption, 31, ink)
    label(
        margin,
        83,
        "MULTINEX    /    ORIN    ·    TensorRT FP16    /    1920 × 1080    /    实验室回放",
        18,
        sub,
    )
    for i, k in enumerate(columns):
        label(
            margin + i * (w + gap),
            124,
            labels[k],
            22,
            accent if k in ("hq", "v26") else ink,
        )
    for j, (key, description, origin) in enumerate(rows):
        top = 148 + j * (h + 48)
        for i, k in enumerate(columns):
            with Image.open(out / key / (k + ".png")) as image:
                assert image.size == (1920, 1080)
                if origin is not None:
                    x, y = origin
                    assert x + w <= 1920 and y + h <= 1080
                    tile = image.crop((x, y, x + w, y + h))
                else:
                    tile = image.resize(size, Image.Resampling.LANCZOS)
                page.paste(tile, (margin + i * (w + gap), top))
        label(margin, top + h + 20, description, 18, sub)
    page.save(out / filename)


def main(out, font):
    names = sorted(p.name for p in out.glob("*_v?") if p.is_dir())
    assert len(names) == 12
    frames = json.loads((out / "motion.json").read_text())
    assert [r["frame"] for r in frames] == list(range(10, 100)) + list(range(250, 370))
    order = [0, 5, 10]
    draw(
        out,
        [
            (names[i], d, None)
            for i, d in zip(
                order,
                [
                    "01    办公室   /   看左侧百叶窗和显示器边缘",
                    "06    低机位   /   看地面明暗斑和反光",
                    "11    设备台   /   看散热片、线缆和墙面颜色",
                ],
            )
        ],
        cols,
        "关灯后，同一位置能看清多少细节",
        "01_static.png",
        (448, 252),
        font,
    )
    draw(
        out,
        [
            (names[0], "01    百叶窗条纹和椅背网孔", (58, 474)),
            (names[5], "06    地面与接缝", (1090, 698)),
            (names[10], "11    散热片", (755, 721)),
            (names[8], "09    货架支柱和横梁", (1080, 240)),
        ],
        cols,
        "原生像素裁切    /    每格 440 × 286，无缩放",
        "02_detail.png",
        (440, 286),
        font,
    )
    draw(
        out,
        [
            ("f059", "059    走近与手电斜照", (705, 53)),
            ("f272", "272    近距离照明", (1060, 0)),
            ("f351", "351    暗处背身行走", (630, 151)),
        ],
        ["raw", "v25", "v26single", "v26"],
        "走动与强光    /    同一帧原生像素裁切",
        "03_motion.png",
        (576, 480),
        font,
    )
    draw(
        out,
        [(key, key + "    开灯固定机位", None) for key in ["video1", "video3"]],
        ["raw", "v25", "hq"],
        "开灯测试    /    亮场保护",
        "04_lit.png",
        (640, 360),
        font,
    )
    entries = []
    for i, k in enumerate(names + ["f059", "f272", "f351", "video1", "video3"]):
        title = ("%02d  " % (i + 1)) + k
        available = [c for c in labels if (out / k / (c + ".png")).exists()]
        entries.append({"key": k, "title": title, "cols": available})
    src = Path(__file__).with_name("viewer.html").read_text()
    (out / "index.html").write_text(
        src.replace("/*DATA*/", json.dumps(entries)).replace(
            "/*LABELS*/", json.dumps(labels, ensure_ascii=False)
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--font", required=True)
    a = p.parse_args()
    main(a.out, a.font)
