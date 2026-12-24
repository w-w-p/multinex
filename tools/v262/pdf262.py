"""Package original lossless figures and a readable scorecard in one PDF."""

import json
import os

import pymupdf as pdf
from paths262 import REPORT as OUT
from paths262 import ROOT as EXP
from PIL import Image

C = {
    "bg": "101923",
    "fg": "f2f6fa",
    "mint": "74e5cd",
    "muted": "b3c6d8",
    "orange": "ffcd82",
    "card": "1a2938",
    "line": "324454",
}


def color(k):
    return tuple(v / 255 for v in bytes.fromhex(C[k]))


def main():
    doc = pdf.open()
    font = pdf.Font(fontfile=os.environ["SID_FONT"])

    def page(w, h):
        nonlocal p
        p = doc.new_page(width=w, height=h)
        p.draw_rect(p.rect, fill=color("bg"), color=None)
        p.insert_font(fontname="noto", fontbuffer=font.buffer)

    def label(x, y, txt, size=15, k="fg", limit=0):
        width = font.text_length(txt, fontsize=size)
        assert width <= (limit or p.rect.width - x - 23), (txt, width)
        p.insert_text((x, y), txt, fontsize=size, fontname="noto", color=color(k))

    def line(y):
        p.draw_line((38, y), (962, y), color=color("line"), width=1)

    p = None
    page(1000, 730)
    label(
        38,
        40,
        "MULTINEX     /     2026.12.17                                            SID  SONY     •     五帧低光增强",
        14,
        "mint",
    )
    label(38, 94, "V26.2 保住了更多细纹，极暗区域仍会丢色", 34)
    label(
        38,
        133,
        "静态照片优先看 A。灯箱、招牌和运动边缘优先看 D。两版均使用 SID 专用输入。",
        20,
        "muted",
    )
    line(155)
    label(38, 187, "18 个测试场景的整图均值", 19)
    label(660, 187, "10 个原对照场景   +   8 个新增场景", 14, "muted")
    xs = [52, 268, 446, 625, 808]
    for x, t in zip(
        xs, ["模型", "PSNR  ↑", "结构相似度  ↑", "细纹相关性  ↑", "三项达标"]
    ):
        label(x, 224, t, 15, "muted")
    rows = {
        r["model"]: r
        for r in json.loads((OUT / "summary.json").read_text())
        if r["group"] == "all18"
    }
    for j, (key, title) in enumerate(
        [
            ("mx5", "Multinex 五帧均值"),
            ("v261", "V26.1 五帧"),
            ("A", "V26.2 A 静态"),
            ("D", "V26.2 D 轻量"),
        ]
    ):
        r = rows[key]
        y = 263 + 39 * j
        if j % 2 == 0:
            p.draw_rect((38, y - 25, 962, y + 11), fill=color("card"), color=None)
        for x, t in zip(
            xs,
            [
                title,
                f"{r['psnr']:.2f} dB",
                f"{r['ssim']:.3f}",
                f"{r['hp_corr']:.3f}",
                f"{r['near_gt']} / 18",
            ],
        ):
            label(x, y, t, 17, {"A": "orange", "D": "mint"}.get(key, "fg"))
    label(
        38,
        420,
        "三项达标指单场景 PSNR ≥ 30 dB、结构相似度 ≥ 0.90、细纹相关性 ≥ 0.80。达到门槛仍可能存在可见色差。",
        14,
        "muted",
    )
    line(443)
    d = json.loads((EXP / "D/orin.json").read_text())
    for j, (title, desc) in enumerate(
        [
            (
                "小字和网格",
                "A、D 在 18 个场景中的细纹相关性和结构相似度均超过两条基线。",
            ),
            (
                "灯光偏色",
                "电话亭长曝光已经饱和。A 延续洋红偏色，D 依据短曝光输出暖白，整图分数会受影响。",
            ),
            (
                "运动风险",
                "将前四帧平移 16 像素后，D 的边缘误差从静态的 7.87 升至 18.76，略高于 V26.1 的 18.11。",
            ),
            (
                "板端实测",
                f"Orin 上 D 的 FP16 引擎为 {d['engine_bytes'] / 1e6:.2f} MB，推理约 {d['median_ms']:.0f} 毫秒一帧。测试输入是 SID 回放。",
            ),
        ]
    ):
        y = 481 + j * 42
        label(38, y, title, 17, "mint")
        label(174, y, desc, 15)
    line(643)
    label(
        38,
        678,
        "建议保留 A 做静态画质基线，用 D 的结构适配丽景录像，重点检查移动边缘和颜色。",
        17,
    )
    label(
        38,
        708,
        "下一页起为逐像素拼接的对比图。此结果无法证明丽景相机的实车效果。",
        13,
        "muted",
    )
    captions = [
        (
            "texture",
            "先看第二行的铁丝网。V26.1 的细线断开较多，A 和 D 能保留更多交叉点。",
        ),
        (
            "new",
            "新场景中，注意篮球的纹路、清洁车的格栅和座椅边缘。部分颜色仍比长曝光浅。",
        ),
        (
            "lights",
            "第一行的暖白更贴近短曝光的色调。长曝光的三个通道都已饱和，无法据此确定灯的真实颜色。",
        ),
        ("hard", "暗处的包装边界和书脊文字仍然模糊。最后一行的颜色偏差尤其明显。"),
        ("stages", "从 B 解冻全网后收益很小。D 缩小了最深层，细节表现与 B 接近。"),
        (
            "motion",
            "重点看第五行的发光标牌。A 产生双边，D 减轻了重影。这里只模拟历史帧错位。",
        ),
        (
            "orin",
            "与 5090 对比时使用相同的预编码输入。板端引擎的数值误差很小，当前速度不支持实时视频。",
        ),
    ]
    for i, (k, desc) in enumerate(captions):
        path = OUT / (k + ".png")
        with Image.open(path) as im:
            h = 1000 * im.height / im.width
        page(1000, h + 92)
        p.insert_image((0, 0, 1000, h), filename=str(path))
        line(h + 7)
        label(30, h + 43, desc, 16)
        label(
            30,
            h + 73,
            f"SID  SONY     /     V26.2      •      {i + 2}  /  8",
            12,
            "mint",
        )
    doc.set_metadata({"title": "Multinex V26.2 五帧低光增强对比", "author": "Multinex"})
    doc.subset_fonts(fallback=True)
    doc.save(OUT / "V262_SID.pdf", garbage=4, deflate=True)
    doc.close()
    with pdf.open(OUT / "V262_SID.pdf") as f:
        assert len(f) == 8
        for i, page_obj in enumerate(f):
            pix = page_obj.get_pixmap(matrix=pdf.Matrix(0.85, 0.85))
            if i == 0:
                pix.save("/tmp/v262_page1.png")


if __name__ == "__main__":
    main()
