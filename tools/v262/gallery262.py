"""Render 1:1 pixel comparisons and a local interactive viewer. No output regrading."""

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from gallery import DETAILS, detail, roi
from paths262 import REPORT as OUT
from paths262 import ROOT as EXP
from PIL import Image, ImageDraw, ImageFont

BG = "#101923"
FG = "#edf5fe"
MUTE = "#adc0d4"
ACC = "#67e6ca"
A = "#ffcd82"
TAGS = {
    "input": "原始短曝预览",
    "mean": "五帧平均提亮",
    "mx5": "Multinex 五帧均值",
    "v261": "V26.1 五帧",
    "A": "V26.2 A 静态",
    "B": "V26.2 B 自适应",
    "C2": "V26.2 C2 微调",
    "D": "V26.2 D 轻量",
    "gt": "GT 长曝光",
}
NEW = {
    "10068": ("电饭煲面板", 913, 1191),
    "10055": ("清洁车与标识", 715, 640),
    "10228": ("极暗包装盒", 712, 615),
    "10074": ("桌面与文具", 925, 750),
    "10111": ("夜间招牌", 860, 488),
    "10011": ("球场与篮球", 934, 901),
    "10192": ("模特眼部", 1040, 656),
    "10106": ("庭院座椅", 556, 768),
}
LAMP = {
    "10140": ("电话亭灯箱", 1110, 296),
    "10111": ("夜间招牌", 861, 480),
    "10082": ("路灯", 868, 230),
}
COLS = ["mx5", "v261", "A", "D", "gt"]


@lru_cache(None)
def font(n):
    return ImageFont.truetype(os.environ["SID_FONT"], n)


def text(d, x, y, msg, size=19, color=FG):
    d.text((x, y), msg, font=font(size), anchor="lt", fill=color)


def read(path):
    with Image.open(path) as i:
        assert i.size == (2128, 1424)
        return i.convert("RGB")


def board(name, title, descr, places, tags=COLS, texture=True):
    w, h = 320, 230
    pitch = w + 8
    height = h + 64
    a = Image.new("RGB", (40 + pitch * len(tags), 144 + height * len(places) + 34), BG)
    d = ImageDraw.Draw(a)
    text(d, 24, 19, title, 31)
    text(d, 25, 69, descr, 19, MUTE)
    for i, key in enumerate(tags):
        text(d, 24 + i * pitch, 113, TAGS[key], 21, {"A": A, "D": ACC}.get(key, FG))
    for j, (scene, (label, x, y)) in enumerate(places.items()):
        top = 146 + j * height
        path = OUT / "full" / scene
        crops = {k: roi(read(path / (k + ".png")), x, y, w, h) for k in tags}
        text(d, 24, top, scene + "   /   " + label, 18, MUTE)
        for i, (k, crop) in enumerate(crops.items()):
            left = 24 + i * pitch
            a.paste(crop, (left, top + 27))
            if texture and k != "gt":
                cc, ratio = detail(crop, crops["gt"])
                text(
                    d,
                    left,
                    top + h + 32,
                    f"相关 {cc:.3f}     强度比 {ratio:.2f}",
                    16,
                    {"A": A, "D": ACC}.get(k, MUTE),
                )
            elif texture:
                text(d, left, top + h + 32, "参考", 16, MUTE)
    text(
        d,
        24,
        a.height - 27,
        "SID  Sony     /     每块 320 × 230 像素，按原尺寸拼接。请在 100% 缩放下查看。",
        16,
        MUTE,
    )
    a.save(OUT / (name + ".png"))


def lights():
    root = (
        Path(os.environ.get("SID_ROOT", "/data/wwp/data/SID_Sony_20261216")) / "rgb16"
    )
    results = {}
    for scene, (_, x, y) in LAMP.items():
        info = json.loads((root / (scene + ".json")).read_text())
        cache = np.load(root / (scene + ".npy"), mmap_mode="r")
        w, h = (150, 38) if scene == "10140" else (40, 20)
        v = cache[:, y - h // 2 : y + h // 2, x - w // 2 : x + w // 2].astype(
            np.float32
        ) / np.array(info["wb"])
        ref = v[-1]
        short = v[:-1] / info["ratio"]
        stats = {
            "cx": x,
            "cy": y,
            "width": w,
            "height": h,
            "gt_all_clipped_fraction": float((ref.min(2) >= 0.96).mean()),
            "gt_any_clipped_fraction": float((ref.max(2) >= 0.96).mean()),
            "short_any_clipped_fraction": float((short.max(3) >= 0.96).mean()),
            "mean_rgb_dn": {},
        }
        for key in TAGS:
            patch = roi(read(OUT / "full" / scene / (key + ".png")), x, y, w, h)
            stats["mean_rgb_dn"][key] = np.asarray(patch).mean((0, 1)).round(2).tolist()
        results[scene] = stats
    (OUT / "lamp.json").write_text(json.dumps(results, indent=2))


def orin():
    tags = [k for k in ["A", "B", "D"] if (EXP / k / "orin.json").exists()]
    if not tags:
        return
    a = Image.new("RGB", (42 + 440 * 3, 137 + len(tags) * 305), BG)
    d = ImageDraw.Draw(a)
    text(d, 25, 20, "Orin  /  同一组五帧输入在两个平台的输出", 29)
    for i, label in enumerate(
        ["5090   PyTorch 参考", "Orin   TensorRT FP16", "SID 长曝光参考"]
    ):
        text(d, 25 + i * 440, 76, label, 21, [FG, ACC, FG][i])
    for j, tag in enumerate(tags):
        folder = EXP / tag
        data = json.loads((folder / "orin.json").read_text())
        ref = np.load(folder / "reference.npy").transpose(1, 2, 0).astype("float32")
        ref = Image.fromarray(np.rint(np.clip(ref, 0, 1) * 255).astype("uint8"))
        dev = Image.open(folder / "orin.png").convert("RGB")
        assert dev.size == ref.size == (1920, 1080)
        gt = read(OUT / "full" / "10082" / "gt.png").crop((104, 172, 2024, 1252))
        ty = 111 + 305 * j
        text(
            d,
            25,
            ty,
            f"{tag}   /   10082      全图平均绝对误差 {data['mae_dn']:.3f} 灰度级      推理中位数 {data['median_ms']:.1f} ms",
            18,
            MUTE,
        )
        for i, im in enumerate([ref, dev, gt]):
            a.paste(roi(im, 830 - 104, 812 - 172, 432, 253), (25 + i * 440, ty + 34))
    text(
        d,
        25,
        a.height - 30,
        "仅测驻留显存的推理耗时，不含相机、预处理和传输。",
        16,
        MUTE,
    )
    a.save(OUT / "orin.png")


if __name__ == "__main__":
    sub = "下方数字分别表示与 GT 的细纹相关性和纹理强度比。相关性越高越好，强度比以接近 1 为宜。"
    board(
        "texture",
        "01    细节对比     /     看小字、网格和路面",
        sub,
        {k: DETAILS[k] for k in ["10101", "10006", "10082", "10054"]},
    )
    board(
        "new",
        "02    新增测试     /     用没参与训练的新场景复核",
        sub,
        {k: NEW[k] for k in ["10068", "10055", "10011", "10106"]},
    )
    board(
        "lights",
        "03    灯光与颜色     /     比较原始短曝光和输出",
        "左列为第五张短曝光直接显色。长曝光中部分光源已经饱和，洋红色不能直接作为真实灯色。",
        LAMP,
        ["input", "v261", "A", "D", "gt"],
        False,
    )
    board(
        "hard",
        "04    失败案例     /     细纹仍丢失，颜色也有偏差",
        sub,
        {k: (NEW | DETAILS)[k] for k in ["10228", "10074", "10217", "10192"]},
    )
    board(
        "stages",
        "05    各阶段对照     /     B 与 C 的最佳权重相同",
        sub,
        {k: DETAILS[k] for k in ["10105", "10178", "10022"]},
        ["A", "B", "C2", "D", "gt"],
    )
    lights()
    orin()
