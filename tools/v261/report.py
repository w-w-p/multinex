"""Assemble offline comparisons from the Orin PNGs. No exposure edits or interpolation on crops."""

import json
import argparse
from pathlib import Path
import sheets
from prepare import ROOT


def pages(out, font):
    names = sorted(p.name for p in out.glob("*_v?") if p.is_dir())
    assert len(names) == 12
    frames = json.loads((out / "motion.json").read_text())
    assert [int(x["tag"][1:]) for x in frames] == list(range(44, 74)) + list(
        range(257, 287)
    ) + list(range(336, 366))
    labels = {
        "raw": "原始单帧",
        "v26": "V26 独立",
        "v261": "V26.1 独立",
        "hq": "V26 HQ",
        "hq261": "V26.1 HQ",
        "gt": "开灯参考",
        "v261net": "V26.1 网络直出",
    }
    sheets.labels.update(labels)
    static = ["raw", "hq", "hq261", "gt"]
    rows = [
        (names[0], "01    办公室   /   看椅背网孔和左侧百叶窗", None),
        (names[5], "06    低机位   /   看地面明暗和反光", None),
        (names[10], "11    设备台   /   看散热片和细线", None),
    ]
    sheets.draw(
        out,
        rows,
        static,
        "五帧增强    /    V26 与 V26.1 同帧回放",
        "01_static.png",
        (560, 315),
        font,
    )
    details = [
        (names[0], "01    百叶窗与椅背网孔", (58, 474)),
        (names[5], "06    地面与接缝", (1090, 698)),
        (names[10], "11    散热片", (755, 721)),
        (names[8], "09    货架立柱", (1080, 240)),
    ]
    sheets.draw(
        out,
        details,
        static,
        "局部细节    /    原生像素裁切，无缩放",
        "02_detail.png",
        (465, 288),
        font,
    )
    sheets.draw(
        out,
        details,
        ["raw", "v26", "v261", "gt"],
        "独立模型对比    /    不叠加 HQ 组合处理",
        "05_standalone.png",
        (465, 288),
        font,
    )
    sheets.draw(
        out,
        [
            ("f059", "059    走近与手电斜照", (705, 53)),
            ("f272", "272    近距离强光", (1060, 0)),
            ("f351", "351    背身行走", (630, 151)),
        ],
        ["raw", "hq", "hq261"],
        "走动与强光    /    原生像素裁切，无同步开灯参考",
        "03_motion.png",
        (576, 480),
        font,
    )
    sheets.draw(
        out,
        [(key, key + "    开灯固定机位", None) for key in ["video1", "video3"]],
        ["raw", "hq", "hq261"],
        "开灯测试    /    原样保留亮场",
        "04_lit.png",
        (640, 360),
        font,
    )
    entries = []
    for i, k in enumerate(names + ["f059", "f272", "f351", "video1", "video3"]):
        available = [c for c in labels if (out / k / (c + ".png")).exists()]
        assert {"raw", "hq", "hq261"} <= set(available)
        entries.append({"key": k, "title": ("%02d  " % (i + 1)) + k, "cols": available})
    html = (ROOT / "tools/v26/viewer.html").read_text()
    html = html.replace("Multinex V26 ·", "Multinex V26.1 ·").replace(
        "V25 和 V26 默认使用五帧", "V26 和 V26.1 均使用五帧"
    )
    html = html.replace(
        "m===a?'v25':keys.includes('hq')?'hq':'v26'", "m===a?'hq':'hq261'"
    )
    html = html.replace("V26 HQ 在暗场使用", "V26 HQ 和 V26.1 HQ 在暗场使用")
    html = html.replace("/*DATA*/", json.dumps(entries)).replace(
        "/*LABELS*/", json.dumps(labels, ensure_ascii=False)
    )
    (out / "index.html").write_text(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--font", required=True)
    a = p.parse_args()
    pages(a.out, a.font)
