"""Native comparison sheet and offline viewer from verified V26.1 replays."""

import argparse
import json
import shutil
from pathlib import Path
import sheets
from prepare import ROOT


def pages(out, base, font):
    names = sorted(p.name for p in out.glob("*_v?") if p.is_dir())
    assert len(names) == 12
    labels = {
        "raw": "关灯单帧",
        "before_net": "旧权重直出",
        "v261net": "新权重直出",
        "before": "原版 HQ",
        "hq261": "新权重 HQ",
        "detail": "新权重 HQ ＋ 纹理补偿",
        "detail_old": "旧权重 HQ ＋ 纹理补偿",
        "v261": "新权重独立输出",
        "gt": "开灯参考",
    }
    sheets.labels.update(labels)
    more = [
        k
        for k in ("f059", "f166", "f272", "f351", "video1", "video3")
        if (out / k).is_dir()
    ]
    if more:
        labels["raw"] = "相机单帧"
        sheets.labels["raw"] = labels["raw"]
    for k in names + more:
        for src, dst in [("hq261", "before"), ("v261net", "before_net"), ("gt", "gt")]:
            file = base / k / (src + ".png")
            dest = out / k / (dst + ".png")
            if file.exists() and not dest.exists():
                shutil.copyfile(file, dest)
    rois = [
        (names[0], "01    百叶窗和椅背网孔", (64, 478)),
        (names[5], "06    地面中央", (727, 754)),
        (names[5], "06    地面接缝", (1090, 704)),
        (names[10], "11    散热片", (755, 725)),
    ]
    scenes = [
        (names[0], "01    百叶窗与桌椅", None),
        (names[5], "06    地面和接缝", None),
        (names[10], "11    设备台", None),
    ]

    def sheet(rows, columns, title, file, size):
        sheets.draw(out, rows, columns, title, file, size, font)

    sheet(
        rois,
        ["before_net", "v261net", "before", "hq261", "detail", "gt"],
        "V26.1    /    训练目标和纹理补偿分别带来了什么",
        "detail.png",
        (395, 234),
    )
    sheet(
        scenes,
        ["raw", "before", "detail", "gt"],
        "V26.1    /    实验室同机位静态全景",
        "overview.png",
        (520, 293),
    )
    sheet(
        rois,
        ["before_net", "v261net", "gt"],
        "V26.1    /    仅对比网络直出，不含后处理",
        "network.png",
        (465, 288),
    )
    sheet(
        rois,
        ["before", "detail_old", "hq261", "detail"],
        "V26.1    /    固定五帧，交叉检查两组权重和纹理补偿",
        "ablation.png",
        (465, 288),
    )
    if set(more) >= {"f059", "f272", "f351", "video1", "video3"}:
        sheet(
            [
                ("f059", "059    走近和手电斜照", (705, 53)),
                ("f272", "272    近距离强光", (1060, 0)),
                ("f351", "351    暗处走动", (630, 151)),
            ],
            ["raw", "before", "detail"],
            "V26.1    /    走动回放，无同步开灯参考",
            "motion.png",
            (576, 480),
        )
        sheet(
            [(k, k + "    开灯固定机位", None) for k in ["video1", "video3"]],
            ["raw", "before", "detail"],
            "V26.1    /    开灯保护",
            "light.png",
            (608, 342),
        )
    if "f166" in more:
        sheet(
            [("f166", "166    走动录像中亮度较低的一帧", None)],
            ["raw", "before", "hq261", "detail"],
            "V26.1    /    补测较暗片段，最后两列只差纹理补偿",
            "dimmer.png",
            (504, 284),
        )
    items = [
        dict(
            key=k,
            title=("%02d  " % (j + 1)) + k,
            cols=[c for c in labels if (out / k / (c + ".png")).exists()],
        )
        for j, k in enumerate(names + more)
    ]
    html = (ROOT / "tools/v26/viewer.html").read_text()
    html = html.replace("Multinex V26 · 原生画面对比", "V26.1 · 训练目标和纹理补偿")
    html = html.replace("V25 和 V26 默认使用五帧", "增强均使用同一组五帧")
    html = html.replace(
        "m===a?'v25':keys.includes('hq')?'hq':'v26'", "m===a?'before':'detail'"
    )
    html = html.replace(
        "V26 HQ 在暗场使用 V25 辅助校正大范围明暗，并按输入纹理补充线条。动态样本没有开灯真值。开灯样本检查亮场保护。",
        "直出只看权重变化。两个 HQ 均保留原有的 V25 辅助亮度调整和方向增强。额外的纹理补偿使用同一组五帧，不使用参考图。静态画面的旧权重加补偿一栏由工作站复算。走动画面无开灯参考。",
    )
    html = html.replace("/*DATA*/", json.dumps(items, ensure_ascii=False)).replace(
        "/*LABELS*/", json.dumps(labels, ensure_ascii=False)
    )
    (out / "index.html").write_text(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=ROOT / "video_outputs/v261_lab")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--font", required=True)
    a = p.parse_args()
    pages(a.out, a.base, a.font)
