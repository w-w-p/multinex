"""Build a static viewer. Uses only sibling PNGs and inline metrics, also works on file://."""

import csv
import json
from pathlib import Path

from gallery262 import DETAILS, NEW, OUT, TAGS


def main():
    scene_info = DETAILS | NEW
    values = {k: {} for k in scene_info}
    rows = list(csv.DictReader((OUT / "scenes.csv").read_text().splitlines()))
    for r in rows:
        values[r["scene"]][r["model"]] = [
            round(float(r[key]), 4) for key in ("psnr", "ssim", "hp_corr")
        ]
    assert len(rows) == 108 and all(len(v) == 6 for v in values.values())
    page = Path(__file__).with_name("viewer.html").read_text()
    blob = json.dumps(
        dict(scenes=scene_info, tags=TAGS, table=values), ensure_ascii=False
    )
    (OUT / "index.html").write_text(page.replace("/*DATA*/null", blob))
    lines = [
        "# 18 组原尺寸 PNG",
        "",
        "每行来自同一组 5 张短曝光和 1 张长曝光。点击列中模型名直接打开图片。",
        "",
        "| 场景 | 输入 | 均值 | Multinex | V26.1 | A | B | C2 | D | 长曝光 |",
        "|---|" + "---|" * 9,
    ]
    for s, (label, _, _) in scene_info.items():
        refs = []
        for k in TAGS:
            assert (OUT / "full" / s / (k + ".png")).exists()
            refs.append(f"[{k}](full/{s}/{k}.png)")
        lines.append(f"| {s} {label} | " + " | ".join(refs) + " |")
    (OUT / "images.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
