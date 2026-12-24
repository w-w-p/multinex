"""Build a self-contained HTML viewer for the matched exposure-order experiment.

Run python3 -B tools/lijing_pairs/order_gallery.py OUTPUT_DIR after evaluation.
The viewer links to the original PNGs relative to its location and works offline.
"""

import argparse
import csv
from html import escape
from pathlib import Path
from urllib.parse import quote


PRESETS = (
    ("亮度校正", "matched", "原版 matched", "smooth", "仅校正大范围亮度"),
    ("纹理", "smooth", "校正亮度", "texture", "再增强重复纹理"),
    ("运动回退", "texture", "五帧增强", "motion", "变化处减少历史信息"),
    ("回退降噪", "motion", "直接回退", "fallback", "仅平滑替代旧帧的内容"),
    ("推荐组合", "matched", "原版 matched", "texture", "亮度 + 纹理"),
    ("含运动试验", "matched", "原版 matched", "fallback", "亮度 + 纹理 + 运动试验"),
    ("第一版保护", "matched", "原版 matched", "guard", "第一版 · 逐像素保护"),
    ("保护方式", "guard", "逐像素保护", "smooth", "邻域平滑保护"),
    ("训练 · 26221", "control", "原训练目标", "order", "加入明暗顺序约束"),
    ("训练 · 26222", "control_26222", "原训练目标", "order_26222", "加入明暗顺序约束"),
)


def brightness_note(root):
    path = root / "smooth" / "summary.csv"
    if not path.is_file():
        return ""
    with path.open(encoding="utf-8-sig") as f:
        rows = {
            r["method"]: r
            for r in csv.DictReader(f)
            if r.get("scene") == "extreme" and "method" in r
        }
    try:
        levels = [
            f"{float(rows[k]['window']):.0f} / {float(rows[k]['floor']):.0f}"
            for k in ("matched", "guard_matched")
        ]
    except (KeyError, ValueError, TypeError):
        return ""
    return f"<p>极暗相机 0 的窗户 / 地板平均亮度，原版 {levels[0]} → 校正后 {levels[1]}。数值来自多窗口统计。</p>"


def picture(root, folder, key, label):
    path = folder / f"{key}.png"
    if not path.is_file():
        raise FileNotFoundError(f"缺少对照图 {path}")
    src = quote(path.relative_to(root).as_posix())
    return f"""<figure class="{key}">
    <figcaption>{label}</figcaption>
    <a href="{src}" target="_blank" rel="noopener" title="打开原尺寸 PNG">
      <img src="{src}" alt="{label}" width="960" height="540" loading="lazy">
    </a></figure>"""


def build(root):
    videos = [root / "extreme", root / "mid"]
    paired = root / "paired"
    groups = [
        (label, [base / str(i) for i in range(4)])
        for label, base in zip(("极暗录像", "中暗录像"), videos)
    ]
    pairs = sorted(
        p for p in paired.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not pairs:
        raise ValueError(f"配对目录下没有视角 {paired}")
    groups.append(("配对画面", pairs))
    motion = root / "motion"
    clips = sorted(
        p for p in motion.glob("f[0-9][0-9][0-9]") if (p / "motion.png").is_file()
    )
    if clips:
        groups.append(("动态补充", clips))
    targets, nav, views, rules = [], [], [], []
    available = {
        p: {im.stem for im in p.glob("*.png")} for _, items in groups for p in items
    }
    presets = [
        row
        for row in PRESETS
        if any({row[1], row[3]} <= keys for keys in available.values())
    ]
    if not presets:
        raise ValueError("没有完整的 A/B 对照图")
    radios, tabs = [], []
    for i, (name, *_) in enumerate(presets):
        checked = "checked" if i == 0 else ""
        radios.append(
            f'<input class="mode" type="radio" name="experiment" id="p{i}" {checked}>'
        )
        tabs.append(f'<label for="p{i}">{name}</label>')
        rules.append(f"#p{i}:checked ~ article .p{i} {{display:grid}}")
        rules.append(
            f"#p{i}:checked ~ .modes [for=p{i}] {{background:#dce7f5;color:#102132}}"
        )
        rules.append(
            f"#p{i}:focus-visible ~ .modes [for=p{i}] {{outline:2px solid #aee8d6}}"
        )
    for label, folders in groups:
        links = []
        for i, folder in enumerate(folders):
            is_pair = folder.parent == paired
            key = f"pair-{i + 1}" if is_pair else f"{folder.parent.name}-{i}"
            short = f"{i + 1:02d}" if is_pair else f"相机 {i}"
            title = f"{label} · {short}"
            detail = escape(folder.name) if is_pair else "首个五帧窗口"
            if folder.parent == motion:
                key = short = folder.name
                title = f"{label} · {short}"
                detail = "同帧回放，建议切换到运动对照"
            targets.append(f'<span class="target" id="{key}"></span>')
            links.append(f'<a href="#{key}" class="{key}" title="{detail}">{short}</a>')
            # Fragment links allow direct sharing of a view and browser back/forward.
            # Keep the first view visible when opened without a fragment.
            selectors = [f"#{key}:target ~ main"]
            if not views:
                selectors.append("main")
            for parent in selectors:
                rules.append(f"{parent} article.{key} {{display:block}}")
                rules.append(
                    f"{parent} nav a.{key} {{background:#aee8d6;color:#102925}}"
                )

            comparisons = []
            for j, (_, left, a, right, b) in enumerate(presets):
                if {left, right} <= available[folder]:
                    images = picture(root, folder, left, "A　" + a) + picture(
                        root, folder, right, "B　" + b
                    )
                else:
                    images = "<p>该视角暂缺这组对照，请切换实验。</p>"
                comparisons.append(f'<div class="comparison p{j}">{images}</div>')
            raw = picture(root, folder, "raw", "原始单帧")
            initial = picture(root, folder, "matched", "起点 · V26.2 D matched")
            gt = picture(root, folder, "gt", "开灯参考") if is_pair else ""
            views.append(f"""<article class="{key}">
              <h2>{title} <small>{detail}</small></h2>
              {"".join(comparisons)}
              <div class="refs">{raw}{initial}{gt}</div>
            </article>""")
        nav.append(f"<div><strong>{label}</strong>{''.join(links)}</div>")
    preview = ""
    if (motion / "compare.mp4").is_file():
        preview = """<details><summary>播放走动和手电筒同步对比 · 4 段共 120 帧</summary>
<p>左上 A 原版，右上 B 亮度与纹理。左下 C 直接回退，右下 D 平滑替代帧。观察右下角的地面颗粒和快速移动的背部。</p>
<video controls loop muted playsinline preload="none" src="motion/compare.mp4"></video></details>"""
    return (
        PAGE.replace("/* selection */", "\n".join(rules))
        .replace("<!-- preview -->", preview)
        .replace("<!-- targets -->", "\n".join(targets))
        .replace("<!-- groups -->", "\n".join(nav))
        .replace(
            "<!-- note -->", brightness_note(root) if presets[0] == PRESETS[0] else ""
        )
        .replace(
            "<!-- experiments -->",
            "".join(radios)
            + '<div class="modes"><strong>选择实验</strong>'
            + "".join(tabs)
            + "</div>",
        )
        .replace("<!-- views -->", "\n".join(views))
    )


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>丽景低光增强 · 同帧对照</title>
<style>
* {box-sizing:border-box}
body {margin:0;background:#10161c;color:#e8eff6;font:16px/1.6 system-ui,sans-serif}
main {max-width:1960px;margin:auto;padding:24px clamp(14px,3vw,46px) 40px}
.target {position:absolute;top:0}
header {margin-bottom:18px}
h1,h2,p {margin:0}
h1 {font-size:clamp(22px,3vw,34px)}
h2 {font-size:20px;margin:12px 0 4px}
small,p {color:#b3c2d1;font-size:14px;font-weight:400}
small {margin-left:8px;overflow-wrap:anywhere}
nav {display:flex;flex-wrap:wrap;gap:8px 22px;border-block:1px solid #34404a;padding:12px 0}
nav div,.modes {display:flex;flex-wrap:wrap;align-items:center;gap:6px}
strong {font-size:14px;margin-right:4px}
nav a,.modes label {border-radius:5px;background:#22303d;color:#d3deeb;
  font-size:14px;padding:5px 11px;cursor:pointer;text-decoration:none}
nav a:hover,.modes label:hover {box-shadow:inset 0 0 0 1px #ade8d6}
.modes {margin-top:15px}
.mode {position:absolute;opacity:0;width:1px;height:1px}
#both:checked ~ .modes [for=both], #a:checked ~ .modes [for=a],
#b:checked ~ .modes [for=b] {background:#dce7f5;color:#102132}
#both:focus-visible ~ .modes [for=both], #a:focus-visible ~ .modes [for=a],
#b:focus-visible ~ .modes [for=b],a:focus-visible {outline:2px solid #aee8d6;outline-offset:2px}
article,.target:target ~ main article {display:none}
.target:target ~ main nav a {background:#22303d;color:#d3deeb}
/* selection */
.comparison {display:none;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
#a:checked ~ article .comparison figure:last-child, #b:checked ~ article .comparison figure:first-child {display:none}
#a:checked ~ article .comparison,#b:checked ~ article .comparison {
  grid-template-columns:1fr;max-width:960px;margin:auto}
.refs {display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(0,1fr));margin:18px auto 0;
  max-width:1280px;padding-top:12px;border-top:1px solid #34404a}
figure {margin:0}
figcaption {padding:4px 0 7px;font-size:15px;color:#bbcad8}
.comparison figcaption {font-weight:600;color:#f3ce93}
.comparison figure:last-child figcaption {color:#aee8d6}
img {width:100%;height:auto;display:block;border-radius:5px;background:#1c2731}
footer {padding-top:18px}
details {margin-top:8px}
summary {color:#aee8d6;cursor:pointer}
video {width:100%;max-height:72vh;margin-top:8px}
@media(max-width:760px) {
  .comparison,.refs {grid-template-columns:1fr;gap:10px}
  small {display:block;margin:0}
  nav a,.modes label {padding:5px 9px}
}
</style>
</head>
<body>
<!-- targets -->
<main>
<header>
<h1>丽景低光增强 · 同帧对照</h1>
<p>先比较后窗与地面的明暗，再看灰斑、细纹和灯光。推荐组合与含运动试验展示累计变化。动态补充的四帧可选前六项对照。</p>
<!-- note -->
<!-- preview -->
</header>
<nav aria-label="选择画面"><!-- groups --></nav>
<!-- experiments -->
<input class="mode" id="both" name="mode" type="radio" checked>
<input class="mode" id="a" name="mode" type="radio">
<input class="mode" id="b" name="mode" type="radio">
<div class="modes">
<strong>查看方式</strong>
<label for="both">并排对比</label><label for="a">仅看 A</label><label for="b">仅看 B</label>
<small>切换 A 和 B 可在同一位置看变化。点击图片查看原尺寸。</small>
</div>
<!-- views -->
<footer><p>录像中的原始单帧取自五帧窗口的最后一帧。开灯会改变阴影和地面反射，配对画面的开灯图仅作参考。</p></footer>
</main>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成丽景明暗顺序实验对照页")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    page = build(args.output_dir)
    dest = args.output_dir / "index.html"
    dest.write_text(page, encoding="utf-8")
    print(dest)
