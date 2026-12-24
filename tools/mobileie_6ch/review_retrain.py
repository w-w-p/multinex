"""Create offline same-frame comparisons from the three PNGs in each scene."""

import argparse
import base64
import json
import re
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont


DEFAULT = Path(__file__).resolve().parents[2] / "video_outputs/mobileie_6ch_retrain_20261221"
CHANNELS = ("input", "stage4", "retrained")


def title(key):
    if key.startswith("000"):
        where = "夜路" if key.startswith("000130") else "地库"
        return f"ET 实车 · {where} {key[:6]}"
    if key.startswith("pos05_cam"):
        return f"实车 pos05 · 相机 {key[9:]}"
    match = re.fullmatch(r"(extreme|mid)_?(\d+)", key)
    if match:
        light = "极暗" if match[1] == "extreme" else "中暗"
        return f"丽景{light} · 相机 {match[2]}"
    match = re.fullmatch(r"(office_02__)?pos(\d+)_.*_v(\d+)", key)
    if match:
        location = "办公室" if match[1] else "实验室"
        return f"丽景{location} · 机位 {match[2]} · 相机 {match[3]}"
    return {"day": "日间街道", "lamp": "地库 · 合成灯光"}.get(key, key)


def discover(folder):
    sets = {}
    for scene in sorted((folder / "frames").iterdir()):
        files = [scene / f"{stem}.png" for stem in CHANNELS]
        if not all(path.is_file() for path in files):
            continue
        sizes = set()
        for path in files:
            with Image.open(path) as image:
                sizes.add(image.size)
        if len(sizes) != 1:
            raise ValueError(f"同帧图片尺寸不一致，无法对照 {scene.name}")
        sets[scene.name] = files
    return sets


def page(folder, sets, keys, portable=False):
    def url(path):
        if not portable:
            return quote(path.relative_to(folder).as_posix())
        return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()

    frames = [{"id": key, "title": title(key), "src": list(map(url, sets[key]))} for key in keys]
    content = json.dumps(frames, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return HTML.replace("@@frames@@", content)


def sheet(items, subtitle):
    """Each row holds either two full-resolution views or two pairs of 2× crops."""
    margin, gutter, pair_gap = 28, 24, 12
    column = 960
    height = sum(52 + row[0][2].height + gutter for row in items)
    board = Image.new("RGB", (margin * 2 + column * 2 + gutter, 74 + height + 4), "#101419")
    pen = ImageDraw.Draw(board)
    large = ImageFont.truetype("DejaVuSans-Bold.ttf", 30)
    medium = ImageFont.truetype("DejaVuSans-Bold.ttf", 21)
    small = ImageFont.truetype("DejaVuSans.ttf", 20)
    pen.text((margin, 42), "MobileIE-6Ch", fill="#edf1f5", font=large, anchor="lm")
    pen.text((board.width - margin, 42), subtitle, fill="#b6c4d1", font=small, anchor="rm")
    y = 74
    for row in items:
        pen.line((margin, y, board.width - margin, y), fill="#39444e")
        x = margin
        for i, (scene, method, photo) in enumerate(row):
            pen.text((x, y + 26), scene, fill="#b6c4d1", font=small, anchor="lm")
            pen.text((x + photo.width, y + 26), method, fill="#f2f5f7", font=medium, anchor="rm")
            board.paste(photo, (x, y + 52))
            x += photo.width + (pair_gap if len(row) == 4 and i % 2 == 0 else gutter)
        if x - gutter != board.width - margin:
            raise ValueError("请检查全帧宽度及裁剪尺寸")
        y += 52 + row[0][2].height + gutter
    return board


def pair(sets, key, caption, origin=None):
    tiles = []
    for name, path in zip(("Stage4", "Retrained"), sets[key][1:]):
        with Image.open(path) as frame:
            rgb = frame.convert("RGB")
        if origin is not None:
            x, y = origin
            if x + 237 > rgb.width or y + 158 > rgb.height:
                raise ValueError(f"裁剪超出图片范围 {key}")
            # Each pixel is shown twice in each dimension, without interpolation.
            rgb = rgb.crop((x, y, x + 237, y + 158)).resize((474, 316), Image.Resampling.NEAREST)
        tiles.append((caption, name, rgb))
    return tiles


def build(folder):
    sets = discover(folder)

    def choose(prefix, suffix=""):
        for key in sets:
            if key.startswith(prefix) and key.endswith(suffix):
                return key
        raise ValueError(f"缺少完整的同帧图片组 {prefix}*{suffix}，请检查 {folder / 'frames'}")

    garage, road = choose("000162"), choose("000130")
    cable, text = choose("pos05_cam0"), choose("pos05_cam2")
    shutter = choose("pos05_cam3")
    dark = choose("extreme0")
    parked = choose("000224")
    featured = [parked, dark, garage, road, cable, text, shutter, choose("000144")]
    preview = sheet([
        pair(sets, parked, "ET   /   Garage   /   000224"),
        pair(sets, dark, "Lijing   /   Extreme low light"),
    ], "Same-frame comparison    /    Single-frame inference")
    preview.resize((1300, round(preview.height * 1300 / preview.width)),
                   Image.Resampling.LANCZOS).save(folder / "preview.png")
    et = sheet([
        pair(sets, garage, "ET   /   Garage   /   000162"),
        pair(sets, road, "ET   /   Night road   /   000130"),
    ], "Same-frame comparison    /    Full frames  1:1")
    detail = sheet([
        pair(sets, cable, "pos05   /   Cables", (58, 234))
        + pair(sets, text, "pos05   /   Handwriting", (333, 425)),
        pair(sets, shutter, "pos05   /   Shutter", (346, 141))
        + pair(sets, dark, "Low light   /   Window", (283, 170)),
        pair(sets, dark, "Lijing   /   Camera 0   /   Full frame  1:1"),
    ], "Same-frame comparison    /    Detail crops  2×")
    et.save(folder / "01_et_frames.png")
    detail.save(folder / "02_real_details.png")
    (folder / "index.html").write_text(page(folder, sets, featured + [k for k in sets if k not in featured]),
                                       encoding="utf-8")
    (folder / "preview.html").write_text(page(folder, sets, featured, portable=True), encoding="utf-8")
    print(f"已生成 {len(sets)} 组同帧对照、{len(featured)} 组独立预览和三张对比图。")


HTML = """<!doctype html>
<html lang="zh-Hans">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MobileIE-6Ch · 同帧对照</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;background:#101419;color:#edf1f5;font:15px/1.5 system-ui,sans-serif}
body{max-width:1992px;padding:20px clamp(10px,2vw,26px);margin:0 auto}
header,nav,section,figcaption,footer{display:flex;align-items:center;gap:8px}
header,nav,figcaption,footer{justify-content:space-between}
header,nav,footer{flex-wrap:wrap}
h1{font-size:clamp(20px,2.2vw,27px);font-weight:600;margin:0}
footer,small{font-size:13px;color:#afbcc8}
nav{gap:10px;padding:12px 0;margin:12px 0;border-block:1px solid #343f4b}
button,select{min-height:36px;cursor:pointer;font:inherit;color:inherit;border:1px solid #424c59;background:#1b222b;padding:4px 11px;border-radius:5px}
button:hover,select:hover{border-color:#e2c190}
button[aria-pressed=true]{background:#f4d5a2;color:#24211b;border-color:transparent}
section{gap:5px}
section:first-child{flex:1 1 325px;min-width:0}
select{flex:1;min-width:0;max-width:390px}
main{display:flex;justify-content:center;gap:14px}
figure{margin:0;min-width:0;flex:1;max-width:960px}
figcaption{font-weight:600;margin-bottom:8px}
a{color:#e9c999;font-size:13px;font-weight:400;text-decoration:none}
a:hover{text-decoration:underline}
.viewport{overflow:auto}
img{display:block;max-width:100%;height:auto;max-height:max(320px,calc(100vh - 205px));margin:auto}
.pixels .viewport{max-height:74vh}
.pixels img{max-height:none;max-width:none}
footer{margin-top:12px;overflow-wrap:anywhere}
@media(max-width:640px){body{padding-top:12px;font-size:14px}button,select{padding:5px 7px}main{gap:6px}figcaption{font-size:13px}}
</style>
</head>
<body>
<header><h1>MobileIE-6Ch · 同帧对照</h1><small>Stage4 与重训版</small></header>
<nav aria-label="浏览图片">
  <section><button id="back" aria-label="上一组">←</button><select aria-label="选择场景"></select><button id="forward" aria-label="下一组">→</button></section>
  <section id="display"><button>并排</button><button>输入</button><button>Stage4</button><button>重训版</button></section>
  <button id="size" aria-pressed="false">原尺寸 1:1</button>
</nav>
<main></main>
<footer><span id="source"></span><span>← → 换组　0 并排　1 输入　2 Stage4　3 重训版</span></footer>
<script>
const data = @@frames@@;
const get = selector => document.querySelector(selector);
const list = get('select'), gallery = get('main'), controls = [...get('#display').children];
const views = ['输入','Stage4','重训版'].map((label,i) => {
  const panel = document.createElement('figure');
  panel.innerHTML = '<figcaption><span></span><a>下载 PNG</a></figcaption><div class="viewport"><img></div>';
  panel.querySelector('span').textContent = label;
  const image = panel.querySelector('img'), viewport = panel.querySelector('.viewport');
  const link = panel.querySelector('a');
  image.alt = label;
  link.setAttribute('aria-label','下载' + label + ' PNG');
  gallery.append(panel);
  return {panel,viewport,image,link};
});
function layout(index) {
  const active = views.find(v => !v.panel.hidden).viewport;
  const position = [active.scrollLeft,active.scrollTop];
  controls.forEach((button,i) => button.setAttribute('aria-pressed',index === i));
  views.forEach(({panel},i) => panel.hidden = index === 0 ? i === 0 : i !== index - 1);
  views.forEach(({viewport}) => viewport.scrollTo(...position));
}
for (const i of [1,2]) {
  const own = views[i].viewport, other = views[3-i].viewport;
  own.onscroll = () => {
    if (!views[i].panel.hidden && !views[3-i].panel.hidden) other.scrollTo(own.scrollLeft,own.scrollTop);
  };
}
function selectFrame(number) {
  list.selectedIndex = (number + data.length) % data.length;
  const current = data[list.selectedIndex];
  get('#source').textContent = current.id;
  views.forEach(({image,link,viewport},i) => {
    viewport.scrollTo(0,0);
    image.alt = current.title + ' · ' + controls[i+1].textContent;
    image.src = link.href = current.src[i];
    link.download = current.id + '_' + ['input','stage4','retrained'][i] + '.png';
  });
}
views[1].image.onload = function() {
  get('#source').textContent = data[list.selectedIndex].id + '  ·  ' + this.naturalWidth + ' × ' + this.naturalHeight;
};
data.forEach((row,i) => list.add(new Option((i+1)+' / '+data.length+'　'+row.title)));
controls.forEach((button,i) => button.onclick = () => layout(i));
list.onchange = () => selectFrame(list.selectedIndex);
get('#back').onclick = () => selectFrame(list.selectedIndex-1);
get('#forward').onclick = () => selectFrame(list.selectedIndex+1);
get('#size').onclick = function() {
  this.setAttribute('aria-pressed',gallery.classList.toggle('pixels'));
};
document.addEventListener('keydown',event => {
  if (event.target === list || event.ctrlKey || event.altKey || event.metaKey) return;
  if (/^[0-3]$/.test(event.key)) layout(Number(event.key));
  if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
    event.preventDefault();
    selectFrame(list.selectedIndex + (event.key === 'ArrowLeft' ? -1 : 1));
  }
});
layout(0);
selectFrame(0);
</script>
</body>
</html>"""


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, default=DEFAULT, help="Directory containing frames/")
    build(args.parse_args().root)
