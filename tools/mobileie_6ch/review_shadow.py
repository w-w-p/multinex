"""Offline comparison of the garage floor and the dark area in Lijing camera 3."""

import argparse
import base64
import json
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .review_retrain import title
else:
    from review_retrain import title


DEFAULT = Path(__file__).resolve().parents[2] / "video_outputs/mobileie_6ch_shadow_20261222"
IMAGES = ("input", "stage4", "retrained", "shadow")
METHOD = {"stage4": "Stage4", "retrained": "Retrained", "shadow": "Optimized"}
# Coordinates are in the unpadded RGB image. Keep the entire highlighted area
# and surrounding landmarks, without any overlay on the compared pixels.
CASES = (
    ("000165", "ET    /    000165    /    Garage floor", (48, 240, 912, 744)),
    ("extreme3", "Lijing    /    Camera 3    /    Extreme low light", (32, 18, 896, 522)),
)


def collect(root):
    scenes = {}
    for entry in sorted((root / "frames").iterdir()):
        paths = {name: entry / f"{name}.png" for name in IMAGES}
        if not all(p.is_file() for p in paths.values()):
            continue
        sizes = set()
        for path in paths.values():
            with Image.open(path) as frame:
                sizes.add(frame.size)
        if len(sizes) != 1:
            raise ValueError(f"{entry.name} 的四张图尺寸不一致")
        scenes[entry.name] = paths
    cases = []
    for pattern, caption, bounds in CASES:
        key = next((k for k in scenes if k == pattern or k.startswith(pattern + "_")), None)
        if key is None:
            raise ValueError(f"缺少重点案例 {pattern} 的完整四张 PNG")
        cases.append((key, caption, bounds))
    return scenes, cases


def montage(scenes, cases, *, full=False):
    """Copy each RGB crop or full frame at native size; text stays in the margin."""
    methods = list(METHOD) if full else ["retrained", "shadow"]
    rows = []
    for key, caption, box in cases:
        tiles = []
        for method in methods:
            with Image.open(scenes[key][method]) as frame:
                if full:
                    picture = frame.convert("RGB")
                else:
                    if box[2] > frame.width or box[3] > frame.height:
                        raise ValueError(f"{key} 尺寸小于预设观察区域")
                    picture = frame.crop(box).convert("RGB")
                tiles.append(picture)
        rows.append((caption, tiles))

    margin, gap, bar = 18, 16, 54
    width = max(row[0].width for _, row in rows)
    height = sum(row[0].height + bar + margin for _, row in rows)
    board = Image.new("RGB", (2 * margin + width * len(methods) + gap * (len(methods) - 1), height), "#111519")
    pen = ImageDraw.Draw(board)
    heading = ImageFont.truetype("DejaVuSans-Bold.ttf", 25)
    label = ImageFont.truetype("DejaVuSans.ttf", 21)
    y = 0
    for caption, tiles in rows:
        for j, (method, tile) in enumerate(zip(methods, tiles)):
            x = margin + j * (width + gap)
            pen.text((x, y + bar // 2), METHOD[method], fill="#f2f4f6", font=heading, anchor="lm")
            pen.text((x + width, y + bar // 2), caption, fill="#b8c3cd", font=label, anchor="rm")
            board.paste(tile, (x, y + bar))
        y += bar + tiles[0].height + margin
    return board


def region_comparison(scenes, cases):
    """Show the exact measured rectangles, with nearest-neighbor zoom for the smaller one."""
    bounds = [(127, 440, 890, 705), (88, 260, 422, 420)]
    specs = [("Garage floor   /   1x", 1), ("Lijing camera 3   /   2x", 2)]
    board = Image.new("RGB", (3 * 763 + 4 * 16, 265 + 320 + 2 * 68 + 16), "#111519")
    pen = ImageDraw.Draw(board)
    heading = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
    label = ImageFont.truetype("DejaVuSans.ttf", 22)
    top = 0
    for (key, _, _), box, (caption, zoom) in zip(cases, bounds, specs):
        for col, (method, name) in enumerate(METHOD.items()):
            with Image.open(scenes[key][method]) as im:
                tile = im.crop(box).convert("RGB")
            if zoom > 1:
                tile = tile.resize((tile.width * zoom, tile.height * zoom), Image.Resampling.NEAREST)
            x = 16 + col * (763 + 16) + (763 - tile.width) // 2
            pen.text((x, top + 35), name, font=heading, fill="#f2f4f6", anchor="lm")
            pen.text((x + tile.width, top + 35), caption, font=label, fill="#b8c3cd", anchor="rm")
            board.paste(tile, (x, top + 68))
        top += tile.height + 68
    return board


def html(root, scenes, keys, *, portable=False):
    def uri(path):
        if portable:
            return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        return quote(path.relative_to(root).as_posix())

    data = [{"id": k, "scene": title(k), "src": [uri(scenes[k][name]) for name in IMAGES]} for k in keys]
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return PAGE.replace("@@DATA@@", payload)


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MobileIE-6Ch · 暗区同帧对照</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;background:#111519;color:#f2f4f6;font:15px/1.5 system-ui,sans-serif}
body{max-width:1992px;padding:20px clamp(10px,2vw,28px);margin:auto}
h1{font-size:clamp(20px,2vw,27px);margin:0}
nav,section,figcaption,footer{display:flex;align-items:center;gap:6px}
nav,footer,figcaption{justify-content:space-between}
nav,footer{flex-wrap:wrap}
nav{gap:10px;margin:12px 0;padding:12px 0;border-block:1px solid #35414a}
button,select{background:#1a2228;color:inherit;font:inherit;border:1px solid #45515c;border-radius:6px;padding:6px 11px;cursor:pointer}
button:hover,select:hover{border-color:#b2dece}
button[aria-pressed=true]{background:#b2dece;color:#172925;border-color:transparent}
section:first-child{flex:1 1 330px;min-width:0}
select{flex:1;min-width:0;max-width:390px}
main{display:flex;justify-content:center;gap:14px}
figure{margin:0;min-width:0;flex:1;max-width:960px}
figcaption{font-weight:600;margin-bottom:8px}
a{color:#b2dece;font-size:13px;font-weight:400;text-decoration:none}
a:hover{text-decoration:underline}
.frame{overflow:auto}
img{display:block;margin:auto;max-width:100%;height:auto;max-height:max(320px,calc(100vh - 210px))}
.native .frame{max-height:74vh}
.native img{max-height:none;max-width:none}
footer{margin-top:12px;color:#b8c3cd;font-size:13px;overflow-wrap:anywhere}
@media(max-width:660px){body{padding-top:12px;font-size:14px}button,select{padding:5px 7px}main{gap:6px}figcaption,a{font-size:12px}}
</style>
</head>
<body>
<h1>MobileIE-6Ch · 暗区同帧对照</h1>
<nav aria-label="同帧对照">
  <section><button id="prev" aria-label="上一组">←</button><select aria-label="选择场景"></select><button id="next" aria-label="下一组">→</button></section>
  <section id="modes"><button>并排</button><button>输入</button><button>Stage4</button><button>上轮</button><button>新版</button></section>
  <button id="zoom" aria-pressed="false">原尺寸 1:1</button>
</nav>
<main></main>
<footer><span id="source"></span><span>← → 换组　0 并排　1 输入　2 Stage4　3 上轮　4 新版</span></footer>
<script>
const frames = @@DATA@@;
const $ = s => document.querySelector(s);
const menu = $('select'), gallery = $('main'), modes = [...$('#modes').children];
const panes = ['输入','Stage4','上轮重训','本轮优化'].map(label => {
  const panel = document.createElement('figure');
  panel.innerHTML = '<figcaption><span></span><a>下载 PNG</a></figcaption><div class="frame"><img></div>';
  panel.querySelector('span').textContent = label;
  gallery.append(panel);
  const link = panel.querySelector('a');
  link.setAttribute('aria-label','下载' + label + ' PNG');
  return {panel,link,label,box:panel.querySelector('.frame'),img:panel.querySelector('img')};
});
function layout(mode) {
  const box = panes.find(p => !p.panel.hidden).box;
  const position = [box.scrollLeft,box.scrollTop];
  modes.forEach((b,i) => b.setAttribute('aria-pressed',i === mode));
  panes.forEach(({panel},i) => panel.hidden = mode ? i !== mode-1 : i < 2);
  panes.forEach(p => p.box.scrollTo(...position));
}
for (const i of [2,3]) {
  const a = panes[i], b = panes[5-i];
  a.box.onscroll = () => {
    if (!a.panel.hidden && !b.panel.hidden) b.box.scrollTo(a.box.scrollLeft,a.box.scrollTop);
  };
}
function selectGroup(n) {
  menu.selectedIndex = (n + frames.length) % frames.length;
  const row = frames[menu.selectedIndex];
  $('#source').textContent = row.id;
  panes.forEach(({img,link,label,box},i) => {
    box.scrollTo(0,0);
    img.alt = row.scene + ' · ' + label;
    img.src = link.href = row.src[i];
    link.download = row.id + '_' + ['input','stage4','retrained','shadow'][i] + '.png';
  });
}
panes[3].img.onload = function() {
  $('#source').textContent = frames[menu.selectedIndex].id + '  ·  ' + this.naturalWidth + ' × ' + this.naturalHeight;
};
frames.forEach((f,i) => menu.add(new Option((i+1)+' / '+frames.length+'　'+f.scene)));
modes.forEach((b,i) => b.onclick = () => layout(i));
menu.onchange = () => selectGroup(menu.selectedIndex);
$('#prev').onclick = () => selectGroup(menu.selectedIndex-1);
$('#next').onclick = () => selectGroup(menu.selectedIndex+1);
$('#zoom').onclick = function() { this.setAttribute('aria-pressed',gallery.classList.toggle('native')); };
document.addEventListener('keydown',e => {
  if (e.target === menu || e.ctrlKey || e.altKey || e.metaKey) return;
  if (/^[0-4]$/.test(e.key)) layout(Number(e.key));
  if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
    e.preventDefault();
    selectGroup(menu.selectedIndex + (e.key === 'ArrowLeft' ? -1 : 1));
  }
});
layout(0);
selectGroup(0);
</script>
</body>
</html>"""


def build(root):
    scenes, cases = collect(root)
    preview = [key for key, _, _ in cases]
    ordered = preview + [k for k in scenes if k not in preview]
    montage(scenes, cases).save(root / "preview.png")
    montage(scenes, cases, full=True).save(root / "three_models.png")
    region_comparison(scenes, cases).save(root / "roi_compare.png")
    (root / "index.html").write_text(html(root, scenes, ordered), encoding="utf-8")
    (root / "preview.html").write_text(html(root, scenes, preview, portable=True), encoding="utf-8")
    print(f"{len(ordered)} 组对照，独立预览包含 {', '.join(preview)}。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    build(parser.parse_args().root)
