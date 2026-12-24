"""Aggregate measurements from finished runs. Do not select weights from test images."""

import json
import csv
import os
from pathlib import Path
from statistics import mean
from gallery import OUT, DETAILS, TITLES, TAGS

RUN = Path("experiments/sid_study")
NAMES = {
    "one": "单帧直接提亮",
    "avg": "五帧平均提亮",
    "mx1_0": "Multinex 单帧 · 训练前",
    "mx5_0": "Multinex 五帧均值 · 训练前",
    "v5_0": "V26.1 五帧 · 训练前",
    "mx1_40": "Multinex 单帧",
    "mx5_40": "Multinex 五帧均值",
    "v5_40": "V26.1 五帧",
}
CORE = ["mx1_40", "mx5_40", "v5_40"]
OTHERS = ["mx5_8", "mx5_20", "v5_8", "v5_20"]
FIELDS = [
    "psnr",
    "ssim",
    "hp_corr",
    "corr4",
    "hp_scale",
    "hp_gain",
    "mae_dn",
    "flat_dn",
    "flat_gt_dn",
]


def write(fn, rows):
    with (OUT / fn).open("w", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_train(tag):
    cfg = json.loads((RUN / tag / "config.json").read_text())
    rows = [
        json.loads(r) for r in (RUN / tag / "metrics.jsonl").read_text().splitlines()
    ]
    assert cfg["steps"] == rows[-1]["step"]
    assert cfg["batch"] == 8 and cfg["target"] == [30.0, 0.9, 0.8]
    best = max(rows, key=lambda r: r["score"])
    assert best["best"]
    return rows, best


def aggregate():
    history, summary, per_scene, effect = [], [], [], []
    logs = {}
    for tag in [*CORE, *OTHERS]:
        rows, best = read_train(tag)
        history.extend(dict(model=tag, **r) for r in rows)
        logs[tag] = rows
    for tag in [*NAMES, *OTHERS]:
        rows = json.loads((RUN / f"test_{tag}.json").read_text())
        assert len(rows) == 10 and {r["scene"] for r in rows} == set(DETAILS)
        per_scene.extend(rows)
        s = {k: mean(r[k] for r in rows) for k in FIELDS}
        log = logs.get(tag, [])
        best = max(log, key=lambda x: x["score"]) if log else {}
        summary.append(
            dict(
                model=tag,
                unique_gt=best.get("unique_gt", 0),
                unique_short=best.get("unique_short", 0),
                best_step=best.get("step", 0),
                patches=best.get("tiles", 0),
                best_train_s=best.get("train_seconds", 0),
                best_wall_s=best.get("wall_seconds", 0),
                all_train_s=log[-1]["train_seconds"] if log else 0,
                all_wall_s=log[-1]["wall_seconds"] if log else 0,
                pass_count=sum(r["near_gt"] for r in rows),
                **s,
            )
        )
    for name in ["mx5", "v5"]:
        for n in [8, 20, 40]:
            row = next(r for r in logs[f"{name}_{n}"] if r["step"] == 1500)
            assert row["unique_short"] == 5 * n and row["unique_gt"] == n
            effect.append(dict(model=name, scenes=n, **row))
    write("summary.csv", summary)
    write("by_scene.csv", per_scene)
    write("training.csv", history)
    write("data_effect.csv", effect)
    return {row["model"]: row for row in summary}, per_scene, logs, effect


def plot(logs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_manager.fontManager.addfont(os.environ["SID_FONT"])
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(
                fname=os.environ["SID_FONT"]
            ).get_name(),
            "axes.unicode_minus": False,
            "font.size": 11,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), dpi=135)
    colors = ["#a8650b", "#028675", "#305bbb"]
    for ax, key, lim, label in zip(
        axes,
        ["psnr", "ssim", "hp_corr"],
        [30, 0.9, 0.8],
        ["整体接近度   PSNR / dB", "结构相似度   SSIM", "细纹相关性"],
    ):
        ax.set_title(label, loc="left", pad=10, fontsize=13)
        ax.axhline(lim, linestyle="--", color="#8799a9", linewidth=1)
        ax.set_ylim(
            (
                dict(psnr=13, ssim=0.49, hp_corr=0.36)[key],
                lim + (0.8 if key == "psnr" else 0.03),
            )
        )
        for tag, color in zip(CORE, colors):
            rows = logs[tag]
            ax.plot(
                [r["step"] for r in rows],
                [r[key] for r in rows],
                ".-",
                label=NAMES[tag],
                color=color,
                lw=1.8,
            )
            b = max(rows, key=lambda a: a["score"])
            ax.scatter(
                [b["step"]],
                [b[key]],
                marker="o",
                s=85,
                color="white",
                zorder=4,
                edgecolor=color,
                linewidth=2,
            )
        ax.grid(axis="y", color="#e4e8ee")
        ax.tick_params(axis="both", length=0, pad=6)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.set_xlabel("训练步数")
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.16, top=0.73, wspace=0.22)
    fig.text(0.025, 0.91, "40 个训练场景    /    6 个验证场景的固定裁块", size=17)
    fig.text(
        0.025,
        0.829,
        "空心圆标记综合分最高的权重。灰色虚线为本次设定的参考线。",
        color="#50627a",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        bbox_to_anchor=(0.995, 0.95),
        loc="upper right",
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "curves.png")
    plt.close(fig)


def html(s, per_scene):
    def scores(r):
        return f"<td>{r['psnr']:.2f}</td><td>{r['ssim']:.3f}</td><td>{r['hp_corr']:.3f}</td><td>{r['corr4']:.3f}</td>"

    lines = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SID Sony · 纹理对照</title>
<style>body{margin:auto;max-width:1360px;padding:28px 3%;background:#101824;color:#ecf1fb;font-family:system-ui,sans-serif;line-height:1.62}h1{font-size:clamp(23px,3.5vw,42px);margin:10px 0}h2{font-size:22px}p,small{color:#becde0}b{color:#5acbbb}a{color:#90c7ff;text-decoration:none}a:hover{text-decoration:underline}nav{display:flex;gap:10px 18px;flex-wrap:wrap}img{max-width:100%;height:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{padding:9px;text-align:right;border-bottom:1px solid #36445a}td:first-child,th:first-child{text-align:left}th{color:#acc0da}section{margin:25px 0;padding:15px 0;border-top:1px solid #374355}summary{cursor:pointer;color:#90c7ff;padding:10px 0}figure{margin:0;min-width:260px}figure img{display:block;margin:8px 0;width:100%}.strip{display:grid;grid-template-columns:repeat(5,minmax(260px,1fr));gap:8px;overflow-x:auto}header{color:#71d7ca;letter-spacing:1px;font-size:14px}.table{overflow-x:auto}.compare{position:relative;display:block;width:min(100%,960px);cursor:crosshair}.compare img{width:100%;display:block;image-rendering:pixelated}.compare .over{position:absolute;inset:0;opacity:0}.compare:hover .over,.compare:focus .over{opacity:1}</style><body id="top">
<header>SID SONY　/　RTX 5090　/　10 个独立测试场景</header><h1>提亮以后，细节还剩多少？</h1>
<p>40 个场景训练，6 个场景选权重。每个场景用 5 张真实短曝光和 1 张长曝光。三组均使用同一套 RAW 开发，整图为 2128 × 1424。点击裁块打开原比例 PNG。</p>
<nav><a href="five_frames.png">看五帧对照</a><a href="texture.png">文字与网格</a><a href="texture_more.png">树叶与小字</a><a href="texture_night.png">暗处桌椅</a><a href="curves.png">验证曲线</a><a href="summary.csv">统计表</a><a href="by_scene.csv">逐图数据</a></nav>
<div class="table"><table><thead><tr><th>测试均值</th><th>选中步数</th><th>训练至此</th><th>PSNR</th><th>SSIM</th><th>细纹相关</th><th>粗纹相关</th><th>达标场景</th></tr></thead><tbody>"""
    ]
    for t in ["avg", *CORE]:
        r = s[t]
        cost = f"{r['best_train_s']:.1f} 秒" if t != "avg" else "—"
        lines.append(
            f"<tr><td>{NAMES[t]}</td><td>{r['best_step'] or '—'}</td><td>{cost}</td>{scores(r)}<td>{r['pass_count']} / 10</td></tr>"
        )
    lines.append(
        """</tbody></table></div><p>本次参考线要求 PSNR ≥ 30 dB、SSIM ≥ 0.90、细纹相关 ≥ 0.80 同时成立。相关值最高为 1，不等同于纹理保留百分比。粗纹先做 4 × 4 平均降采样。场景标签中的倍数为长短曝光时间比。</p><nav>"""
    )
    lines.extend(
        f'<a href="#s{scene}">{scene} {title}</a>'
        for scene, (title, x, y) in DETAILS.items()
    )
    lines.append("</nav>")
    for scene, (title, x, y) in DETAILS.items():
        r = {row["model"]: row for row in per_scene if row["scene"] == scene}
        folder = f"full/{scene}/"
        lines.append(
            f"""<section id="s{scene}"><header>{scene}　/　{r["avg"]["ratio"]:.0f}×</header><h2>{title}</h2><div class="strip">"""
        )
        for tag, heading in zip(TAGS, TITLES):
            note = (
                f"整图 {r[tag]['psnr']:.2f} dB · 细纹 {r[tag]['hp_corr']:.3f}"
                if tag != "gt"
                else "长曝光参考"
            )
            lines.append(
                f'<figure>{heading}<a href="{folder}{tag}.png"><img loading="lazy" width="480" height="320" src="crop/{scene}_{tag}.png" alt="{title} {heading}"></a><small>{note}</small></figure>'
            )
        lines.append(
            f'''</div><details><summary>查看整张画面和训练前的效果</summary><img loading="lazy" src="scenes/{scene}.jpg" width="1616" height="906" alt="全图对比"><nav><a href="{folder}dark.png">原始短曝光显示</a><a href="{folder}one.png">单帧直接提亮</a>'''
        )
        for t in ["mx1_0", "mx5_0", "v5_0"]:
            lines.append(f'<a href="{folder}{t}.png">{NAMES[t]}</a>')
        lines.append(
            "</nav></details><details><summary>局部放大两倍，移入或轻点图片查看同位置 GT</summary>"
        )
        for tag in ["mx5_40", "v5_40"]:
            lines.append(
                f'<p>{NAMES[tag]}　/　GT</p><div tabindex="0" class="compare"><img loading="lazy" src="crop/{scene}_{tag}.png" alt="{NAMES[tag]}"><img loading="lazy" class="over" src="crop/{scene}_gt.png" alt="GT"></div>'
            )
        lines.append('</details><a href="#top">返回顶部 ↑</a></section>')
    lines.append(
        '<p>数据源为 <a href="https://github.com/cchen156/Learning-to-See-in-the-Dark">Chen 等人的 SID</a>。本页为自选子集实验，未使用丽景图像或 Orin 后处理。</p></body></html>'
    )
    (OUT / "index.html").write_text("\n".join(lines))


if __name__ == "__main__":
    summary, per_scene, logs, effect = aggregate()
    plot(logs)
    html(summary, per_scene)
