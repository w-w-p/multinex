"""Check the last one-factor change on fixed samples, plus the same raw motion clips for all arms."""

import argparse
from pathlib import Path
import csv
import json
import cv2
import numpy as np
import torch
from eval_order import ROOT, OUT, data, metric, samples, get_frames, save_csv, image, y
from matched_pipeline import run, load_net, all_stages, STAGES

DEST = OUT / "motion"
HISTORIC = ROOT / "video_outputs/lijing_factorial_20261220/motion/run.json"


def static(net):
    with (OUT / "texture/per_view.csv").open(encoding="utf-8-sig") as fp:
        anchor = {
            (r["scene"], r["view"], int(r["start"])): r
            for r in csv.DictReader(fp)
            if r["method"] == "texture"
        }
    result = []
    for scene, cam, start, f, g, mask, ref, r1, r2 in samples():
        for tag in ("texture", "motion", "fallback"):
            p = run(net, f, tag)
            v = metric(
                np.rint(p) if g is not None else p,
                ref,
                r1,
                r2,
                mask,
                g,
                scene == "extreme" and cam == "0",
            )
            old = anchor[scene, cam, start]
            assert int(old["valid_pairs"]) == v["valid_pairs"]
            if tag == "texture":
                for k in ("mean_y", "corr", "flat", "inverted"):
                    assert abs(v[k] - float(old[k])) < 1e-4
            if tag != "texture" and start == 0:
                image(OUT / scene / cam / (tag + ".png"), p)
            result.append(dict(scene=scene, view=cam, start=start, method=tag, **v))
    save_csv(DEST / "per_view.csv", result)
    summary = []
    for scene in ("extreme", "mid", "paired"):
        for name in ("texture", "motion", "fallback"):
            rs = [r for r in result if r["scene"] == scene and r["method"] == name]
            assert len(rs) == 12
            s = dict(scene=scene, method=name)
            for k in list(rs[0])[4:]:
                vals = [r[k] for r in rs if r[k] is not None]
                s[k] = float(np.mean(vals)) if vals else None
            s["max_shift_vs_texture"] = max(
                abs(r["mean_y"] - float(anchor[scene, r["view"], r["start"]]["mean_y"]))
                for r in rs
            )
            s["worst_corr_vs_texture"] = min(
                r["corr"] - float(anchor[scene, r["view"], r["start"]]["corr"])
                for r in rs
            )
            s["win_order_ok"] = sum(
                r["window"] > r["floor"] for r in rs if r["window"] is not None
            )
            summary.append(s)
    save_csv(DEST / "summary.csv", summary)
    print("static complete", flush=True)


def edge(a):
    return np.stack(
        [cv2.Sobel(a, -1, dx, dy, ksize=3) for dx, dy in ((1, 0), (0, 1))], axis=-1
    )


def moving(net, source):
    hist = json.loads(HISTORIC.read_text())
    mmap = np.memmap(source, dtype="uint8", mode="r").reshape(-1, 1080, 960, 4)
    assert len(mmap) in (136, 478)
    anchors = {}
    rows = []
    video = cv2.VideoWriter(
        str(DEST / "review.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1920, 1152)
    )
    assert video.isOpened()
    for j, (key, (left, top)) in enumerate(hist["roi_xy"].items()):
        center = int(key)
        index = center if len(mmap) == 478 else j * 34 + 19
        folder = DEST / f"f{center:03d}"
        roi = np.s_[top // 2 : (top + 405) // 2, left // 2 : (left + 565) // 2]
        first = index - 19
        clip = np.concatenate(
            [get_frames(mmap, first + start) for start in range(0, 30, 5)]
            + [get_frames(mmap, first + 29)[1:]]
        )
        assert len(clip) == 34
        ref = cv2.imread(
            str(ROOT / f"video_outputs/v262_lijing/clips/f{center:03d}/raw.png")
        )
        assert ref is not None
        err = float(
            np.abs(
                cv2.resize(
                    ref[:, :, ::-1].astype("f"),
                    (960, 540),
                    interpolation=cv2.INTER_AREA,
                )
                - clip[19]
            ).mean()
        )
        assert err < 0.6, (key, err)
        anchors[key] = err
        for t in range(4, 34):
            f = clip[t - 4 : t + 1]
            now = y(f[-1])
            history = y(f[:-1].mean(0))
            change = np.abs(cv2.blur(history - now, (5, 5)))[roi] >= 6
            rawedge = edge(cv2.GaussianBlur(now, (5, 5), 1.0))[roi]
            low_edge = change & (cv2.blur((rawedge**2).sum(2), (9, 9)) < 16**2)
            actual = all_stages(net, f)
            # Same last frame, zero history, same stages. This is a sensitivity proxy, not GT.
            repeat = np.repeat(f[-1:], 5, axis=0)
            none = all_stages(net, repeat)
            for method in ("motion", "fallback"):
                assert np.allclose(none["texture"], none[method], atol=1e-5)
            canvas = np.full((1152, 1920, 3), 20, np.uint8)
            for number, (label, im) in enumerate(
                [
                    ("A   Matched", actual["matched"]),
                    ("B   Light + detail", actual["texture"]),
                    ("C   Motion / direct", actual["motion"]),
                    ("D   Motion / filtered replacement", actual["fallback"]),
                ]
            ):
                line = (number // 2) * 576
                col = (number % 2) * 960
                canvas[line + 36 : line + 576, col : col + 960] = (
                    np.rint(im[:, :, ::-1]).clip(0, 255).astype("uint8")
                )
                cv2.putText(
                    canvas,
                    f"{label}    f{center + t - 19:03d}",
                    (col + 18, line + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.63,
                    (208, 234, 229),
                    1,
                    cv2.LINE_AA,
                )
            video.write(canvas)
            if t == 19:
                image(folder / "raw.png", f[-1])
            for name in STAGES:
                p = actual[name]
                assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 255
                if t == 19:
                    image(folder / (name + ".png"), p)
                difference = cv2.blur(y(p) - y(none[name]), (5, 5))[roi]
                grad = edge(cv2.GaussianBlur(y(p), (5, 5), 1.0))[roi]
                a = rawedge[change].astype("d")
                b = grad[change].astype("d")
                rows.append(
                    dict(
                        center=center,
                        frame=center + t - 19,
                        method=name,
                        pixels=int(change.sum()),
                        abs_history=float(abs(difference[change]).sum()),
                        ab=float((a * b).sum()),
                        aa=float((a * a).sum()),
                        bb=float((b * b).sum()),
                        flat=int(low_edge.sum()),
                        high_energy=float(
                            ((y(p) - cv2.blur(y(p), (5, 5)))[roi][low_edge] ** 2).sum()
                        ),
                    )
                )
        print("finished clip", key, flush=True)
    video.release()
    save_csv(DEST / "dynamic_frames.csv", rows)
    summaries = []
    for center in list(map(int, anchors)) + ["all"]:
        for name in STAGES:
            rs = [
                r
                for r in rows
                if r["method"] == name and (r["center"] == center or center == "all")
            ]

            def total(k):
                return sum(r[k] for r in rs)

            assert total("pixels") > 0
            summaries.append(
                dict(
                    center=center,
                    method=name,
                    frames=len(rs),
                    pixels=total("pixels"),
                    history_dn=total("abs_history") / total("pixels"),
                    edge_cos=total("ab") / np.sqrt(total("aa") * total("bb")),
                    flat_pixels=total("flat"),
                    flat_hp_rms=float(
                        np.sqrt(total("high_energy") / max(total("flat"), 1))
                    ),
                )
            )
    save_csv(DEST / "dynamic_summary.csv", summaries)
    meta = dict(
        source=str(source),
        sha256=data.sha(source),
        anchors_mae=anchors,
        record=str(HISTORIC.relative_to(ROOT)),
    )
    (DEST / "record.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    assert all(
        all(r["tests"].values())
        for r in json.loads((OUT / "texture/gates.json").read_text())
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = load_net()
    DEST.mkdir(exist_ok=True)
    if args.raw:
        moving(net, args.raw)
    else:
        static(net)
