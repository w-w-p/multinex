"""Evaluate both V26.1 runs using the same valid regions, dark holdout and lit reference."""

import argparse
from pathlib import Path
import csv
import json
import cv2
import numpy as np
from prepare_full import ROOT, SOURCE, PAIRS, source_file
from score import read, measure, slat_contrast_sigma, to_y, band
from run_jetson import decode_file
from texture_quality import recover
from replay import save


def hp(y):
    return y - cv2.GaussianBlur(y, (21, 21), 2.4)


def cc(a, b):
    x = a.ravel() - a.mean()
    y = b.ravel() - b.mean()
    return float(x @ y / max(1e-10, np.sqrt((x @ x) * (y @ y))))


def dump(path, rows):
    with path.open("w", newline="") as dest:
        w = csv.DictWriter(dest, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(args):
    out = args.out
    reg = json.loads(
        (ROOT / "video_outputs/isx031_static_check/registration.json").read_text()
    )
    assert len(reg) == 12
    rows = []
    regions = []
    parity = []
    for key, warp in reg.items():
        first, second = args.base / key, out / key
        assert np.array_equal(read(first / "raw.png"), read(second / "raw.png"))
        src = (
            args.staged / (key + ".yuyv")
            if args.staged
            else source_file(args.source, key, "off")
        )
        frames = decode_file(src).reshape(64, 1080, 1920, 2)[:, :, :, 0]
        assert np.abs(frames[4] - to_y(read(first / "raw.png"))).mean() < 0.6
        y5 = frames[:5].mean(0, dtype="f")
        independent = frames[8:].mean(0, dtype="f")
        g = read(first / "gt.png")
        m = cv2.imread(str(PAIRS / "val/mask" / (key + ".png")), 0)
        m = cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST)
        m = cv2.warpAffine(
            m,
            np.array(warp, dtype="f"),
            (1920, 1080),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        )
        m = cv2.erode(m, np.ones((19, 19), "uint8")) > 127
        gy = to_y(g)
        flat = (
            m
            & (y5 < 25)
            & ((cv2.blur(gy * gy, (21, 21)) - cv2.blur(gy, (21, 21)) ** 2) < 6.25)
        )
        f2 = hp(independent)
        b2 = band(independent)
        spread = g.max(2) - g.min(2)
        for name in ["v261net", "v261", "hq261", "detail"]:
            for run, folder in [("before", first), ("after", second)]:
                if name == "detail":
                    target = (
                        out
                        / key
                        / ("detail.png" if run == "after" else "detail_old.png")
                    )
                    rgb = read(folder / "hq261.png")
                    raw = decode_file(src)[:5]
                    im = np.rint(recover(raw, rgb))
                    if run == "after" and not target.is_file():
                        raise FileNotFoundError(f"missing device output {target}")
                    if target.is_file():
                        if np.abs(read(target) - im).max() > 1:
                            raise ValueError(f"detail mismatch {target}")
                        im = read(target)
                    else:
                        save(target.parent, target.stem, im)
                else:
                    im = read(folder / (name + ".png"))
                vals = measure(im, g, m, flat, m & (spread < 10), m & (spread > 30))
                y = to_y(im)
                b = band(y)
                vals.update(
                    dark_hp=cc(hp(y)[m], f2[m]),
                    dark_band=cc(b[m], b2[m]),
                    flat_std=hp(y)[flat].std(),
                )
                rows.append(
                    dict(
                        view=key,
                        run=run,
                        model=name,
                        **{k: None if v is None else float(v) for k, v in vals.items()},
                    )
                )
                if run == "after" and args.ort:
                    err = np.abs(im - read(args.ort / key / (name + ".png")))
                    parity.append(
                        dict(
                            view=key,
                            model=name,
                            mean=float(err.mean()),
                            p99=float(np.percentile(err, 99)),
                            maximum=float(err.max()),
                        )
                    )
                if key == "office_02__pos01_20261212_194653_v0":
                    for region, roi in [
                        ("blinds", (140, 534, 208, 664)),
                        ("mesh", (340, 536, 430, 610)),
                    ]:
                        x1, y1, x2, y2 = roi
                        z = np.s_[y1:y2, x1:x2]
                        regions.append(
                            dict(
                                view=key,
                                run=run,
                                model=name,
                                region=region,
                                contrast_dn=float(slat_contrast_sigma(im, g, roi)),
                                dark_corr=cc(hp(y[z]), hp(independent[z])),
                                lit_corr=cc(hp(y[z]), hp(gy[z])),
                                mean_y=float(y[z].mean()),
                            )
                        )
                if key == "pos04_20261212_190612_v1":
                    for region, z in [
                        ("center", np.s_[795:966, 750:1150]),
                        ("wide", np.s_[745:1030, 500:1300]),
                        ("seam", np.s_[732:961, 1130:1516]),
                    ]:
                        regions.append(
                            dict(
                                view=key,
                                run=run,
                                model=name,
                                region=region,
                                contrast_dn=None,
                                dark_corr=cc(b[z], b2[z]),
                                lit_corr=cc(b[z], band(gy)[z]),
                                mean_y=float(y[z].mean()),
                            )
                        )
        print("ok", key, flush=True)
    dump(out / "per_view.csv", rows)
    dump(out / "regions.csv", regions)
    if parity:
        dump(out / "onnx_parity.csv", parity)
    summary = {}
    for name in ["v261net", "v261", "hq261", "detail"]:
        values = {}
        for run in ["before", "after"]:
            table = [r for r in rows if r["run"] == run and r["model"] == name]
            assert len(table) == 12
            values[run] = {
                k: np.array([r[k] for r in table], dtype=float) for k in vals
            }
            summary[run + "_" + name] = {
                k: round(float(np.nanmean(v)), 6) for k, v in values[run].items()
            }
            summary[run + "_" + name].update(
                {
                    r["region"]: round(
                        r["contrast_dn"]
                        if r["contrast_dn"] is not None
                        else r["dark_corr"],
                        5,
                    )
                    for r in regions
                    if r["run"] == run and r["model"] == name
                }
            )
        summary["wins_" + name] = {
            k: int(np.sum(func(values["after"][k], values["before"][k])))
            for k, func in [
                ("psnr", np.greater),
                ("ssim", np.greater),
                ("hpNCC", np.greater),
                ("dark_hp", np.greater),
                ("dark_band", np.greater),
                ("flat_band_dn", np.less),
                ("flat_std", np.less),
                ("chroma_mae", np.less),
            ]
        }
    assert abs(summary["before_hq261"]["hpNCC"] - 0.42052) < 0.0003
    original = {
        r["view"]: r for r in rows if r["run"] == "before" and r["model"] == "hq261"
    }
    final = {
        r["view"]: r for r in rows if r["run"] == "after" and r["model"] == "detail"
    }
    assert original.keys() == final.keys()
    summary["wins_detail_vs_original_hq"] = {
        k: sum(
            final[v][k] > original[v][k] if higher else final[v][k] < original[v][k]
            for v in original
        )
        for k, higher in [
            ("psnr", True),
            ("ssim", True),
            ("hpNCC", True),
            ("dark_hp", True),
            ("dark_band", True),
            ("flat_band_dn", False),
            ("flat_std", False),
            ("chroma_mae", False),
        ]
    }
    check_replay(args, summary)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(summary)


def check_replay(args, summary):
    out = args.out
    if (out / "video1").exists():
        for k in ["video1", "video3"]:
            raw = read(out / k / "raw.png")
            assert np.array_equal(raw, read(out / k / "hq261.png"))
            assert np.array_equal(raw, read(out / k / "detail.png"))
            assert np.array_equal(raw, read(args.base / k / "hq261.png"))
            assert np.array_equal(raw, read(args.base / k / "raw.png"))
    if (out / "motion.json").exists():
        log = json.loads((out / "motion.json").read_text())
        starts = (44, 151, 257, 336) if (out / "f166").exists() else (44, 257, 336)
        assert [r["tag"] for r in log] == [
            "f%03d" % i for start in starts for i in range(start, start + 30)
        ]
        for key in ("f059", "f272", "f351"):
            for previous, local in [
                ("raw", "raw"),
                ("hq261", "before"),
                ("v261net", "before_net"),
            ]:
                np.testing.assert_array_equal(
                    read(out / key / (local + ".png")),
                    read(args.base / key / (previous + ".png")),
                )
        changed = [r for r in log if r["detail_change"] > 0]
        for r in log:
            if r["median_y"] >= 34:
                assert r["detail_change"] == 0
        if (out / "f166").exists():
            frame = next(r for r in log if r["tag"] == "f166")
            delta = np.abs(read(out / "f166/detail.png") - read(out / "f166/hq261.png"))
            np.testing.assert_allclose(delta.mean(), frame["detail_change"], atol=1e-4)
        summary["motion"] = dict(
            frames=len(log),
            max_support_delta=max(r["max_support_shift"] for r in log),
            median_y_range=[
                min(r["median_y"] for r in log),
                max(r["median_y"] for r in log),
            ],
            frames_with_extra_correction=len(changed),
            mean_correction_dn=float(np.mean([r["detail_change"] for r in changed]))
            if changed
            else 0.0,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, default=ROOT / "video_outputs/v261_lab")
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--staged", type=Path)
    p.add_argument("--ort", type=Path)
    evaluate(p.parse_args())
