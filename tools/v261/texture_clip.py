"""Compare previous HQ with the texture preset on identical motion and static inputs."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from runtime import render
from texture_quality import render_texture, recover
from replay import TensorRTRunner, save
from run_jetson import decode_file, measure


def tile(img, title):
    small = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
    bgr = np.rint(small[:, :, ::-1]).clip(0, 255).astype("uint8")
    panel = cv2.copyMakeBorder(
        bgr, 38, 0, 0, 0, cv2.BORDER_CONSTANT, value=(36, 26, 18)
    )
    cv2.putText(
        panel,
        title,
        (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (165, 230, 180),
        1,
        cv2.LINE_AA,
    )
    return panel


def finalize_stills(args):
    for folder in [args.statics, args.lit]:
        for src in sorted(folder.glob("*.yuyv")):
            path = args.out / src.stem
            rgb = cv2.imread(str(path / "hq261.png"))
            if rgb is None:
                raise FileNotFoundError(path)
            raw = decode_file(src)[:5]
            base = rgb[:, :, ::-1].astype("f")
            value = recover(raw, base)
            save(path, "detail", value)
            if folder == args.lit:
                assert np.array_equal(value, base)


def video(args):
    cv2.setNumThreads(3)
    path = args.out
    path.mkdir(exist_ok=True, parents=True)
    if args.finalize_stills and not args.dim:
        finalize_stills(args)
    baseline = TensorRTRunner(str(args.baseline))
    net = TensorRTRunner(str(args.engine))
    prior = TensorRTRunner(str(args.prior))
    capture = decode_file(args.motion)
    log = []
    writer = cv2.VideoWriter(
        str(path / "movement_jetson.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30,
        (1920, 398),
    )
    if not writer.isOpened():
        raise OSError("video codec error")
    try:
        for start in (151,) if args.dim else (44, 151, 257, 336):
            for i in range(start, start + 30):
                raw = capture[i - 4 : i + 1]
                images, w = render_texture(net, raw, prior)
                old, w0 = render(baseline, raw, prior)
                views = {
                    "raw": images["raw"],
                    "before": old["hq261"],
                    "after": images["detail"],
                }
                key = "f%03d" % i
                if i in (59, 166, 272, 351):
                    for name, value in images.items():
                        save(path / key, name, value)
                    save(path / key, "before", old["hq261"])
                    save(path / key, "before_net", old["v261net"])
                row = measure(key, views, w)
                if start == 151:
                    err = np.abs(np.rint(images["detail"]) - np.rint(images["hq261"]))
                    row["changed_pixel_fraction"] = float((err.max(2) > 0).mean())
                    row["p99_change_dn"] = float(np.percentile(err, 99))
                row["detail_change"] = float(
                    np.abs(np.rint(images["detail"]) - np.rint(images["hq261"])).mean()
                )
                row["median_y"] = float(
                    np.median(raw[-1].reshape(1080, 1920, 2)[::8, ::8, 0])
                )
                row["max_support_shift"] = float(np.abs(w - w0).max())
                log.append(row)
                panels = [
                    tile(views[name], key + "    " + name2)
                    for name, name2 in [
                        ("raw", "YUYV  1 frame"),
                        ("before", "V26.1 HQ  previous"),
                        ("after", "V26.1 HQ  texture"),
                    ]
                ]
                writer.write(np.hstack(panels))
                if i % 10 == 0:
                    print(key, flush=True)
    finally:
        writer.release()
    (path / "motion.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    home = Path.home()
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument(
        "--prior",
        type=Path,
        default=home
        / "lijing_lowlight_orin_v25/models/lijing_v25_core_960x544_fp16.engine",
    )
    p.add_argument(
        "--motion",
        type=Path,
        default=home / "lijing_lowlight_orin_v25/lab_test_live/video0_lab_test.yuyv",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--statics", type=Path, default=home / "v25_lab_20261215_01/replay/off"
    )
    p.add_argument(
        "--lit", type=Path, default=home / "v25_lab_20261215_01/captures/sceneA"
    )
    p.add_argument("--clip-only", dest="finalize_stills", action="store_false")
    p.add_argument(
        "--dim",
        action="store_true",
        help="Replay the dimmest 30-frame interval separately",
    )
    video(p.parse_args())
