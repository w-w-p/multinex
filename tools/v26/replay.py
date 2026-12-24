"""YUYV replay on Jetson (TensorRT) or workstation (ORT). No PyTorch on the board."""

from pathlib import Path
import argparse
import json
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "orin_lijing_deploy"))
from infer_orin_v25 import TensorRTRunner
from v25_native1080p_mf import (
    Native1080P5FrameFusion,
    unpack_yuyv_planes,
    yuv422_planes_to_rgb,
)
from photometry import pack, finish, ramp
from quality import hq

cv2.setNumThreads(3)


class Ort:
    # Reuse the Jetson V25 preprocessing and reconstruction verbatim.
    infer_rgb_f32 = TensorRTRunner.infer_rgb_f32

    def __init__(self, path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 6
        self.session = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
        self.in_shape = self.session.get_inputs()[0].shape
        self.outputs = [a.name for a in self.session.get_outputs()]

    def _exec_raw(self, img):
        x = np.ascontiguousarray(img.transpose(2, 0, 1)[None] / 255.0, dtype=np.float32)
        values = self.session.run(None, {self.session.get_inputs()[0].name: x})
        return {k: y[0].transpose(1, 2, 0) for k, y in zip(self.outputs, values)}, None


def run(v26, one, fused=None, support=None, return_net=False):
    if fused is not None:
        # Use a smooth current-frame fallback when the registered local means disagree.
        delta = cv2.cvtColor(one - fused, cv2.COLOR_RGB2GRAY)
        motion = ramp((np.abs(cv2.blur(delta, (5, 5))) - 2.5) / 4.0)
        motion = cv2.dilate(motion, np.ones((5, 5), np.uint8))
        fused = fused + (one - fused) * motion[:, :, None]
        support = support * (1.0 - motion)
    x = pack(one, fused, support)
    if tuple(v26.in_shape) != (1, 7, 1088, 1920):
        raise ValueError(v26.in_shape)
    out, _ = v26._exec_raw(x)
    pred = out["output"]
    if not np.isfinite(pred).all():
        raise ArithmeticError("nonfinite model output")
    final = finish(pred * 255.0, one, fused)
    if return_net:
        return final, np.clip(255.0 * pred[:1080], 0.0, 255.0)
    return final


def save(folder, key, img):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (key + ".png")
    if not cv2.imwrite(
        str(path),
        np.rint(img[:, :, ::-1]).clip(0, 255).astype("uint8"),
        [cv2.IMWRITE_PNG_COMPRESSION, 2],
    ):
        raise IOError(path)


def compare(models, one, fused, support, single=True):
    v25, v26 = models
    v, net = run(v26, one, fused, support, True)
    result = {"raw": one, "v25": v25.infer_rgb_f32(fused)[0], "v26": v}
    result["hq"] = hq(one, fused, result["v25"], v, support)
    if single:
        result["v26single"] = run(v26, one)
        result["v26net"] = net
    return result


def replay(path, indices, out, models, video=None):
    raw = np.memmap(str(path), mode="r", dtype="uint8").reshape(-1, 1920 * 1080 * 2)
    fusion = Native1080P5FrameFusion(flow_preset="ultrafast", fast_orin=True)
    records = []
    if indices.start < 4 or indices.stop > len(raw):
        raise IndexError(indices)
    for i in indices:
        one = yuv422_planes_to_rgb(*unpack_yuyv_planes(raw[i]))
        fusion.reset()
        merged, info = fusion.fuse_burst_yuyv(raw[i - 4 : i + 1])
        support = np.clip((info["n_eff_map"] - 1) * 0.25, 0, 1)
        still = video is None or i in (59, 272, 351)
        results = compare(models, one, merged, support, single=still)
        name = ("f%03d" % i) if video is not None else path.stem
        stats = dict(key=name, frame=i, history=float(support.mean()))
        tiles = []
        for key, img in results.items():
            y = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            stats[key] = dict(mean=float(y.mean()), sat=float((y >= 250).mean()))
            if still:
                save(out / name, key, img)
            if video is not None and key in ("raw", "v25", "hq"):
                tile = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
                tile = np.ascontiguousarray(np.rint(tile[:, :, ::-1]).astype(np.uint8))
                title = {
                    "raw": "YUYV  1 frame",
                    "v25": "V25 Recon  5 frames",
                    "hq": "V26 HQ  5 frames",
                }[key]
                tile = cv2.copyMakeBorder(
                    tile, 38, 0, 0, 0, cv2.BORDER_CONSTANT, value=(26, 22, 18)
                )
                cv2.putText(
                    tile,
                    "%03d    " % i + title,
                    (16, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.67,
                    (235, 228, 222),
                    1,
                    cv2.LINE_AA,
                )
                tiles.append(tile)
        if video is not None:
            video.write(np.hstack(tiles))
        records.append(stats)
        if still or i % 10 == 0:
            print(
                name,
                "mean Y",
                *[round(stats[m]["mean"], 2) for m in results],
                flush=True,
            )
    return records


def main(args):
    runner = TensorRTRunner if args.trt else Ort
    models = (runner(str(args.baseline)), runner(str(args.model)))
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    if args.cache:
        for folder in sorted((args.cache / "train").glob("pos08_*")):
            one, fused, support, gt = [
                np.load(folder / (k + ".npy")).astype(np.float32)
                for k in ["one", "five", "support", "gt"]
            ]
            results = compare(models, one, fused, support / 255.0)
            for key, img in dict(results, gt=gt).items():
                save(args.out / folder.name, key, img)
            print(folder.name, flush=True)
    if args.statics:
        sources = sorted(args.statics.glob("*.yuyv"))
        if len(sources) != 12:
            raise ValueError("expected 12 matching inputs")
        for path in sources:
            records.extend(replay(path, range(4, 5), args.out, models))
        (args.out / "static.json").write_text(json.dumps(records, indent=2))
    if args.lit:
        lit = []
        for path in sorted(args.lit.glob("video*.yuyv")):
            lit.extend(replay(path, range(4, 5), args.out, models))
        (args.out / "lit.json").write_text(json.dumps(lit, indent=2))
    if args.motion:
        records = []
        video = cv2.VideoWriter(
            str(args.out / "sequence.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            30.0,
            (1920, 398),
        )
        if not video.isOpened():
            raise IOError("video codec")
        try:
            for span in args.segments.split(","):
                a, b = map(int, span.split(":"))
                records.extend(
                    replay(args.motion, range(a, b), args.out, models, video)
                )
        finally:
            video.release()
        (args.out / "motion.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trt", action="store_true")
    p.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "orin_lijing_deploy/models/lijing_v25_core_960x544.onnx",
    )
    p.add_argument("--model", type=Path, default=ROOT / "experiments/v26/lab3/v26.onnx")
    p.add_argument("--cache", type=Path)
    p.add_argument("--statics", type=Path)
    p.add_argument("--lit", type=Path)
    p.add_argument("--motion", type=Path)
    p.add_argument("--segments", default="10:100,250:370")
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
