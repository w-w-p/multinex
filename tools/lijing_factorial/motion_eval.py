"""Check real-history sensitivity of the five frozen Lijing networks.

Run in the 5090 training environment from the project root. Input is the original
478-frame file or the four 34-frame YUYV clips used by motion_lab.py. No online
capture, compressed preview, exposure matching, finish(), or motion GT is used.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
# Existing model code uses sibling imports.
# ruff: noqa: E402
sys.path[:0] = [
    str(ROOT / folder)
    for folder in (
        "tools/v262_lijing",
        "tools/v262",
        "tools/v261",
        "tools/v26",
        "orin_lijing_deploy",
        ".",
    )
]
from lab_model import Lab
from runtime import pack5


NAME = "lijing_factorial_20261220"
OUT = ROOT / "video_outputs" / NAME / "motion"
EXP = ROOT / "experiments"
CKPT = {"baseline": EXP / "v262_lijing/D/best.pt"}
CKPT.update({tag: EXP / NAME / tag / "last.pt" for tag in "ABCD"})
H, W = 1080, 1920
FRAME_BYTES = H * W * 2
# Zero-based current frames and exact 565x405 crops from gallery_lab.py.
CENTERS = {59: (766, 55), 166: (662, 126), 272: (1080, 16), 351: (632, 155)}


def load_models():
    models = {}
    hashes = {}
    for tag, path in CKPT.items():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = Lab(ck["calibration"], compact=ck["compact"])
        model.load_state_dict(ck["state"], strict=True)
        models[tag] = model.eval().cuda().to(memory_format=torch.channels_last)
        hashes[tag] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "step": ck.get("step"),
        }
    return models, hashes


def save(path, rgb):
    bgr = np.rint(rgb[:, :, ::-1]).clip(0, 255).astype(np.uint8)
    if not cv2.imwrite(str(path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(path)


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def y(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def smooth(plane):
    return cv2.blur(plane, (7, 7))


def check_anchor(key, one):
    path = ROOT / f"video_outputs/v262_lijing/clips/f{key:03d}/raw.png"
    ref = cv2.imread(str(path))
    if ref is None:
        raise FileNotFoundError(path)
    err = float(np.abs(ref[:, :, ::-1].astype("f") - one).mean())
    if err >= 0.6:
        raise ValueError(f"Unexpected input at f{key:03d}, anchor MAE {err:.3f} DN")
    return err


@torch.inference_mode()
def evaluate(raw_path, radius):
    n, remainder = divmod(raw_path.stat().st_size, FRAME_BYTES)
    if remainder or n not in (136, 478):
        raise ValueError("Expected 136 clipped or 478 original YUYV frames")
    raw = np.memmap(raw_path, mode="r", dtype=np.uint8, shape=(n, FRAME_BYTES))
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models, hashes = load_models()
    anchors = {}
    rows = []
    for j, (center, (left, top)) in enumerate(CENTERS.items()):
        dst = OUT / f"f{center:03d}"
        dst.mkdir(parents=True, exist_ok=True)
        roi = np.s_[top : top + 405, left : left + 565]
        for offset in range(-radius, radius + 1):
            frame = center + offset
            # Each packed clip starts 19 frames before the chosen anchor.
            index = frame if n == 478 else 34 * j + 19 + offset
            burst = raw[index - 4 : index + 1]
            one, gain, packed = pack5(burst)
            # Masks depend only on the raw crop. Limit classification of random noise
            # as movement with a 7x7 mean. Lighting changes also trigger this test.
            rgb = packed[roi].reshape(405, 565, 5, 3) / gain
            now = y(one[roi])
            diff = smooth(y(rgb[:, :, :4].mean(2)) - now)
            changed = np.abs(diff) >= 6
            avg5_delta = np.abs(0.8 * diff)
            if offset == 0:
                anchors[center] = check_anchor(center, one)
                save(dst / "raw.png", one)
                save(dst / "change_roi.png", np.repeat(changed[..., None], 3, 2) * 255)
            x = torch.from_numpy(packed).cuda().permute(2, 0, 1)[None] / 255
            x = x.contiguous(memory_format=torch.channels_last)
            # Counterfactual: same current image, same gains, no older content.
            repeat = (
                x[:, 12:]
                .repeat(1, 5, 1, 1)
                .contiguous(memory_format=torch.channels_last)
            )
            for tag, net in models.items():
                pred, fused, support = net(x)
                single = net(repeat)[0]

                def image(v):
                    return v[0, :, :H].permute(1, 2, 0).cpu().numpy() * 255

                output = image(pred)
                current = image(single)
                merged = image(fused)[roi] / gain
                s = support[0, 0, :H].cpu().numpy()[roi]
                if not all(np.isfinite(z).all() for z in (output, current, merged, s)):
                    raise ValueError(f"Nonfinite output in {tag}, frame {frame}")
                if offset == 0:
                    save(dst / f"{tag}.png", output)
                    save(dst / f"{tag}_current_roi.png", current[roi])
                out_delta = np.abs(smooth(y(output[roi]) - y(current[roi])))
                fused_delta = np.abs(smooth(y(merged) - now))
                active = int(changed.sum())
                row = dict(
                    center=center,
                    frame=frame,
                    model=tag,
                    changed_pixels=active,
                    changed_frac=float(changed.mean()),
                    roi_output_y=float(y(output[roi]).mean()),
                    roi_raw_y=float(now.mean()),
                    roi_support=float(s.mean()),
                )
                for name, plane in (
                    ("avg5_delta_dn", avg5_delta),
                    ("fused_delta_dn", fused_delta),
                    ("output_delta_dn", out_delta),
                    ("support", s),
                ):
                    row[name] = float(plane[changed].mean()) if active else None
                row["output_delta_p95_dn"] = (
                    float(np.percentile(out_delta[changed], 95)) if active else None
                )
                rows.append(row)
        print(f"f{center:03d} done", flush=True)
    write_csv(OUT / "frames.csv", rows)
    summary = []
    for center in CENTERS:
        for tag in models:
            group = [r for r in rows if r["center"] == center and r["model"] == tag]
            count = sum(r["changed_pixels"] for r in group)
            entry = dict(center=center, model=tag, changed_pixels=count)
            for field in (
                "avg5_delta_dn",
                "fused_delta_dn",
                "output_delta_dn",
                "support",
            ):
                entry[field] = (
                    sum(r["changed_pixels"] * (r[field] or 0) for r in group) / count
                    if count
                    else None
                )
            summary.append(entry)
    write_csv(OUT / "summary.csv", summary)
    info = dict(
        source=str(raw_path),
        source_frames=n,
        anchors_mae_dn=anchors,
        roi_xy=CENTERS,
        roi_wh=[565, 405],
        radius=radius,
        checkpoints=hashes,
        metrics="Changed pixels have |7x7 mean(previous four mean Y - current Y)| >= 6 DN. "
        "Summary means are weighted by changed pixel count. avg5_delta_dn and fused_delta_dn "
        "compare five-frame mean and fusion to current input, undoing RGB gains. "
        "output_delta_dn compares direct output to that model fed five copies of the current "
        "frame. All deltas take absolute values after 7x7 smoothing. Lower sensitivity "
        "does not prove fewer ghosts. Camera motion, light changes, noise suppression "
        "and lost contrast can affect the measures. No motion GT.",
    )
    (OUT / "run.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("/tmp/v262l_lab_136.yuyv"))
    parser.add_argument("--radius", type=int, choices=range(15), default=2)
    args = parser.parse_args()
    evaluate(args.raw, args.radius)
