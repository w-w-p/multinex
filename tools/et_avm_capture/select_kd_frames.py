"""Screen a raw ET capture or its BT.601 full-range PNG export for clean real-dark KD.

Filters out bright frames, motion-blurred moving frames (low adjacent-frame NCC or
anisotropic directional smear), raindrop/wet-lens glare & bloom, red brake-light
flooding, and redundant stationary duplicates.

Example:
  python tools/et_avm_capture/select_kd_frames.py --session /data/session_20261209_175808 \
      --last-group 170 --out datasets/et_avm_kd_20261209/night_175808.csv
"""
import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

if __package__:
    from .unpack_et_avm_uyvy import read_kd_rgb
else:
    from unpack_et_avm_uyvy import read_kd_rgb


def capture_frames(session):
    if (session / "meta.json").is_file():
        cameras = json.loads((session / "meta.json").read_text())["cameras"]
        for cam in cameras:
            if cam["pixelformat"] != "UYVY" or cam["bytesperline"] != 2 * cam["width"]:
                raise ValueError(f"Unsupported frame layout in {session}: {cam}")
        with (session / "manifest.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                for cam in cameras:
                    name = row[f"cam{cam['index']}_file"]
                    if name:
                        yield int(row["group_idx"]), cam["tag"], session / name, cam["width"], cam["height"]
    else:
        for path in sorted(session.glob("*_video[0-9]*/*.png")):
            group = int(path.stem.split("_", 1)[0])
            with Image.open(path) as img:
                w, h = img.size
            yield group, path.parent.name, path, w, h


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = (a - a.mean()) / (a.std() + 1e-3)
    b0 = (b - b.mean()) / (b.std() + 1e-3)
    return float((a0 * b0).mean())


def measure_quality(rgb):
    # Work at 960x768 INTER_AREA (matches model operating resolution)
    rgb960 = cv2.resize(rgb, (960, 768), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb960, cv2.COLOR_RGB2GRAY)
    thumb_ncc = cv2.resize(gray, (160, 128), interpolation=cv2.INTER_AREA).astype(np.float32)

    # 1. Focus & legacy diffuse halo on 480x384 central 80% ROI
    thumb480 = cv2.resize(gray, (480, 384), interpolation=cv2.INTER_AREA)
    roi480 = thumb480[38:346, 48:432].astype(np.float32)
    base = cv2.GaussianBlur(roi480, (0, 0), 0.65)
    fine = cv2.absdiff(base, cv2.GaussianBlur(base, (0, 0), 1.4))
    coarse = cv2.absdiff(base, cv2.GaussianBlur(base, (0, 0), 4))
    fine_tiles = fine.reshape(4, 77, 4, 96).mean(axis=(1, 3))
    coarse_tiles = coarse.reshape(4, 77, 4, 96).mean(axis=(1, 3))
    textured = coarse_tiles >= 1
    focus = float(np.median(fine_tiles[textured] / coarse_tiles[textured])) if textured.any() else 0.0

    smooth = cv2.GaussianBlur(roi480, (0, 0), 3)
    contrast = smooth - cv2.GaussianBlur(roi480, (0, 0), 12)
    detail = cv2.GaussianBlur(fine, (0, 0), 3)
    halo = (contrast > 8) & (smooth > 100) & (detail < 0.07 * contrast)
    halo_pct = float(halo.mean() * 100.0)

    # 2. Noise-robust directional sharpness & raindrop/glare/bloom/red-flood on 960x768 central ROI
    roi_g = gray[96:640, 120:840]
    roi_rgb = rgb960[96:640, 120:840].astype(np.float32)
    den = cv2.medianBlur(roi_g, 3).astype(np.float32)
    gx = np.abs(cv2.Sobel(den, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(den, cv2.CV_32F, 0, 1, ksize=3))
    mean_roi = max(float(den.mean()), 10.0)
    sharp_x = float(np.percentile(gx, 95)) / mean_roi
    sharp_y = float(np.percentile(gy, 95)) / mean_roi
    aniso = float(min(sharp_x, sharp_y) / max(sharp_x, sharp_y, 1e-6))

    g_f = roi_g.astype(np.float32)
    sm5 = cv2.GaussianBlur(g_f, (0, 0), 5)
    sm20 = cv2.GaussianBlur(g_f, (0, 0), 20)
    grad_sm = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 5)
    glare_pct = float((((sm5 - sm20) > 10.0) & (sm5 > 90.0) & (grad_sm < 18.0)).mean() * 100.0)
    bloom_pct = float(((sm5 > 145.0) & (grad_sm < 14.0)).mean() * 100.0)

    rg_ratio = float(roi_rgb[..., 0].mean() / max(float(roi_rgb[..., 1].mean()), 1.0))

    return {
        "mean_y": float(gray.mean()),
        "focus": focus,
        "halo_pct": halo_pct,
        "aniso": aniso,
        "glare_pct": glare_pct,
        "bloom_pct": bloom_pct,
        "rg_ratio": rg_ratio,
        "thumb": thumb_ncc,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="Auditable CSV read by --real_dark_manifest")
    ap.add_argument("--first-group", type=int, default=0)
    ap.add_argument("--last-group", type=int, help="Inclusive, defaults to the end of the capture")
    ap.add_argument("--max-mean-y", type=float, default=75.0, help="Maximum full-frame RGB luma on 0..255")
    ap.add_argument("--min-focus", type=float, default=0.47, help="Minimum median fine/coarse edge ratio")
    ap.add_argument("--max-halo-pct", type=float, default=1.4, help="Maximum diffuse highlight area in percent")
    ap.add_argument("--min-adj-ncc", type=float, default=0.90, help="Min adjacent-frame NCC (drops fast-moving motion blur)")
    ap.add_argument("--min-aniso", type=float, default=0.72, help="Min min(gx,gy)/max(gx,gy) ratio (drops directional smear)")
    ap.add_argument("--max-glare-pct", type=float, default=1.5, help="Max raindrop/lens diffuse glare area (%)")
    ap.add_argument("--max-bloom-pct", type=float, default=0.5, help="Max bright mist/headlight bloom area (%)")
    ap.add_argument("--max-rg-ratio", type=float, default=1.18, help="Max central R/G ratio (drops red brake-light flood)")
    ap.add_argument("--dedup-ncc", type=float, default=0.992, help="NCC threshold for stationary duplicate thinning")
    ap.add_argument("--dedup-stride", type=int, default=5, help="Keep 1 of every N consecutive static duplicates (0=disable)")
    ap.add_argument("--trust-untagged-png", action="store_true",
                    help="Use only for external PNGs independently verified as BT.601 full-range")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.workers < 1 or (args.last_group is not None and args.last_group < args.first_group):
        ap.error("Invalid worker count or group range")
    cv2.setNumThreads(1)
    out = args.out.resolve()
    frames = list(capture_frames(args.session.resolve()))
    if not frames:
        ap.error(f"No ET camera frames in {args.session}")

    in_range_keys = set()
    for group, cam, _, _, _ in frames:
        if group >= args.first_group and (args.last_group is None or group <= args.last_group):
            in_range_keys.add((cam, group))
    # Also load +/-1 neighbors so boundary frames get accurate adj_ncc
    need_load = set(in_range_keys)
    for cam, g in list(in_range_keys):
        need_load.add((cam, g - 1))
        need_load.add((cam, g + 1))

    def measure_one(frame):
        group, cam, path, w, h = frame
        if (cam, group) not in need_load:
            return (cam, group, None)
        rgb = read_kd_rgb(path, w, h, trust_untagged_png=args.trust_untagged_png)
        return (cam, group, measure_quality(rgb))

    with ThreadPoolExecutor(args.workers) as pool:
        measured_list = list(pool.map(measure_one, frames))
    metrics = {(cam, g): m for cam, g, m in measured_list if m is not None}

    rows = []
    # Track last kept static thumb per camera for stationary deduplication
    last_kept_thumb = {}
    static_skip_count = {}

    for group, cam, path, w, h in frames:
        row = dict(
            group=group,
            camera=cam,
            path=os.path.relpath(path, out.parent),
            width=w,
            height=h,
            trust_untagged_png=int(args.trust_untagged_png and path.suffix.lower() == ".png"),
        )
        reasons = []
        if (cam, group) not in in_range_keys:
            reasons.append("group_range")
        else:
            m = metrics[(cam, group)]
            nccs = []
            for dg in (-1, 1):
                nb = metrics.get((cam, group + dg))
                if nb is not None:
                    nccs.append(_ncc(m["thumb"], nb["thumb"]))
            adj_ncc = max(nccs) if nccs else 1.0
            row.update(
                mean_y=round(m["mean_y"], 4),
                focus=round(m["focus"], 5),
                halo_pct=round(m["halo_pct"], 4),
                adj_ncc=round(adj_ncc, 4),
                aniso=round(m["aniso"], 4),
                glare_pct=round(m["glare_pct"], 4),
                bloom_pct=round(m["bloom_pct"], 4),
                rg_ratio=round(m["rg_ratio"], 4),
            )
            if m["mean_y"] > args.max_mean_y:
                reasons.append("bright")
            if m["focus"] < args.min_focus:
                reasons.append("soft")
            if m["halo_pct"] > args.max_halo_pct:
                reasons.append("halo")
            if adj_ncc < args.min_adj_ncc:
                reasons.append("motion_blur")
            if m["aniso"] < args.min_aniso:
                reasons.append("smear")
            if m["glare_pct"] > args.max_glare_pct:
                reasons.append("rain_glare")
            if m["bloom_pct"] > args.max_bloom_pct:
                reasons.append("bloom")
            if m["rg_ratio"] > args.max_rg_ratio:
                reasons.append("red_flood")

            # Stationary near-duplicate thinning
            if not reasons and args.dedup_stride > 1 and cam in last_kept_thumb:
                prev_th = last_kept_thumb[cam]
                sim = _ncc(m["thumb"], prev_th)
                diff = float(np.abs(m["thumb"] - prev_th).mean())
                if sim >= args.dedup_ncc and diff < 2.0:
                    static_skip_count[cam] = static_skip_count.get(cam, 0) + 1
                    if static_skip_count[cam] < args.dedup_stride:
                        reasons.append("static_dup")
                    else:
                        static_skip_count[cam] = 0
                        last_kept_thumb[cam] = m["thumb"]
                else:
                    static_skip_count[cam] = 0
                    last_kept_thumb[cam] = m["thumb"]
            elif not reasons:
                static_skip_count[cam] = 0
                last_kept_thumb[cam] = m["thumb"]

        row.update(keep=int(not reasons), reason="|".join(reasons) or "keep")
        rows.append(row)

    fields = [
        "group", "camera", "path", "width", "height",
        "mean_y", "focus", "halo_pct", "adj_ncc", "aniso", "glare_pct", "bloom_pct", "rg_ratio",
        "trust_untagged_png", "keep", "reason",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=out.parent, newline="", delete=False) as f:
        tmp = Path(f.name)
        try:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)
            f.close()
            tmp.replace(out)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"{out}: {sum(r['keep'] for r in rows)}/{len(rows)} retained; {dict(Counter(r['reason'] for r in rows))}")


if __name__ == "__main__":
    main()
