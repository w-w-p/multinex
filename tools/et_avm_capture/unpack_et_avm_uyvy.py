#!/usr/bin/env python3
"""Offline lossless converter for ET SA8295P 4-way AVM UYVY (YUV422) captures.

Converts raw 1920x1536 UYVY frames saved by `et_avm_uyvy_capture` into:
  - Lossless 8-bit PNG (zero JPEG artifacts, preserving full 4:2:2 chroma detail)
  - Optional 2x2 4-way synchronized overview grid PNGs for quick visual QA
  - Optional per-frame luminance / clipping statistics CSV

Usage:
  python3 unpack_et_avm_uyvy.py --session /path/to/session_YYYYMMDD_HHMMSS \
      --range full --out /path/to/output_pngs --grid --stats
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, PngImagePlugin


def uyvy_to_bgr(raw_bytes: bytes, width: int, height: int, colorspace: str = "bt601",
                color_range: str | None = None) -> np.ndarray:
    if colorspace not in ("bt601", "bt709") or color_range not in (None, "full", "limited"):
        raise ValueError(f"Unknown YUV conversion: {colorspace}/{color_range}")
    if width <= 0 or width % 2 or height <= 0:
        raise ValueError(f"UYVY needs positive dimensions and an even width, got {width}x{height}")
    if color_range is None:
        color_range = "full" if colorspace == "bt601" else "limited"
    expected = width * height * 2
    if len(raw_bytes) < expected:
        raise ValueError(f"Truncated UYVY frame: got {len(raw_bytes)} bytes, expected {expected}")
    uyvy = np.frombuffer(raw_bytes[:expected], dtype=np.uint8).reshape((height, width, 2))
    if color_range == "full":
        y = uyvy[:, :, 1].astype(np.float32)
        u = np.repeat(uyvy[:, 0::2, 0].astype(np.float32) - 128, 2, axis=1)
        v = np.repeat(uyvy[:, 1::2, 0].astype(np.float32) - 128, 2, axis=1)
        rv, gu, gv, bu = ((1.402, 0.344136, 0.714136, 1.772) if colorspace == "bt601"
                          else (1.5748, 0.187324, 0.468124, 1.8556))
        bgr = np.stack((y + bu * u, y - gu * u - gv * v, y + rv * v), axis=-1)
        return np.clip(np.rint(bgr), 0, 255).astype(np.uint8)
    if colorspace == "bt709":
        u = uyvy[:, 0::2, 0].astype(np.float32) - 128.0
        v = uyvy[:, 1::2, 0].astype(np.float32) - 128.0
        u_full = np.repeat(u, 2, axis=1)
        v_full = np.repeat(v, 2, axis=1)
        y = (uyvy[:, :, 1].astype(np.float32) - 16.0) * (255.0 / 219.0)
        u_s = u_full * (255.0 / 224.0)
        v_s = v_full * (255.0 / 224.0)
        r = np.clip(y + 1.5748 * v_s, 0, 255)
        g = np.clip(y - 0.1873 * u_s - 0.4681 * v_s, 0, 255)
        b = np.clip(y + 1.8556 * u_s, 0, 255)
        return np.stack([b, g, r], axis=-1).astype(np.uint8)
    # Standard OpenCV BT.601 UYVY -> BGR
    return cv2.cvtColor(uyvy, cv2.COLOR_YUV2BGR_UYVY)


def compute_y_stats(raw_bytes: bytes, width: int, height: int, color_range: str = "limited"):
    uyvy = np.frombuffer(raw_bytes[: width * height * 2], dtype=np.uint8).reshape((height, width, 2))
    y = uyvy[:, :, 1]
    low, high = (0, 255) if color_range == "full" else (16, 235)
    return {
        "y_mean": float(y.mean()),
        "y_p05": float(np.percentile(y, 5)),
        "y_p50": float(np.percentile(y, 50)),
        "y_p95": float(np.percentile(y, 95)),
        "clip_dark_pct": float((y <= low).mean() * 100.0),
        "clip_bright_pct": float((y >= high).mean() * 100.0),
    }


def read_kd_rgb(path: Path, width: int, height: int, box=None, trust_untagged_png=False):
    """Load a full-range BT.601 RGB frame or a PIL-style crop at native resolution."""
    if box is None:
        box = (0, 0, width, height)
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"Invalid crop {box} for {path} ({width}x{height})")
    if path.suffix.lower() == ".png":
        with Image.open(path) as img:
            tag = img.info.get("et_avm_decode")
            if tag != "bt601/full" and not (tag is None and trust_untagged_png):
                raise ValueError(f"{path}: expected bt601/full PNG, decode tag is {tag!r}")
            if img.size != (width, height) or img.mode != "RGB":
                raise ValueError(f"Unexpected PNG dimensions/mode for {path}: {img.size}, {img.mode}")
            return np.asarray(img.crop(box))
    if path.suffix.lower() != ".uyvy" or width % 2 or path.stat().st_size != width * height * 2:
        raise ValueError(f"Expected a packed {width}x{height} UYVY frame: {path}")
    packed = np.memmap(path, dtype=np.uint8, mode="r", shape=(height, width, 2))
    # Include both pixels of every chroma pair, even when the crop starts on an odd x.
    x0, x1 = left - left % 2, right + right % 2
    data = packed[top:bottom, x0:x1].tobytes()
    bgr = uyvy_to_bgr(data, x1 - x0, bottom - top, "bt601", "full")
    return cv2.cvtColor(bgr[:, left-x0:right-x0], cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description="Convert ET SA8295P UYVY 4-cam captures to lossless PNGs.")
    parser.add_argument("--session", required=True, help="Path to session_YYYYMMDD_HHMMSS folder")
    parser.add_argument("--out", default="", help="Default: <session>_<matrix>_full_png for full range, <session>_png for limited")
    parser.add_argument("--colorspace", choices=["bt601", "bt709"], default="bt601", help="YUV->RGB matrix")
    parser.add_argument("--range", dest="color_range", choices=["full", "limited"],
                        help="ET BT.601 defaults to full. BT.709 defaults to its original limited conversion.")
    parser.add_argument("--png-level", type=int, default=3, help="PNG zlib compression 0..9 (lossless, default 3)")
    parser.add_argument("--grid", action="store_true", help="Also write 2x2 4-cam overview grid images")
    parser.add_argument("--stats", action="store_true", help="Write per-frame luminance stats CSV")
    parser.add_argument("--max-groups", type=int, default=0, help="Convert at most N groups (0 = all)")
    args = parser.parse_args()
    color_range = args.color_range or ("full" if args.colorspace == "bt601" else "limited")

    session_dir = Path(args.session).resolve()
    meta_path = session_dir / "meta.json"
    manifest_path = session_dir / "manifest.csv"
    if not meta_path.exists() or not manifest_path.exists():
        print(f"[ERR] Missing meta.json or manifest.csv in {session_dir}", file=sys.stderr)
        sys.exit(1)

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    cams = meta["cameras"]
    cam_tags = [c["tag"] for c in cams]
    cam_sizes = [(int(c["width"]), int(c["height"])) for c in cams]

    suffix = f"_{args.colorspace}_full_png" if color_range == "full" else "_png"
    out_dir = Path(args.out).resolve() if args.out else session_dir.with_name(session_dir.name + suffix)
    png_meta = PngImagePlugin.PngInfo()
    png_meta.add_text("et_avm_decode", f"{args.colorspace}/{color_range}")
    for tag in cam_tags:
        (out_dir / tag).mkdir(parents=True, exist_ok=True)
    if args.grid:
        (out_dir / "grid_4way").mkdir(parents=True, exist_ok=True)

    stats_rows = []
    converted = 0

    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if args.max_groups > 0 and converted >= args.max_groups:
                break
            gidx = int(row["group_idx"])
            grid_imgs = []

            for i, tag in enumerate(cam_tags):
                rel = row.get(f"cam{i}_file", "").strip()
                if not rel:
                    grid_imgs.append(None)
                    continue
                src_path = session_dir / rel
                if not src_path.exists():
                    print(f"[WARN] Missing {src_path}")
                    grid_imgs.append(None)
                    continue
                raw = src_path.read_bytes()
                w, h = cam_sizes[i]
                bgr = uyvy_to_bgr(raw, w, h, args.colorspace, color_range)
                dst_path = out_dir / tag / (src_path.stem + ".png")
                Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(
                    dst_path, pnginfo=png_meta, compress_level=args.png_level)

                if args.stats:
                    st = compute_y_stats(raw, w, h, color_range)
                    st["color_range"] = color_range
                    st["group_idx"] = gidx
                    st["cam"] = tag
                    st["file"] = str(dst_path.relative_to(out_dir))
                    stats_rows.append(st)

                if args.grid:
                    thumb = cv2.resize(bgr, (960, 768), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(thumb, (0, 0), (360, 34), (0, 0, 0), -1)
                    cv2.putText(
                        thumb,
                        f"{tag} ({w}x{h} UYVY)",
                        (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    grid_imgs.append(thumb)

            if args.grid and any(img is not None for img in grid_imgs):
                blank = np.zeros((768, 960, 3), dtype=np.uint8)
                tiles = [img if img is not None else blank for img in grid_imgs]
                top = np.hstack([tiles[0], tiles[1]])
                bot = np.hstack([tiles[2], tiles[3]])
                grid = np.vstack([top, bot])
                grid_path = out_dir / "grid_4way" / f"group_{gidx:06d}_4way.png"
                cv2.imwrite(str(grid_path), grid, [cv2.IMWRITE_PNG_COMPRESSION, args.png_level])

            converted += 1

    if args.stats and stats_rows:
        stats_csv = out_dir / "luminance_stats.csv"
        fieldnames = ["group_idx", "cam", "file", "y_mean", "y_p05", "y_p50", "y_p95", "clip_dark_pct", "clip_bright_pct", "color_range"]
        with open(stats_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(stats_rows)
        print(f"[OK] Wrote luminance stats: {stats_csv}")

    print(f"[DONE] Converted {converted} groups (4 cams each) -> {out_dir}")


if __name__ == "__main__":
    main()
