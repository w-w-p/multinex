"""Prepare a common high precision RGB grid without sharpening, spatial filtering or 8-bit ISP."""

import argparse
import json
import time
import zlib
import zipfile
from pathlib import Path
import numpy as np
import rawpy
from samples import ROOT, Region, SIZE

CACHE = ROOT / "rgb16"
SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)


def pack(raw):
    assert raw.color_desc == b"RGBG" and raw.raw_pattern.tolist() == [[0, 1], [3, 2]]
    blk = np.asarray(raw.black_level_per_channel, np.float32)

    def c(i, j):
        b = blk[raw.raw_pattern[i, j]]
        return (raw.raw_image_visible[i::2, j::2].astype(np.float32) - b) / (
            raw.white_level - b
        )

    return np.stack([c(0, 0), 0.5 * (c(0, 1) + c(1, 0)), c(1, 1)], -1)


def main():
    CACHE.mkdir(exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-v262", action="store_true")
    extra = ap.parse_args().extra_v262
    pairs = json.loads(
        (ROOT / ("pairs_v262.json" if extra else "pairs.json")).read_text()
    )
    tail = (ROOT / "zip.tail").read_bytes()
    z = zipfile.ZipFile(Region(tail, SIZE - len(tail)))
    start = time.monotonic()
    files = set()
    for i, p in enumerate(pairs):
        out = CACHE / (p["scene"] + ".npy")
        if out.is_file() and out.with_suffix(".json").exists():
            continue
        for j, file in enumerate(p["short"] + [p["gt"]]):
            assert file not in files and Path(file).name.startswith(p["scene"] + "_")
            files.add(file)
            path = ROOT / file
            while not path.exists():
                if time.monotonic() - start > 1200:
                    raise FileNotFoundError(path)
                time.sleep(1)
            assert zlib.crc32(path.read_bytes()) == z.getinfo(file).CRC
            with rawpy.imread(str(path)) as raw:
                if j == 0:
                    wb = np.asarray(raw.camera_whitebalance[:3], np.float32)
                    wb /= wb[1]
                    assert wb.min() > 0.1 and wb.max() < 7
                    m = raw.rgb_xyz_matrix[:3] @ SRGB_TO_XYZ
                    to_rgb = np.linalg.inv(m / m.sum(1, keepdims=True)).astype(
                        np.float32
                    )
                    info = dict(
                        wb=wb.tolist(),
                        matrix=to_rgb.tolist(),
                        shape=list(raw.raw_image_visible.shape),
                        white=raw.white_level,
                        black=raw.black_level_per_channel,
                    )
                v = pack(raw) * wb * (p["ratio"] if j < 5 else 1.0)
                if j == 0:
                    data = np.empty((6, *v.shape), np.float16)
                data[j] = v
        tmp = out.with_suffix(".part.npy")
        np.save(tmp, data)
        tmp.rename(out)
        info.update(p)
        info["medians"] = np.median(
            data[:, ::8, ::8, :].astype(np.float32), axis=(1, 2)
        ).tolist()
        out.with_suffix(".json").write_text(json.dumps(info, indent=2))
        print(
            i + 1,
            p["scene"],
            data.shape,
            "median G",
            round(info["medians"][0][1], 3),
            round(info["medians"][5][1], 3),
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    main()
