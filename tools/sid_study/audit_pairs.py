"""Write the selected pairs, checksum metadata, ISO, aperture and exposure ratios."""

from pathlib import Path
import argparse
import json
import zipfile
from collections import Counter
from samples import ROOT, Region, SIZE
from report import write


def run(root):
    pairs = json.loads((root / "pairs.json").read_text())
    tail = (root / "zip.tail").read_bytes()
    archive = zipfile.ZipFile(Region(tail, SIZE - len(tail)))
    files = set()
    lines = []
    size = 0
    for split in ["train", "val", "test"]:
        official = (root / f"Sony_{split}_list.txt").read_text().splitlines()
        ref = {}
        for line in official:
            if not line:
                continue
            a, b, *meta = line.split()
            ref[(a[2:], b[2:])] = meta
        for p in pairs:
            if p["split"] != split:
                continue
            scene = p["scene"]
            assert len(p["short"]) == 5 and scene not in ("10034", "10045", "10172")
            for i, name in enumerate(p["short"] + [p["gt"]]):
                assert name not in files and Path(name).name.startswith(scene + "_")
                files.add(name)
                entry = archive.getinfo(name)
                assert (root / name).stat().st_size == entry.file_size
                size += entry.file_size
                if i < 5:
                    iso, aperture = ref[name, p["gt"]][:2]
                    lines.append(
                        dict(
                            split=split,
                            scene=scene,
                            frame=i,
                            short=name,
                            gt=p["gt"],
                            exposure_ratio=int(p["ratio"]),
                            iso=iso,
                            aperture=aperture,
                            short_crc32=f"{entry.CRC:08x}",
                            gt_crc32=f"{archive.getinfo(p['gt']).CRC:08x}",
                        )
                    )
    assert len(files) == 336 and len({r["scene"] for r in lines}) == 56
    write("pairs.csv", lines)
    print(
        len(files),
        size,
        Counter(row["split"] for row in lines),
        Counter(p["ratio"] for p in pairs),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    run(ap.parse_args().root)
