"""Read only selected and CRC-checked ARWs from the official SID Sony archive."""

from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import random
import time
import zipfile
import threading
import requests

URL = "https://storage.googleapis.com/isl-datasets/SID/Sony2025.zip"
SIZE = 26926662016
ROOT = Path("/data/wwp/data/SID_Sony_20261216")
local = threading.local()


class Region(io.BytesIO):
    def __init__(self, data, offset):
        super().__init__(data)
        self.offset = offset

    def seek(self, p, w=0):
        return super().seek(p - self.offset if not w else p, w) + self.offset

    def tell(self):
        return super().tell() + self.offset


def read_range(a, b):
    if not hasattr(local, "http"):
        local.http = requests.Session()
    with local.http.get(
        URL, headers={"Range": f"bytes={a}-{b}"}, timeout=(9, 32), stream=True
    ) as r:
        r.raise_for_status()
        assert (
            r.status_code == 206
            and r.headers["Content-Range"] == f"bytes {a}-{b}/{SIZE}"
        )
        data = r.content
        assert len(data) == b - a + 1
        return data


def select(z, root, extra=False):
    exclude = (
        {p["scene"] for p in json.loads((root / "pairs.json").read_text())}
        if extra
        else set()
    )
    rng = random.Random(2620 if extra else 1216)
    pairs = []
    counts = (
        [("train", 32), ("test", 8)]
        if extra
        else [("train", 40), ("val", 6), ("test", 10)]
    )
    for split, count in counts:
        file = f"Sony_{split}_list.txt"
        data = z.read(file)
        if not extra:
            (root / file).write_bytes(data)
        groups = {}
        for line in data.decode().splitlines():
            if not line.strip():
                continue
            s, g, *info = line.strip().split()
            s, g = s[2:], g[2:]
            key = Path(g).name[:5]
            if (
                key in exclude
                or key in ["10034", "10045", "10172"]
                or s not in z.NameToInfo
                or g not in z.NameToInfo
            ):
                continue
            exposure = Path(s).stem.split("_")[-1]
            groups.setdefault((key, g, exposure), set()).add(s)
        pool = {}
        for (key, g, exposure), group in sorted(groups.items()):
            if len(group) >= 5:
                ratio = float(Path(g).stem.split("_")[-1][:-1]) / float(exposure[:-1])
                pool.setdefault(key, []).append(
                    dict(
                        scene=key,
                        gt=g,
                        short=sorted(group)[:5],
                        ratio=ratio,
                        split=split,
                    )
                )
        print(split, len(pool), flush=True)
        pairs.extend(rng.choice(pool[key]) for key in rng.sample(sorted(pool), count))
    assert len(set(p["scene"] for p in pairs)) == len(pairs)
    return pairs


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument(
        "--extra-v262",
        action="store_true",
        help="Only fetch additional disjoint V26.2 scenes",
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--part", choices=("pair", "extra", "all"), default="all")
    args = ap.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    tail = root / "zip.tail"
    if not tail.exists():
        tail.write_bytes(read_range(SIZE - 640000, SIZE - 1))
    z = zipfile.ZipFile(Region(tail.read_bytes(), SIZE - tail.stat().st_size))
    pairs = select(z, root, args.extra_v262)
    manifest = root / ("pairs_v262.json" if args.extra_v262 else "pairs.json")
    if manifest.exists():
        assert json.loads(manifest.read_text()) == pairs
    else:
        manifest.write_text(json.dumps(pairs, indent=2))
    names = []
    if args.part != "extra":
        names.extend(f for row in pairs for f in (row["gt"], row["short"][0]))
    if args.part != "pair":
        names.extend(f for row in pairs for f in row["short"][1:])
    files = z.infolist()
    ends = {a.filename: b.header_offset - 1 for a, b in zip(files, files[1:])}

    def get(name):
        import zlib
        import struct

        item = z.getinfo(name)
        dest = root / name
        if dest.exists() and zlib.crc32(dest.read_bytes()) == item.CRC:
            return 0
        dest.parent.mkdir(exist_ok=True, parents=True)
        for retry in range(5):
            try:
                data = read_range(item.header_offset, ends[name])
                assert data[:4] == b"PK\x03\x04"
                n, m = struct.unpack_from("<HH", data, 26)
                assert data[30 : 30 + n].decode() == name
                b = data[30 + n + m : 30 + n + m + item.compress_size]
                if item.compress_type == 8:
                    b = zlib.decompress(b, -15)
                assert len(b) == item.file_size and zlib.crc32(b) == item.CRC
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(b)
                tmp.rename(dest)
                return len(data)
            except Exception as exc:
                print("Retry", name, repr(exc)[:110], flush=True)
                time.sleep(retry + 1)
        return -1

    start = time.monotonic()
    total = 0
    errors = []
    with ThreadPoolExecutor(args.workers) as ex:
        for i, (name, n) in enumerate(zip(names, ex.map(get, names)), 1):
            if n < 0:
                errors.append(name)
            else:
                total += n
            if i % 4 == 0 or i == len(names):
                print(
                    f"{i}/{len(names)} {total / 1e6:.0f} MB {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    run()
