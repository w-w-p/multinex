"""Verify exact sampling, single-factor regressions, and artifacts after offline replay."""

import csv
import json
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote

OUT = Path(__file__).resolve().parents[2] / "video_outputs/lijing_order_20261221"


def rows(name):
    with (OUT / name).open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            src = unquote(dict(attrs)["src"])
            assert (OUT / src).stat().st_size > 10000, src
            self.paths.add(src)


def main():
    assert all(r["passed"] for r in json.loads((OUT / "smooth/gates.json").read_text()))
    assert all(
        all(r["tests"].values())
        for r in json.loads((OUT / "texture/gates.json").read_text())
    )

    def select(folder, tag):
        data = [r for r in rows(folder + "per_view.csv") if r["method"] == tag]
        result = {(r["scene"], r["view"], r["start"]): r for r in data}
        assert len(result) == len(data) == 36
        return result

    base = select("", "matched")
    prev = base
    checks = []
    for folder, name in (
        ("smooth/", "guard_matched"),
        ("texture/", "texture"),
        ("motion/", "motion"),
        ("motion/", "fallback"),
    ):
        dat = select(folder, name)
        assert dat.keys() == base.keys()

        def diffs(k, a=prev):
            return [float(dat[i][k]) - float(a[i][k]) for i in base]

        assert max(map(abs, diffs("valid_pairs"))) == 0
        assert max(map(abs, diffs("mean_y"))) <= 3
        assert min(diffs("corr")) >= -0.01
        assert all(
            float(r["window"]) > float(r["floor"]) for r in dat.values() if r["window"]
        )
        checks.append(
            dict(
                method=name,
                max_abs_shift=max(map(abs, diffs("mean_y"))),
                min_corr_delta=min(diffs("corr")),
                max_flat_pct=max(
                    100 * (float(dat[i]["flat"]) / float(prev[i]["flat"]) - 1)
                    for i in base
                ),
                improved_vs_matched=sum(v < 0 for v in diffs("inversion_pct", base)),
            )
        )
        prev = dat
    assert max(map(abs, diffs("mean_y", base))) < 3
    clips = rows("motion/dynamic_frames.csv")

    def times(method):
        return {
            (r["center"], r["frame"], r["pixels"])
            for r in clips
            if r["method"] == method
        }

    assert len(clips) == 600 and len(times("matched")) == 120
    assert all(
        times(m) == times("matched")
        for m in ("smooth", "texture", "motion", "fallback")
    )
    page = Assets()
    page.feed((OUT / "index.html").read_text())
    assert len(page.paths) == len(list(OUT.glob("*/*/*.png"))), (
        len(page.paths),
        len(list(OUT.glob("*/*/*.png"))),
    )
    result = dict(
        static=checks, dynamic=len(times("matched")), gallery_pngs=len(page.paths)
    )
    (OUT / "verified.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
