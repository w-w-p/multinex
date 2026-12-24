#!/usr/bin/env python3
"""Run on Orin with the viewer running. Switches the active test source."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError
import cv2
import numpy as np
from time import monotonic
from statistics import median


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://192.168.2.56:8766")
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Validate D/Sharp on one locked burst after each case",
    )
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    url = args.url
    token = Path(__file__).with_name(".key").read_text().strip()

    def get(path, data=None):
        return urlopen(
            Request(
                url + "/api/" + path,
                data=json.dumps(data).encode() if data else None,
                headers={
                    "Authorization": "Bearer " + token,
                    "Content-Type": "application/json",
                },
            ),
            timeout=16,
        )

    try:
        urlopen(url + "/api/frame", timeout=3)
        raise AssertionError("Unprotected stream")
    except HTTPError as exc:
        assert exc.code == 401
    initial = json.load(get("info"))
    print(initial, flush=True)

    def choice(s):
        src, cam, m, d = s.split("/")
        return dict(source=src, camera=int(cam), model=m, direct=bool(int(d)))

    original = choice("live/0/D-640/0")
    try:
        try:
            json.load(get("select", dict(original, camera=4)))
            raise AssertionError("Accepted invalid channel")
        except HTTPError as exc:
            assert exc.code == 400
        for spec in args.cases or [
            "live/0/D-640/0",
            "live/1/Sharp-640/1",
            "live/2/D-640/1",
            "live/3/D-640/0",
            "night/0/D/0",
            "motion/0/D-640/0",
        ]:
            cfg = choice(spec)
            info = json.load(get("select", cfg))
            assert info["choice"] == cfg
            epoch = info["epoch"]
            after = info["sequence"]
            tic = monotonic()
            times = []
            frames = []
            while len(times) < args.n:
                assert monotonic() - tic < 45, info
                with get(f"frame?after={after}&epoch={epoch}") as r:
                    if r.status == 202:
                        info = json.load(r)
                        assert info["state"] != "error", info
                        continue
                    meta = json.loads(r.headers["X-Frame"])
                    assert (
                        meta["choice"] == cfg
                        and meta["epoch"] == epoch
                        and meta["seq"] > after
                    )
                    after = meta["seq"]
                    jpg = r.read()
                    times.append(monotonic())
                    frames.append(meta)
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), 1)
            assert img.shape == (
                (360, 1280, 3) if cfg["model"].endswith("-640") else (1080, 3840, 3)
            )
            row = dict(
                source=spec,
                server_fps=meta["fps"],
                client_fps=round((len(times) - 1) / (times[-1] - times[0]), 2),
                input_fps=meta["source_fps"],
                compute_ms=median(m["compute_ms"] for m in frames),
                delay_ms=median(m["latency_ms"] for m in frames),
                frame_ids=[m["frame"] for m in frames],
                discontinuities=meta["gaps"],
                Y=meta["median"],
                bypass=meta["passthrough"],
                avg=[round(float(np.mean(p)), 2) for p in np.hsplit(img, 2)],
            )
            print(json.dumps(row), flush=True)
            if args.freeze:
                reference = None
                suffix = "-640" if cfg["model"].endswith("-640") else ""
                for key in ["D", "Sharp"]:
                    body = dict(cfg, seq=after, model=key + suffix)
                    with get("still", body) as r:
                        assert r.headers.get_content_type() == "image/png"
                        m = json.loads(r.headers["X-Frame"])
                        assert m["frame"] == meta["frame"] and m["seq"] == after
                        assert m["choice"] == dict(cfg, model=key + suffix)
                        image = cv2.imdecode(np.frombuffer(r.read(), np.uint8), 1)
                    raw = image[:, : image.shape[1] // 2]
                    if reference is not None:
                        assert np.array_equal(raw, reference)
                    reference = raw
                print("Identical reference pixels for both models", after, flush=True)
    finally:
        json.load(get("select", original))


if __name__ == "__main__":
    run()
