"""Replay the same inputs and apply only the low-frequency luminance guard."""

import argparse
import csv
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from eval_order import OUT, SEEDS, data, nets, samples, image, metric, save_csv
from brightness_guard import guard


@torch.inference_mode()
def main(smooth):
    label = "smooth" if smooth else "guard"
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with (OUT / "per_view.csv").open(encoding="utf-8-sig") as fp:
        old = {
            (r["scene"], r["view"], int(r["start"]), r["method"]): r
            for r in csv.DictReader(fp)
        }
    rows = []
    models = nets()
    references = ["matched"] + [f"control_{s}" for s in SEEDS]
    for scene, cam, start, f, g, mask, ref, r1, r2 in samples():
        print(scene, cam, start, flush=True)
        x = (
            torch.from_numpy(f * data.gain_rgb(f[-1]) / 255.0)
            .cuda()
            .permute(0, 3, 1, 2)
            .reshape(1, 15, 540, 960)
        )
        x = F.pad(x, (0, 0, 0, 4), mode="replicate").contiguous(
            memory_format=torch.channels_last
        )

        def unpack(t):
            return t[0, :, :540].permute(1, 2, 0).cpu().numpy() * 255.0

        for name in references:
            result, fused, _ = models[name](x)
            p = unpack(result.clamp(0, 1))
            q = guard(p, unpack(fused), smooth=smooth)
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() <= 255
            assert np.max(np.ptp(q - p, axis=2)) < 4e-5
            if start == 0 and name == "matched":
                image(OUT / scene / cam / (label + ".png"), q)
            for method, output in ((name, p), ("guard_" + name, q)):
                v = metric(
                    np.rint(output) if g is not None else output,
                    ref,
                    r1,
                    r2,
                    mask,
                    g,
                    scene == "extreme" and cam == "0",
                )
                base = old[scene, cam, start, name]
                assert v["valid_pairs"] == int(base["valid_pairs"])
                if method == name:
                    for k in ("mean_y", "corr", "flat", "inverted"):
                        assert abs(v[k] - float(base[k])) < 1e-4, (k, name, cam)
                rows.append(
                    dict(scene=scene, view=cam, start=start, method=method, **v)
                )
    dest = OUT / label
    dest.mkdir(exist_ok=True)
    save_csv(dest / "per_view.csv", rows)
    summaries = []
    for scene in ("extreme", "mid", "paired"):
        for name in references:
            original = [r for r in rows if r["scene"] == scene and r["method"] == name]
            for method in (name, "guard_" + name):
                rs = [r for r in rows if r["scene"] == scene and r["method"] == method]
                assert len(rs) == 12
                s = dict(scene=scene, method=method)
                for key in list(rs[0])[4:]:
                    vals = [r[key] for r in rs if r[key] is not None]
                    s[key] = float(np.mean(vals)) if vals else None
                s["max_abs_delta_y"] = max(
                    abs(r["mean_y"] - o["mean_y"]) for r, o in zip(rs, original)
                )
                s["improved_views"] = sum(
                    r["inverted"] < o["inverted"] for r, o in zip(rs, original)
                )
                summaries.append(s)
    save_csv(dest / "summary.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smooth", action="store_true")
    main(parser.parse_args().smooth)
