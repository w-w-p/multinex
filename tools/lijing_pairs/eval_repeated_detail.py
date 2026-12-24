"""Compare only the extra 5-frame texture signal on the accepted brightness path."""

import csv
import json
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from eval_order import OUT, data, initial, samples, image, metric, save_csv, y, hp
from brightness_guard import guard
from repeated_detail import add_detail


def evidence(r1, r2, mask):
    a, b = hp(r1), hp(r2)
    valid = (r1 > 3) & (r1 < 220) & (r2 > 3) & (r2 < 220)
    if mask is not None:
        valid &= cv2.erode(mask, np.ones((9, 9), "uint8")) > 127
    valid[:18] = valid[-18:] = False
    valid[:, :18] = valid[:, -18:] = False
    stable = (
        valid
        & (a * b > 0)
        & (np.minimum(abs(a), abs(b)) >= 1)
        & (abs(a - b) < np.minimum(abs(a), abs(b)))
    )
    # Do not let isolated lights dominate the readout.
    stable &= np.maximum(abs(a), abs(b)) <= 12
    assert stable.sum() > 100
    power = cv2.blur((a * a + b * b) / 2, (11, 11))
    flat = valid & (power <= np.median(power[valid]))
    return stable, np.sign(a[stable]), flat


@torch.inference_mode()
def trial():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with (OUT / "smooth/per_view.csv").open(encoding="utf-8-sig") as fp:
        prev = {
            (r["scene"], r["view"], int(r["start"])): r
            for r in csv.DictReader(fp)
            if r["method"] == "guard_matched"
        }
    assert len(prev) == 36
    assert all(r["passed"] for r in json.loads((OUT / "smooth/gates.json").read_text()))
    net, _ = initial()
    net = net.cuda().eval().to(memory_format=torch.channels_last)
    rows = []
    flicker = []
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

        rgb, fused, _ = net(x)
        base = guard(unpack(rgb.clamp(0, 1)), unpack(fused))
        extra = add_detail(base, f)
        assert np.isfinite(extra).all() and extra.min() >= 0 and extra.max() <= 255
        assert np.max(np.ptp(extra - base, axis=2)) < 4e-5
        stable, direction, flat = evidence(r1, r2, mask)
        if start == 0:
            image(OUT / scene / cam / "texture.png", extra)
            temporal = {"smooth": [], "texture": []}
        for method, p in (("smooth", base), ("texture", extra)):
            v = np.rint(p) if g is not None else p
            metrics = metric(v, ref, r1, r2, mask, g, scene == "extreme" and cam == "0")
            if method == "smooth":
                old = prev[scene, cam, start]
                for k in ("mean_y", "corr", "inverted", "flat", "valid_pairs"):
                    assert abs(metrics[k] - float(old[k])) < 1e-4
            h = hp(y(v))
            contrast = h[stable] * direction
            rows.append(
                dict(
                    scene=scene,
                    view=cam,
                    start=start,
                    method=method,
                    **metrics,
                    stable_pixels=int(stable.sum()),
                    aligned_contrast=float(contrast.mean()),
                    wrong_sign_pct=float(100 * (contrast <= 0).mean()),
                )
            )
            if g is None:
                temporal[method].append(h[flat])
                if start == 50:
                    assert len(temporal[method]) == 3 and flat.sum() > 100
                    dev = np.std(np.stack(temporal[method]), axis=0)
                    flicker.append(
                        dict(
                            scene=scene,
                            view=cam,
                            method=method,
                            flat_pixels=int(flat.sum()),
                            hp_variation=float(np.sqrt(np.mean(dev**2))),
                        )
                    )
    dest = OUT / "texture"
    dest.mkdir(exist_ok=True)
    save_csv(dest / "per_view.csv", rows)
    save_csv(dest / "temporal.csv", flicker)
    summary = []
    gates = []
    for scope in ("extreme", "mid", "paired"):

        def get(tag):
            return [r for r in rows if r["scene"] == scope and r["method"] == tag]

        for tag in ("smooth", "texture"):
            rs = get(tag)
            assert len(rs) == 12
            s = dict(scene=scope, method=tag)
            for k in list(rs[0])[4:]:
                vals = [r[k] for r in rs if r[k] is not None]
                s[k] = float(np.mean(vals)) if vals else None
            vs = [
                r["hp_variation"]
                for r in flicker
                if r["scene"] == scope and r["method"] == tag
            ]
            s["hp_variation"] = float(np.mean(vs)) if vs else None
            summary.append(s)
        a, b = summary[-2:]
        pair = list(zip(get("smooth"), get("texture")))
        assert all(
            (x["view"], x["start"], x["valid_pairs"])
            == (z["view"], z["start"], z["valid_pairs"])
            for x, z in pair
        )
        gates.append(
            dict(
                scene=scope,
                tests=dict(
                    stronger=b["aligned_contrast"] > a["aligned_contrast"],
                    corr=b["corr"] >= a["corr"]
                    if scope != "paired"
                    else b["corr"] >= a["corr"] - 0.01,
                    flat=b["flat"] <= a["flat"] * 1.05,
                    variance=not a["hp_variation"]
                    or b["hp_variation"] <= a["hp_variation"] * 1.05,
                    inverse=b["inversion_pct"] <= a["inversion_pct"] + 0.5,
                    level=all(abs(x["mean_y"] - z["mean_y"]) <= 3 for x, z in pair),
                    window=all(
                        z["window"] > z["floor"]
                        for x, z in pair
                        if z["window"] is not None
                    ),
                    whites=b["white_pct"] <= a["white_pct"] + 0.001,
                ),
                contrast_increases=sum(
                    z["aligned_contrast"] > x["aligned_contrast"] for x, z in pair
                ),
                worst_corr_delta=min(z["corr"] - x["corr"] for x, z in pair),
            )
        )
    save_csv(dest / "summary.csv", summary)
    (dest / "gates.json").write_text(json.dumps(gates, indent=2))


if __name__ == "__main__":
    trial()
