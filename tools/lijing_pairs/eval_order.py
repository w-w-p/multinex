"""Compare a fixed checkpoint and both continuation arms; never select weights on these recordings."""

import json
import csv
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from train_order import (
    ROOT,
    EXP,
    OUT,
    SEEDS,
    SOURCE_HASH,
    STEPS,
    WEIGHTS,
    data,
    initial,
    read_refs,
    splits,
    order_stats,
)
from order_gallery import build

PREV = ROOT / "video_outputs/lijing_tuning_review_20261221"
SCENES = {"extreme": "20261219_003307_192f", "mid": "20261218_001053_15s2"}


def save_csv(path, items):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=items[0])
        writer.writeheader()
        writer.writerows(items)


def image(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.rint(rgb[:, :, ::-1]).clip(0, 255).astype("uint8"))


def y(x):
    return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)


def hp(a):
    return a - cv2.blur(a, (5, 5))


def corr(a, b, mask):
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def get_frames(mmap, start):
    f = []
    for a in mmap[start : start + 5]:
        v = a[:, :, ::2].reshape(1080, 1920).astype("f")
        u = np.repeat(a[:, :, 1], 2, axis=1).astype("f") - 128
        w = np.repeat(a[:, :, 3], 2, axis=1).astype("f") - 128
        rgb = np.stack(
            [v + 1.402 * w, v - 0.344136 * u - 0.714136 * w, v + 1.772 * u], -1
        ).clip(0, 255)
        f.append(cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA))
    return np.stack(f)


def samples():
    for scene, folder in SCENES.items():
        root = (
            ROOT
            / "datasets"
            / ("lijing_0lc009b2_validation_" + folder[:8])
            / ("val_" + folder)
        )
        for cam in range(4):
            a = np.memmap(root / f"video{cam}.yuyv", mode="r", dtype="uint8").reshape(
                -1, 1080, 960, 4
            )

            def ref(i):
                z = (
                    a[i : i + 32, :, :, ::2]
                    .reshape(32, 1080, 1920)
                    .mean(axis=0, dtype="f")
                )
                return cv2.resize(z, (960, 540), interpolation=cv2.INTER_AREA)

            r1, r2 = ref(64), ref(96)
            for start in (0, 20, 50):
                yield (
                    scene,
                    str(cam),
                    start,
                    get_frames(a, start),
                    None,
                    None,
                    r1,
                    r1,
                    r2,
                )
    for k in splits()["compare"]:
        frames, g, m, _ = data.sample(k, "val")
        refs = read_refs(k)
        yield (
            "paired",
            k,
            0,
            frames[:5].astype("f"),
            g.astype("f"),
            m[:, :, 0],
            y(frames[5:].mean(0, dtype="f")),
            refs[:, :, 0],
            refs[:, :, 1],
        )


def nets():
    net, _ = initial()
    result = {"matched": net}
    for seed in SEEDS:
        src = EXP / str(seed)
        cfg = json.loads((src / "config.json").read_text())
        assert (
            cfg["seed"] == seed
            and cfg["init_sha256"] == SOURCE_HASH
            and cfg["weight"] == WEIGHTS
        )
        assert cfg["split"] == splits() and (src / "done.json").exists()
        for tag in WEIGHTS:
            ck = data.read(src / (tag + ".pt"))
            assert (
                ck["step"] == STEPS
                and ck["source"] == SOURCE_HASH
                and ck["seed"] == seed
                and ck["kind"] == tag
            )
            n = data.Lab(ck["calibration"], compact=True)
            n.load_state_dict(ck["state"], strict=True)
            for k, v in n.state_dict().items():
                if not k.startswith("core."):
                    assert torch.equal(v, net.state_dict()[k]), k
            result[f"{tag}_{seed}"] = n
    return {
        key: n.cuda().eval().to(memory_format=torch.channels_last)
        for key, n in result.items()
    }


def metric(p, ref, r1, r2, mask, g, window):
    v = y(p)
    valid = np.ones_like(v, dtype=bool)
    if g is None:
        border = 16
        radmask = np.ones_like(v)
    else:
        border = 18
        valid = cv2.erode(mask, np.ones((9, 9), "uint8")) > 127
        radmask = mask.astype("f") / 255.0
    valid[:border] = valid[-border:] = False
    valid[:, :border] = valid[:, -border:] = False
    r = hp(ref)
    power = cv2.blur(r**2, (11, 11))
    flat = valid & (power <= np.median(power if g is None else power[valid]))

    def plane(a):
        return torch.from_numpy(np.ascontiguousarray(a))[None, None]

    stable = valid & (r1 > 3) & (r2 > 3) & (r1 < 230) & (r2 < 230)
    _, bad, total = order_stats(
        plane(v / 255.0), plane(r1 / 255.0), plane(r2 / 255.0), plane(radmask * stable)
    )
    assert total.item() > 0
    band = cv2.blur(v, (9, 9)) - cv2.blur(v, (45, 45))
    a, b = (
        (float(v[191:304, 302:517].mean()), float(v[360:461, 369:600].mean()))
        if window
        else (None, None)
    )
    return dict(
        mean_y=float(v.mean()),
        corr=corr(hp(v), r, valid),
        flat=float(hp(v)[flat].std()),
        band=float(band[flat].std()),
        inverted=int(bad.item()),
        valid_pairs=int(total.item()),
        inversion_pct=100.0 * bad.item() / total.item(),
        window=a,
        floor=b,
        white_pct=float((v >= 254).mean() * 100),
        black_pct=float((v <= 1).mean() * 100),
        psnr=None
        if g is None
        else float(-10 * np.log10(np.square((p - g)[valid] / 255.0).mean())),
        lit_corr=None if g is None else corr(hp(v), hp(y(g)), valid),
    )


def summarize(rows):
    summaries = []
    for scene in ("mid", "extreme", "paired"):
        by = {}
        for r in rows:
            if r["scene"] == scene:
                by.setdefault(r["method"], []).append(r)
        assert all(len(rs) == 12 for rs in by.values())
        for method, rs in by.items():
            s = dict(scene=scene, method=method)
            for key in list(rs[0])[4:]:
                vals = [r[key] for r in rs if r[key] is not None]
                s[key] = float(np.mean(vals)) if vals else None
            for label, key in (
                ("origin", "matched"),
                (
                    "ctrl",
                    "control_" + method.split("_")[-1]
                    if method != "matched"
                    else "matched",
                ),
            ):
                old = by[key]
                for i, j in zip(rs, old):
                    assert (i["view"], i["start"], i["valid_pairs"]) == (
                        j["view"],
                        j["start"],
                        j["valid_pairs"],
                    )
                s["max_dy_" + label] = max(
                    abs(i["mean_y"] - j["mean_y"]) for i, j in zip(rs, old)
                )
                s["better_order_" + label] = sum(
                    i["inverted"] < j["inverted"] for i, j in zip(rs, old)
                )
                s["win_order_ok"] = sum(
                    i["window"] > i["floor"] for i in rs if i["window"] is not None
                )
            summaries.append(s)
    return summaries


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    with (PREV / "windows.csv").open(encoding="utf-8-sig") as fp:
        anchor = {
            (r["light"], r["cam"], int(r["start"])): r
            for r in csv.DictReader(fp)
            if r["method"] == "matched"
        }
    rows = []
    models = nets()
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
        folder = OUT / scene / cam
        if start == 0:
            image(folder / "raw.png", f[-1])
            if g is not None:
                image(folder / "gt.png", g)
        for method, model in models.items():
            p = (
                model(x)[0][0, :, :540].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                * 255.0
            )
            assert np.isfinite(p).all()
            # Match the archived PNG-pair scores (rounded), and direct video scores (float).
            v = metric(
                np.rint(p) if g is not None else p,
                ref,
                r1,
                r2,
                mask,
                g,
                scene == "extreme" and cam == "0",
            )
            if method == "matched" and g is None:
                for key in ("mean_y", "flat", "corr"):
                    assert (
                        abs(v[key] - float(anchor[scene, cam, start][key])) < 0.002
                    ), (v, key)
            if start == 0:
                tag = method.removesuffix("_" + str(SEEDS[0]))
                image(folder / (tag + ".png"), p)
            rows.append(dict(scene=scene, view=cam, start=start, method=method, **v))
    save_csv(OUT / "per_view.csv", rows)
    save_csv(OUT / "summary.csv", summarize(rows))
    (OUT / "index.html").write_text(build(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
