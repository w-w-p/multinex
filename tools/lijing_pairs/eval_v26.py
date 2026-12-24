"""Full-image V26 Lab comparison on the PNG split and its original camera recordings."""

import csv
import json
import os
import sys
import statistics
from pathlib import Path

import cv2
import numpy as np
import torch

from v26_pairs import (
    ROOT,
    OUT,
    EXP,
    LAB,
    model,
    sha,
    read,
    split,
    sample,
    protect,
    pack_v26,
    FIVE,
)

sys.path.insert(0, str(ROOT / "orin_lijing_deploy"))
from v25_native1080p_mf import (
    Native1080P5FrameFusion,
    unpack_yuyv_planes,
    yuv422_planes_to_rgb,
)  # noqa: E402
from photometry import finish  # noqa: E402

RAW = Path(os.environ.get("MULTINEX_DATA_ROOT", ROOT / "../../../data")) / "night_pairs"
PAIRS = ROOT / "datasets/lijing_0lc009b2_pairs_20261214"


def save_csv(p, rows):
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def y(a):
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)


def hp(a):
    return a - cv2.blur(a, (5, 5))


def corr(a, b, m):
    a, b = a[m].astype("d"), b[m].astype("d")
    a -= a.mean()
    b -= b.mean()
    return (a * b).mean() / max(1e-10, a.std() * b.std())


def orig(k, warps):
    take, cam = k.rsplit("_v", 1)
    path = RAW / (take.replace("__", "/") + "_off") / ("video" + cam + ".yuyv")
    r = np.memmap(path, dtype="uint8", mode="r", shape=(64, 1920 * 1080 * 2))
    window = r[30:35]
    ref = r.reshape(64, 1080, 1920, 2)[
        list(range(7, 29)) + list(range(37, 59)), :, :, 0
    ].mean(0, dtype=np.float32)
    current = yuv422_planes_to_rgb(*unpack_yuyv_planes(window[-1]))
    fusion = Native1080P5FrameFusion(flow_preset="ultrafast", fast_orin=True)
    merged, info = fusion.fuse_burst_yuyv(window)
    conf = np.clip((info["n_eff_map"] - 1) * 0.25, 0, 1)
    gt = cv2.imread(str(ROOT / "video_outputs/v261_texture" / k / "gt.png"))
    gt = gt[:, :, ::-1].astype("f")
    m = cv2.imread(str(PAIRS / "val/mask" / (k + ".png")), 0)
    m = cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    m = cv2.warpAffine(
        m,
        np.asarray(warps[k], dtype="f"),
        (1920, 1080),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    )
    return current, merged, conf, gt, m, ref


def png(k):
    f, g, m, _ = sample(k, "val")
    inp = f[list(FIVE)].astype("f")
    ref = y(f[[5, 6, 7]].mean(0, dtype=np.float32))
    return (
        inp[-1],
        inp.mean(0),
        np.ones((540, 960), "f"),
        g.astype("f"),
        m[:, :, 0],
        ref,
    )


def save(p, a):
    assert np.isfinite(a).all()
    im = np.rint(a).clip(0, 255).astype("uint8")
    assert cv2.imwrite(str(p), im[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])
    return im.astype("f")


def measure(group, k, method, img, gt, m, ref, flat):
    yh = hp(y(img))
    g = hp(y(gt))
    err = y(img) - y(gt)
    ratio = 1 if img.shape[0] == 540 else 2

    def smooth(r):
        size = 2 * (r * ratio) + 1
        return cv2.blur(err, (size, size))

    v = dict(
        group=group,
        view=k,
        method=method,
        psnr=float(-10 * np.log10(np.square((img - gt)[m] / 255.0).mean())),
        lit_corr=float(corr(yh, g, m)),
        night_corr=float(corr(yh, hp(ref), m)),
        flat_dn=float(yh[flat].std()),
        patch_error=float((smooth(4) - smooth(22))[flat].std()),
        brightness=float(y(img)[m].mean()),
    )
    assert np.isfinite(list(v.values())[3:]).all()
    return v


def verify():
    paths = {"before": LAB}
    counts = []
    for tag in ("lit", "matched"):
        d = EXP / tag
        cfg = json.loads((d / "config.json").read_text())
        report = json.loads((d / "coverage.json").read_text())
        counts.append(report["frame_counts"])
        assert (
            min(report["combination_counts"]) > 0
            and min(min(r) for r in counts[-1].values()) > 0
        )
        assert (
            cfg["sha256"] == sha(LAB)
            and cfg["split"] == split()
            and cfg["params"] == cfg["updated"] == 16350531
        )
        assert cfg["script_sha256"] == sha(Path(__file__).with_name("v26_pairs.py"))
        assert report["best_step"] == read(d / "best.pt")["step"]
        paths[tag] = d / "best.pt"
    assert counts[0] == counts[1]
    (OUT / "weights.json").write_text(
        json.dumps(
            {
                tag: dict(
                    path=str(path.relative_to(ROOT)),
                    sha=sha(path),
                    step=read(path)["step"],
                )
                for tag, path in paths.items()
            },
            indent=2,
        )
    )
    return {tag: model(path) for tag, path in paths.items()}


@torch.inference_mode()
def main():
    cv2.setNumThreads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True, parents=True)
    nets = verify()
    warp = json.loads(
        (ROOT / "video_outputs/isx031_static_check/registration.json").read_text()
    )
    keys = split()["compare"]
    assert sorted(warp) == keys
    rows = []
    local = []
    for group in ("png540", "native1080"):
        for k in keys:
            print(group, k, flush=True)
            folder = OUT / group / k
            folder.mkdir(parents=True, exist_ok=True)
            one, hist, s, gt, m, ref = png(k) if group == "png540" else orig(k, warp)
            h, w = one.shape[:2]
            hist, s = protect(one, hist, s)
            x = pack_v26(one, hist, s)
            inp = torch.from_numpy(x).permute(2, 0, 1)[None].cuda() / 255
            save(folder / "gt.png", gt)
            border = 18 if h == 540 else 36
            b = 9 if h == 540 else 19
            m = cv2.erode(m, np.ones((b, b), "uint8")) > 127
            m[:border] = m[-border:] = False
            m[:, :border] = m[:, -border:] = False
            assert m.mean() > 0.45
            power = cv2.blur(hp(ref) ** 2, (11, 11))
            flat = m & (power <= np.median(power[m]))
            imgs = {"raw": one, "merged": hist}
            for key, net in nets.items():
                out = net(inp)[0, :, :h, :w].permute(1, 2, 0).cpu().numpy() * 255
                assert np.isfinite(out).all()
                imgs[key] = out
                # This is an optional secondary view. The primary results are always direct.
                imgs[key + "_finish"] = finish(out, one, hist)
            for key, img in imgs.items():
                img = save(folder / (key + ".png"), img)
                rows.append(measure(group, k, key, img, gt, m, ref, flat))
                if k == keys[0] or k == keys[5]:
                    boxes = (
                        {"blinds": (140, 534, 208, 664), "mesh": (340, 536, 430, 610)}
                        if k == keys[0]
                        else {
                            "marble": (750, 795, 1150, 966),
                            "seam": (1130, 732, 1516, 961),
                        }
                    )
                    for name, coords in boxes.items():
                        a, b, c, d = [round(v * h / 1080) for v in coords]
                        roi = np.s_[b:d, a:c]
                        q = hp(y(img))[roi]
                        t = hp(y(gt))[roi]
                        valid = np.ones_like(q, dtype=bool)
                        local.append(
                            dict(
                                group=group,
                                view=k,
                                method=key,
                                region=name,
                                lit_corr=corr(q, t, valid),
                                night_corr=corr(q, hp(ref)[roi], valid),
                                aligned_contrast=float(
                                    ((t - t.mean()) * q).mean() / max(1e-6, t.var())
                                ),
                            )
                        )
        save_csv(OUT / "metrics.csv", rows)
        save_csv(OUT / "regions.csv", local)
        summary = []
        for g, tag in dict.fromkeys((r["group"], r["method"]) for r in rows):
            subset = [r for r in rows if r["group"] == g and r["method"] == tag]
            assert len(subset) == 12
            summary.append(
                dict(
                    group=g,
                    method=tag,
                    **{
                        x: statistics.mean(r[x] for r in subset)
                        for x in list(subset[0])[3:]
                    },
                )
            )
        save_csv(OUT / "summary.csv", summary)
        print("completed", group, flush=True)
    print("done", len(rows), flush=True)


if __name__ == "__main__":
    main()
