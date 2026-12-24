"""Evaluate only the two new V26.2 D checkpoints, without any external pretrained model."""

import json
import os
from pathlib import Path
import statistics
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scratch_d import Lab, ROOT, EXP, OUT, data, splits, digest
from eval_v26 import measure, save, save_csv, y, hp, corr

sys.path.insert(0, str(ROOT / "orin_lijing_deploy"))
from v25_native1080p_mf import unpack_yuyv_planes, yuv422_planes_to_rgb  # noqa: E402

RAW = Path(os.environ.get("MULTINEX_DATA_ROOT", ROOT / "../../../data")) / "night_pairs"


def new_models():
    hashes = {}
    nets = {}
    first = None
    for tag in ("lit", "matched"):
        dst = EXP / tag
        cfg = json.loads((dst / "config.json").read_text())
        cov = json.loads((dst / "coverage.json").read_text())
        assert (
            cfg["pretrained"] is None
            and cfg["init"] == "fresh"
            and cfg["frozen"] == []
            and cfg["teacher"] is None
        )
        assert cfg["script_sha"] == data.sha(Path(__file__).with_name("scratch_d.py"))
        assert (
            cfg["data_sha"] == data.sha(Path(data.__file__))
            and cfg["split"] == splits()
        )
        for row in (cov, json.loads((dst / "best_coverage.json").read_text())):
            assert (
                min(row["combination_counts"]) > 0
                and min(min(a) for a in row["frame_counts"].values()) > 0
            )
        ck = data.read(dst / "best.pt")
        assert (
            ck["init"] == "fresh"
            and ck["kind"] == tag
            and ck["step"] == cov["best_step"]
        )
        assert ck["calibration"] == cfg["calibration"]
        torch.manual_seed(cfg["seed"])
        net = Lab(ck["calibration"], compact=True)
        init = digest(net)
        assert init == cfg["initial_parameters_sha256"]
        check = (
            init,
            cfg["calibration"],
            cov["frame_counts"],
            cov["combination_counts"],
        )
        if first is None:
            first = check
        assert first == check
        net.load_state_dict(ck["state"], strict=True)
        assert digest(net) != init
        nets[tag] = net.cuda().eval().to(memory_format=torch.channels_last)
        hashes[tag] = dict(
            sha256=data.sha(dst / "best.pt"),
            init=init,
            step=ck["step"],
            path=str((dst / "best.pt").relative_to(ROOT)),
        )
    (OUT / "weights.json").write_text(json.dumps(hashes, indent=2))
    return nets


def burst(group, k, warps):
    if group == "native1080":
        take, cam = k.rsplit("_v", 1)
        path = RAW / (take.replace("__", "/") + "_off") / ("video" + cam + ".yuyv")
        assert path.stat().st_size == 64 * 1080 * 1920 * 2
        r = np.memmap(path, dtype="uint8", mode="r", shape=(64, 1920 * 1080 * 2))
        f = np.stack(
            [yuv422_planes_to_rgb(*unpack_yuyv_planes(r[i])) for i in range(30, 35)]
        )
        ref = r.reshape(64, 1080, 1920, 2)[
            list(range(7, 29)) + list(range(37, 59)), :, :, 0
        ].mean(0, dtype=np.float32)
        g = cv2.imread(str(ROOT / "video_outputs/v261_texture" / k / "gt.png"))[
            :, :, ::-1
        ].astype("f")
        m = cv2.imread(str(data.DATA / "val/mask" / (k + ".png")), 0)
        m = cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST)
        m = cv2.warpAffine(
            m,
            np.asarray(warps[k], dtype="f"),
            (1920, 1080),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        )
    else:
        frames, g, mask, _ = data.sample(k, "train" if group == "train540" else "val")
        f = frames[:5].astype("f")
        ref = y(frames[5:].mean(0, dtype=np.float32))
        m = mask[:, :, 0]
        g = g.astype("f")
    return f, g, m, ref


def tensor(ims):
    return torch.from_numpy(np.ascontiguousarray(ims)).cuda().permute(0, 3, 1, 2)


@torch.inference_mode()
def main():
    cv2.setNumThreads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    nets = new_models()
    warp = json.loads(
        (ROOT / "video_outputs/isx031_static_check/registration.json").read_text()
    )
    assert sorted(warp) == splits()["compare"]
    rows = []
    local = []
    for group in ["png540", "native1080", "train540"]:
        keys = splits()["train" if group == "train540" else "compare"]
        for k in keys:
            print(group, k, flush=True)
            folder = OUT / group / k
            save_view = group != "train540" or k in keys[::4]
            if save_view:
                folder.mkdir(parents=True, exist_ok=True)
            frames, gt, m, ref = burst(group, k, warp)
            one = frames[-1]
            h, w = one.shape[:2]
            gain = data.gain_rgb(one)
            x = tensor(frames * gain).reshape(1, 15, h, w) / 255
            inp = F.pad(x, (0, 0, 0, (-h) % 32), mode="replicate").contiguous(
                memory_format=torch.channels_last
            )
            if save_view:
                save(folder / "gt.png", gt)
            avg = frames.mean(0)
            # A deterministic display curve only for the non-network comparison.
            base = avg * gain / 255.0
            base = 255.0 * base * (1.14 / (0.14 + y(base)))[:, :, None]
            imgs = {"raw": one, "merged": avg, "tone": base}
            for key, net in nets.items():
                out = net(inp)[0][0, :, :h, :w].permute(1, 2, 0).cpu().numpy() * 255
                assert np.isfinite(out).all()
                imgs[key] = out
            if save_view:
                for name, img in imgs.items():
                    save(folder / (name + ".png"), img)
            # Use exported PNG precision for the same comparisons as the V26 Lab run.
            border = 18 if h == 540 else 36
            b = 9 if h == 540 else 19
            m = cv2.erode(m, np.ones((b, b), "uint8")) > 127
            m[:border] = m[-border:] = False
            m[:, :border] = m[:, -border:] = False
            assert m.mean() > 0.45
            power = cv2.blur(hp(ref) ** 2, (11, 11))
            flat = m & (power <= np.median(power[m]))
            for key, img in imgs.items():
                img = np.rint(img).clip(0, 255).astype("f")
                rows.append(measure(group, k, key, img, gt, m, ref, flat))
                if group != "train540" and k in (keys[0], keys[5]):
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
            assert len(subset) == (32 if g == "train540" else 12)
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
