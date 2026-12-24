"""Compare frozen checkpoints on the same full-grid SID exposures."""

import csv
import json

import cv2
import numpy as np
import torch
from evaluate import diagnostic, predict, save, weight
from fit262 import EXTRA, ROOT, batch, build, devset, meta, sid
from paths262 import REPORT
from torch.nn import functional as F


def write(name, rows):
    with (REPORT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def forward(net, x, pad=True):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if pad:
            return net(F.pad(x, (8, 8, 8, 8), mode="reflect"))[0][
                :, :, 8:-8, 8:-8
            ].float()
        return net(x)[0].float()


def measure(p, gt, m):
    torch.backends.cudnn.allow_tf32 = False
    a = dict(zip(sid.KEYS, sid.metrics(p, gt)[0].tolist()))
    a.update(diagnostic(sid.Y(p), sid.Y(gt)))

    def safe(v):
        return (m * v).mean() / m.mean().clamp_min(1e-5)

    a["valid_psnr"] = -10 * safe((p - gt).square()).log10().item()
    a["valid_chroma_dn"] = 255 * safe(((p - sid.Y(p)) - (gt - sid.Y(gt))).abs()).item()
    a["excluded_pct"] = 100 * (1 - m.mean().item())
    torch.backends.cudnn.allow_tf32 = True
    return a


def stress(models):
    # Hold frame 5 still. Translate only the four history frames. No use in selection.
    rows = []
    old = devset(False)
    new = devset(True)
    for tag, net in models.items():
        if tag == "mx5":
            continue
        total = np.zeros(4)
        for x, g, v in old if tag in ("v261", "A") else new:
            clean = forward(net, x, False).clamp(0, 1)
            z = x.clone()
            z[:, :12] = torch.roll(x[:, :12], 16, 3)
            perturbed = forward(net, z, False).clamp(0, 1)
            mask = ((sid.Y(g) - torch.roll(sid.Y(g), 16, 3)).abs() > 0.08).float() * v
            mask[:, :, :32] = mask[:, :, -32:] = mask[:, :, :, :32] = mask[
                :, :, :, -32:
            ] = 0
            for i, (a, b) in enumerate(
                ((clean, g), (perturbed, g), (perturbed, clean))
            ):
                total[i] += ((sid.Y(a) - sid.Y(b)).abs() * mask).sum().item() * 255
            total[3] += mask.sum().item()
        rows.append(
            dict(
                model=tag,
                clean_mae=total[0] / total[3],
                shifted_mae=total[1] / total[3],
                sensitivity=total[2] / total[3],
                pixels=int(total[3]),
            )
        )
    write("stress", rows)


@torch.inference_mode()
def run():
    sid.initialize()
    cv2.setNumThreads(2)
    REPORT.mkdir(parents=True, exist_ok=True)
    models = {"mx5": weight("mx5", 40), "v261": weight("v5", 40)}
    for k in ["A", "B", "C2", "D"]:
        d = ROOT / k
        ck = torch.load(d / "best.pt", weights_only=True, map_location="cpu")
        best = max(
            csv.DictReader((d / "metrics.csv").read_text().splitlines()),
            key=lambda a: float(a["score"]),
        )
        assert ck["step"] == int(best["step"])
        models[k] = build(k[0], d / "best.pt").eval()
    c = torch.load(ROOT / "C/best.pt", weights_only=True, map_location="cpu")
    b = torch.load(ROOT / "B/best.pt", weights_only=True, map_location="cpu")
    assert c["step"] == 0 and all(
        torch.equal(x, b["state"][key]) for key, x in c["state"].items()
    )
    stress(models)
    rows = []
    for group, test in [
        ("old10", sid.selected("test")),
        ("new8", [r for r in EXTRA if r["split"] == "test"]),
    ]:
        for row in test:
            scene = row["scene"]
            path = REPORT / "full" / scene
            path.mkdir(parents=True, exist_ok=True)
            tile = sid.load(row)[None]
            raw, g = sid.unpack(tile)
            x, _, m = batch(tile, *meta([row]), True)
            save(path / "gt.png", g)
            save(path / "input.png", sid.render(raw[:, 12:] / row["ratio"]))
            save(path / "mean.png", sid.render(raw.view(1, 5, 3, sid.H, sid.W).mean(1)))
            for tag, net in models.items():
                if tag in ("mx5", "v261"):
                    p = predict(net, "mx5" if tag == "mx5" else "v5", raw)
                else:
                    p = forward(net, sid.inputs(raw, "v5") if tag == "A" else x)
                assert p.shape == g.shape and torch.isfinite(p).all()
                p = p.clamp(0, 1)
                a = measure(p, g, m)
                save(path / (tag + ".png"), p)
                rows.append(
                    dict(
                        scene=scene,
                        group=group,
                        ratio=row["ratio"],
                        model=tag,
                        near_gt=sid.meets(a),
                        **a,
                    )
                )
            print(
                group,
                scene,
                round(rows[-1]["psnr"], 3),
                round(rows[-1]["hp_corr"], 4),
                flush=True,
            )
            write("scenes", rows)
    assert len(rows) == 18 * len(models)
    averages = []
    for group in ["old10", "new8", "all18"]:
        for tag in models:
            sub = [
                r
                for r in rows
                if (group == r["group"] or group == "all18") and r["model"] == tag
            ]
            means = {k: float(np.mean([r[k] for r in sub])) for k in a}
            averages.append(
                dict(
                    group=group,
                    model=tag,
                    n=len(sub),
                    near_gt=sum(r["near_gt"] for r in sub),
                    **means,
                )
            )
    write("summary", averages)
    (REPORT / "summary.json").write_text(json.dumps(averages, indent=2))


if __name__ == "__main__":
    run()
