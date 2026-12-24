"""One full-grid pass per held-out scene. Save model outputs without local grading."""

import argparse
import json
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import study as s


def save(p, im):
    v = im[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy()
    assert v.shape == (s.H, s.W, 3) and cv2.imwrite(
        str(p), v[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
    )


def diagnostic(y, g):
    # Band agreement after 4x area pooling and residual variation on the flattest GT regions.
    def hp4(v):
        return s.hp(F.avg_pool2d(v, 4))

    a, b = hp4(y), hp4(g)
    c = torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1]

    def var(v):
        w = s.hp(v)
        return F.avg_pool2d(w.square(), 32).flatten()

    gvar = var(g)
    flat = gvar <= torch.quantile(gvar, 0.2)
    return {
        "corr4": c.item(),
        "flat_dn": 255 * var(y)[flat].mean().sqrt().item(),
        "flat_gt_dn": 255 * gvar[flat].mean().sqrt().item(),
    }


def weight(name, n):
    net, _ = s.model(name)
    if n:
        d = s.OUT / f"{name}_{n}"
        log = [json.loads(r) for r in (d / "metrics.jsonl").read_text().splitlines()]
        assert (
            log[-1]["step"] == json.loads((d / "config.json").read_text())["steps"]
        ), d
        ckpt = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
        assert ckpt["step"] == max(log, key=lambda x: x["score"])["step"]
        net.load_state_dict(ckpt["state"], strict=True)
    return net.eval()


def predict(net, name, x):
    a = s.inputs(x, name)
    if name == "v5":
        a = F.pad(a, (8, 8, 8, 8), mode="reflect")
        return s.predict(net, a, name)[:, :, 8:-8, 8:-8]
    return s.predict(net, a, name)


@torch.inference_mode()
def run(tags):
    cv2.setNumThreads(2)
    s.initialize()
    assert torch.cuda.get_device_name().endswith("5090")
    groups = {}
    for tag in tags:
        if tag == "base":
            continue
        name, n = tag.split("_")
        groups[tag] = weight(name, int(n))
    report = s.REPORT
    report.mkdir(exist_ok=True, parents=True)
    table = {k: [] for k in groups}
    if "base" in tags:
        table.update(one=[], avg=[])
    contact = []
    for row in s.selected("test"):
        scene = row["scene"]
        path = report / "full" / scene
        path.mkdir(exist_ok=True, parents=True)
        x, g = s.unpack(s.load(row)[None])
        imgs = {}
        if "base" in tags:
            save(path / "gt.png", g)
            save(path / "dark.png", s.render(x[:, :3] / row["ratio"]))
            imgs["one"] = s.render(x[:, :3])
            imgs["avg"] = s.render(x.reshape(1, 5, 3, s.H, s.W).mean(1))
            thumb = cv2.imread(str(path / "gt.png"))
            thumb = cv2.resize(thumb, (410, 274), interpolation=cv2.INTER_AREA)
            cv2.putText(
                thumb,
                scene,
                (12, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                thumb,
                scene,
                (12, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            contact.append(thumb)
        for tag, net in groups.items():
            imgs[tag] = predict(net, tag.split("_")[0], x)
        for tag, p in imgs.items():
            assert p.shape == g.shape and torch.isfinite(p).all()
            p = p.clamp(0, 1)
            # Use FP32 convolutions for the full-frame SSIM and high-pass metrics.
            torch.backends.cudnn.allow_tf32 = False
            m = dict(zip(s.KEYS, s.metrics(p, g)[0].tolist()))
            m.update(diagnostic(s.Y(p), s.Y(g)))
            torch.backends.cudnn.allow_tf32 = True
            if tag not in ("mx5_8", "mx5_20", "v5_8", "v5_20"):
                save(path / (tag + ".png"), p)
            table[tag].append(
                dict(
                    scene=scene, ratio=row["ratio"], model=tag, near_gt=s.meets(m), **m
                )
            )
        print("measured", scene, list(imgs), flush=True)
    if contact:
        assert cv2.imwrite(
            str(report / "gt_contact.jpg"),
            np.vstack([np.hstack(contact[j : j + 2]) for j in range(0, 10, 2)]),
        )
    for tag, rows in table.items():
        (s.OUT / f"test_{tag}.json").write_text(json.dumps(rows, indent=2))
        print(
            tag,
            {key: round(np.mean([r[key] for r in rows]), 4) for key in s.KEYS},
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+")
    run(parser.parse_args().tags)
