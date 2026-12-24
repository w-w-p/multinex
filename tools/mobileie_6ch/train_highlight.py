"""Train the AVM low-resolution pedestal kernels on synthetic white lights.

Cache pre-head features from training frames, then optimize a small linear
least-squares problem. This leaves all deployment operators unchanged.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .train_detail import AVM, OUT, MobileIE6ChSlim, rgb, save
else:
    from train_detail import AVM, OUT, MobileIE6ChSlim, rgb, save


def inputs(keys, seed):
    rng = np.random.default_rng(seed)
    for key in keys:
        src = rgb(AVM / "paired_png" / "low" / (key + ".png"))
        src = cv2.resize(src, (960, 768), interpolation=cv2.INTER_AREA)
        for exposure in (0.08, 0.16, 0.25, 0.42, 0.75):
            frame = src.astype(np.float32) * (exposure / 255.0)
            frame *= np.array(
                [rng.uniform(0.15, 0.82), 1.0, rng.uniform(0.12, 0.72)], np.float32
            )
            lights = np.zeros(frame.shape[:2], np.float32)
            # One small source in an otherwise dark field. Tiling lamps
            # changes the global attention statistics of the network.
            center = (int(rng.integers(90, 870)), int(rng.integers(90, 678)))
            cv2.circle(lights, center, int(rng.integers(17, 38)), 1.0, -1)
            alpha = cv2.GaussianBlur(lights, (15, 15), rng.uniform(1.5, 4.0))[..., None]
            frame = frame * (1 - alpha) + alpha
            if exposure < 0.32:
                frame = cv2.GaussianBlur(frame, (11, 11), rng.uniform(1.0, 4.0))
            yield torch.from_numpy(frame.clip(0, 1)).permute(2, 0, 1)[None].contiguous()


@torch.inference_mode()
def collect(model, keys, seed):
    gen = torch.Generator().manual_seed(seed)
    features = []
    handle = model.s8_illum6.register_forward_pre_hook(
        lambda _m, inputs: features.append(inputs[0])
    )
    pos, neg = [], []
    try:
        for x in inputs(keys, seed):
            model(x)
            h = features.pop()
            a = F.unfold(h, 3, padding=1)[0].T
            a = torch.cat([a, torch.ones(len(a), 1)], 1)
            light = F.avg_pool2d(x.amin(1, keepdim=True), 8, 8).flatten()
            core = (light > 0.97).nonzero().flatten()
            ambient = (light < 0.65).nonzero().flatten()
            pos.append(a[core[torch.randperm(len(core), generator=gen)[:96]]])
            neg.append(a[ambient[torch.randperm(len(ambient), generator=gen)[:512]]])
    finally:
        handle.remove()
    return torch.cat(pos).double(), torch.cat(neg).double()


def measure(params, base, white, ambient):
    logits = white @ params
    err = (torch.tanh(ambient @ params) - torch.tanh(ambient @ base)) * 51
    return dict(
        min_logit=float(logits.min()),
        below_zero=int((logits < 0).any(dim=1).sum()),
        ambient_mae_dn=float(err.abs().mean()),
        ambient_p99_dn=float(torch.quantile(err.abs(), 0.99)),
    )


def fit(base, positive, negative):
    # Penalize changes on nonsaturated regions, especially wherever tanh is
    # still sensitive. Ridge regularization controls poorly observed channels.
    fitted = []
    for column in base.T:
        importance = 0.08 + (1 - torch.tanh(negative @ column).square()).square()
        gram = (negative.T * importance) @ negative / len(negative)
        gram += 0.0005 * torch.eye(len(column))
        logits = positive @ column
        w = column.clone()
        for _ in range(10):
            index = positive @ w < 1.3
            if not index.any():
                break
            x = positive[index]
            weight = 1.0 / len(positive)
            # Damped Gauss-Newton for a squared hinge margin on white cores.
            target = 1.3 - logits[index]
            update = torch.linalg.solve(gram + weight * x.T @ x, weight * x.T @ target)
            w = torch.lerp(w, column + update, 0.6)
        fitted.append(w)
    return torch.stack(fitted, 1)


def run(root):
    folder = root / "avm"
    path = folder / "best_slim_101k.pth"
    info = folder / "highlight_fit.json"
    if info.exists():
        raise FileExistsError(info)
    parent = path.read_bytes()
    state = torch.load(path, map_location="cpu", weights_only=True)
    metadata = json.loads((folder / "train_summary.json").read_text())
    model = MobileIE6ChSlim().eval()
    model.load_state_dict(state["params"])
    train = collect(model, metadata["training"], 313)
    dev = collect(model, metadata["dev"], 730)
    layer = model.s8_illum6
    base = (
        torch.cat([layer.weight[3:].flatten(1), layer.bias[3:, None]], 1)
        .detach()
        .T.double()
    )
    fitted = fit(base, *train)
    metrics = dict(
        initial_sha256=hashlib.sha256(parent).hexdigest(),
        training=metadata["training"],
        dev=metadata["dev"],
        train_n=len(train[0]),
        dev_n=len(dev[0]),
        before=measure(base, base, *dev),
        after=measure(fitted, base, *dev),
        train_before=measure(base, base, *train),
        train_after=measure(fitted, base, *train),
    )
    print(json.dumps(metrics), flush=True)
    if not (
        torch.isfinite(fitted).all()
        and metrics["after"]["min_logit"] > metrics["before"]["min_logit"]
        and metrics["after"]["ambient_mae_dn"] < 1.0
    ):
        raise ArithmeticError("Calibration rejected on dev frames")
    with torch.no_grad():
        layer.weight[3:].copy_(fitted.T[:, :-1].reshape_as(layer.weight[3:]))
        layer.bias[3:].copy_(fitted[-1])
    state["params"] = model.state_dict()
    state["highlight_calibrated"] = True
    (folder / "before_highlight.pth").write_bytes(parent)
    save(path, state)
    metrics["final_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    info.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    torch.set_num_threads(5)
    cv2.setNumThreads(1)
    run(p.parse_args().out)
