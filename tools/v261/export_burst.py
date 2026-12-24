"""Full-frame parity on a held-out development burst, before engine build."""

import argparse
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
from burst_net import BurstNet
from prepare_full import source_file, SOURCE, frames
from runtime import pack5


@torch.no_grad()
def export(folder, source, cache):
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    net = BurstNet().eval()
    net.load_state_dict(checkpoint["state"])
    key = json.loads((folder / "config.json").read_text())["split"]["dev"][0]
    path = source_file(source, key, "off")
    raw = frames(path)[29:34].reshape(5, -1)
    x = pack5(raw)[2]
    x = torch.from_numpy((x.transpose(2, 0, 1)[None] / 255.0).copy())
    dst = folder / "burst.onnx"
    names = ["output", "merged", "support"]
    torch.onnx.export(
        net,
        x,
        str(dst),
        input_names=["frames"],
        output_names=names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(dst))
    ref = net(x)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    sess = ort.InferenceSession(str(dst), opts, providers=["CPUExecutionProvider"])
    vals = sess.run(names, {"frames": x.numpy()})
    stats = {"step": checkpoint["step"], "view": key}
    for name, a, b in zip(names, vals, ref):
        delta = np.abs(a - b.numpy()) * 255.0
        stats[name] = dict(mean=float(delta.mean()), max=float(delta.max()))
        if not np.isfinite(delta).all() or delta.max() > 0.1:
            raise ValueError(stats)
    print(stats, flush=True)
    (folder / "parity.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--source", type=Path, default=SOURCE)
    a = p.parse_args()
    export(a.run, a.source, None)
