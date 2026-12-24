"""Fixed-shape export for TensorRT 8.5. The 8 padded rows are removed after inference."""

import argparse
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
from network import V26
from photometry import pack


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    print("Checkpoint step", ckpt["step"], "selection loss", ckpt["dev_loss"])
    model = V26()
    model.load_state_dict(ckpt["state"])
    return model.eval()


@torch.no_grad()
def export(args):
    net = load(args.run / "best.pt")
    folder = next((args.cache / "train").glob("pos08_*_v0"))
    one, five, support = [
        np.load(folder / (name + ".npy")).astype(np.float32)
        for name in ("one", "five", "support")
    ]
    x = pack(one, five, support / 255.0)
    x = torch.from_numpy(x.transpose(2, 0, 1)[None].copy() / 255.0)
    dest = args.run / "v26.onnx"
    torch.onnx.export(
        net,
        x,
        str(dest),
        input_names=["frames"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(dest))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    sess = ort.InferenceSession(str(dest), opts, providers=["CPUExecutionProvider"])
    ref = net(x).numpy()
    out = sess.run(None, {"frames": x.numpy()})[0]
    delta = np.abs(out - ref) * 255.0
    print("Full frame torch vs ONNX mean/max abs DN", delta.mean(), delta.max())
    if not np.isfinite(delta).all() or delta.max() > 0.05:
        raise ValueError("export mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    export(p.parse_args())
