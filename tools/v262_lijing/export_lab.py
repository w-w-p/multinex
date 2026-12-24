"""ONNX opset 17, original three-output ABI, real pos08 parity."""

import json
import numpy as np
import torch
import onnx
import onnxruntime as ort
from eval_lab import setup, frames, SOURCE, source_file, splits, prepare, EXP
from train_lab import pick


@torch.no_grad()
def export(net, name):
    key = splits()["dev"][0]
    x = prepare(frames(source_file(SOURCE, key, "off"))[29:34].reshape(5, -1))[
        0
    ].contiguous()
    out = EXP / name / "burst.onnx"
    torch.backends.cudnn.allow_tf32 = False
    ref = net(x)
    names = ["output", "merged", "support"]
    torch.onnx.export(
        net,
        x,
        str(out),
        input_names=["frames"],
        output_names=names,
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )
    onnx.checker.check_model(str(out))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 5
    ses = ort.InferenceSession(str(out), opts, providers=["CPUExecutionProvider"])
    values = ses.run(names, {"frames": x.cpu().numpy()})
    stats = dict(scene=key, model=name, bytes=out.stat().st_size, shape=list(x.shape))
    for k, v, p in zip(names, values, ref):
        err = np.abs(v - p.cpu().numpy()) * 255
        stats[k] = dict(mean=float(err.mean()), max=float(err.max()))
        assert np.isfinite(err).all() and err.max() < 0.1, stats
    (out.parent / "parity.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


if __name__ == "__main__":
    nets, chosen, _ = setup()
    for name in dict.fromkeys([chosen, pick(["D", "D2"]), "Sharp"]):
        export(nets[name], name)
