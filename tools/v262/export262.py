"""Static 1080p ONNX and matching held-out encoded half input for target parity checks."""

import argparse
import json

import numpy as np
import onnx
import torch
from fit262 import ROOT, batch, build, meta, sid
from torch.nn import functional as F


@torch.no_grad()
def export(stage, case):
    d = ROOT / stage
    assert (d / "done.json").is_file() and stage in ["A", "B", "C", "C2", "D"]
    net = build(stage[0], d / "best.pt").eval()
    row = next(p for p in sid.selected("test") if p["scene"] == case)
    tile = sid.load(row)[None, 172:1252, 104:2024]
    x, _, _ = batch(tile, *meta([row]), net.protect)
    x = F.pad(x, (0, 0, 0, 8), mode="replicate").half().float().contiguous()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ref = net(x)[0]
    assert torch.isfinite(ref).all()
    sample = ROOT / (case + ("_encoded.npy" if net.protect else "_encoded_A.npy"))
    arr = x.half().cpu().numpy()
    if not sample.is_file():
        np.save(sample, arr)
    else:
        assert np.array_equal(np.load(sample), arr)
    np.save(d / "reference.npy", ref[0, :, :1080].cpu().numpy().astype(np.float16))
    path = d / "burst.onnx"
    torch.onnx.export(
        net,
        x,
        str(path),
        input_names=["frames"],
        output_names=["output", "merged", "support"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )
    onnx.checker.check_model(str(path))
    result = dict(
        stage=stage,
        scene=case,
        encoded_input=sample.name,
        shape=list(x.shape),
        size=path.stat().st_size,
        step=torch.load(d / "best.pt", map_location="cpu", weights_only=True)["step"],
    )
    (d / "export.json").write_text(json.dumps(result))
    print(result, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="+")
    ap.add_argument("--case", default="10082")
    args = ap.parse_args()
    sid.initialize()
    for stage in args.stage:
        export(stage, args.case)
