"""Export the fixed-size deployment graphs and compare against unmodified Slim."""

import copy
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

if __package__:
    from . import export_retrain as base
else:
    import export_retrain as base


RUN = base.ROOT / "experiments/mobileie_6ch_shadow_20261222"


@torch.inference_mode()
def export(domain, height, source):
    ckpt = RUN / domain / "best_slim_101k.pth"
    data = ckpt.read_bytes()
    reference = base.MobileIE6ChSlim().eval()
    reference.load_state_dict(
        torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)["params"]
    )
    shape = [1, 3, height, 960]
    # ORT's global reduction over the entire 1x feature map accumulates FP32
    # error on uniform images. Equal-area tiles preserve the global mean.
    model = copy.deepcopy(reference)
    assert height % 8 == 0 and shape[-1] % 8 == 0
    model.hdpa_1x.att_g[0] = torch.nn.Sequential(
        torch.nn.AvgPool2d(8, 8), torch.nn.AdaptiveAvgPool2d(1)
    )
    path = ckpt.parent / f"mobileie_6ch_{domain}_960x{height}.onnx"
    with TemporaryDirectory(dir=ckpt.parent) as tmp:
        candidate = Path(tmp) / path.name
        torch.onnx.export(
            model,
            torch.zeros(shape),
            str(candidate),
            opset_version=base.OPSET,
            input_names=["input"],
            output_names=["output"],
            dynamo=False,
        )
        results = base.verify(candidate, reference, domain, source, shape)
        candidate.replace(path)
    return dict(
        checkpoint=str(ckpt.relative_to(base.ROOT)),
        checkpoint_sha256=hashlib.sha256(data).hexdigest(),
        onnx=str(path.relative_to(base.ROOT)),
        onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        bytes=path.stat().st_size,
        parameters=base.count_params(reference),
        shape=shape,
        real_input=source,
        samples=results,
        max_abs_dn=max(item["max_abs_dn"] for item in results.values()),
    )


def main():
    torch.set_num_threads(4)
    report = {
        "device": "CPU FP32",
        "torch": torch.__version__,
        "onnxruntime": base.ort.__version__,
        "opset": base.OPSET,
        "tolerance_dn": base.TOLERANCE_DN,
        "random_seed": base.SEED,
        "global_mean": "1x HDPA only, non-overlapping 8x8 means then global mean. Compared with original PyTorch reduction.",
        "models": {d: export(d, *args) for d, args in base.CASES.items()},
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (RUN / "verification.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
