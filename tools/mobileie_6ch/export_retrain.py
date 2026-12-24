"""Export the retrained Slim checkpoints and verify the static graphs on CPU."""

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

if __package__:
    from .arch_mobileie_6ch import MobileIE6ChSlim, count_params
else:
    from arch_mobileie_6ch import MobileIE6ChSlim, count_params


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "experiments/mobileie_6ch_retrain_20261221"
OPSET = 13
TOLERANCE_DN = 0.05
SEED = 2026
CASES = {
    "avm": (768, "../quzao/lpdm_paper_avm/inputs/000010_1796801471584.png"),
    "lijing": (544, "datasets/lijing_0lc009b2_pairs_20261214/val/dark_1f/"
                    "office_02__pos01_20261212_194653_v0_f00.png"),
}


def inputs(domain, source):
    # Match the shootout's RGB conversion, ET resize and Lijing bottom padding.
    with Image.open(ROOT / source) as frame:
        image = frame.convert("RGB")
        if domain == "avm":
            image = image.resize((960, 768), Image.Resampling.BOX)
        rgb = np.asarray(image, dtype=np.float32) / 255
    if domain == "lijing":
        rgb = np.pad(rgb, ((0, 4), (0, 0), (0, 0)), mode="reflect")
    x = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).contiguous()
    yield "real", x
    yield "black", torch.zeros_like(x)
    yield "white", torch.ones_like(x)
    rng = torch.Generator().manual_seed(SEED)
    yield "dark_random", torch.rand(x.shape, generator=rng) * (40 / 255)


def verify(path, model, domain, source, shape):
    graph = onnx.load(path)
    onnx.checker.check_model(graph, full_check=True)
    if graph.opset_import[0].version != OPSET:
        raise ValueError(f"Unexpected ONNX opset in {path}")
    for tensor in [*graph.graph.input, *graph.graph.output]:
        if [d.dim_value for d in tensor.type.tensor_type.shape.dim] != shape:
            raise ValueError(f"Expected static {shape} for {tensor.name}")

    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    results = {}
    for label, x in inputs(domain, source):
        expected = model(x).numpy()
        actual = session.run(["output"], {"input": x.numpy()})[0]
        if list(expected.shape) != shape or actual.shape != expected.shape:
            raise ValueError(f"Unexpected {domain}/{label} output dimensions")
        diff = np.abs(expected - actual)
        peak = float(diff.max())
        if not np.isfinite(peak) or peak * 255 > TOLERANCE_DN:
            raise ValueError(f"{domain}/{label} max absolute error {peak * 255} DN")
        results[label] = {
            "max_abs": peak,
            "max_abs_dn": peak * 255,
            "mae_dn": float(diff.mean()) * 255,
        }
    return results


@torch.inference_mode()
def export(domain, height, source):
    ckpt = RUN / domain / "best_slim_101k.pth"
    weights = ckpt.read_bytes()
    state = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
    model = MobileIE6ChSlim().eval()
    model.load_state_dict(state["params"], strict=True)
    shape = [1, 3, height, 960]
    path = ckpt.parent / f"mobileie_6ch_{domain}_960x{height}.onnx"
    # Keep any existing export intact until the new graph passes CPU readback.
    with TemporaryDirectory(dir=ckpt.parent) as tmp:
        candidate = Path(tmp) / path.name
        torch.onnx.export(
            model, torch.zeros(shape), str(candidate), opset_version=OPSET,
            input_names=["input"], output_names=["output"], dynamo=False,
        )
        results = verify(candidate, model, domain, source, shape)
        candidate.replace(path)
    return {
        "checkpoint": str(ckpt.relative_to(ROOT)),
        "checkpoint_sha256": hashlib.sha256(weights).hexdigest(),
        "onnx": str(path.relative_to(ROOT)),
        "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
        "parameters": count_params(model),
        "shape": shape,
        "real_input": source,
        "samples": results,
        "max_abs_dn": max(row["max_abs_dn"] for row in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    report = {
        "device": "CPU FP32",
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "opset": OPSET,
        "tolerance_dn": TOLERANCE_DN,
        "random_seed": SEED,
        "models": {domain: export(domain, *args) for domain, args in CASES.items()},
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (RUN / "verification.json").write_text(text + "\n", encoding="utf-8")
    print(text)
