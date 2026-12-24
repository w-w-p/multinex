"""Export the Lijing checkpoints for both fixed input sizes on the training host."""

import argparse
from pathlib import Path

import onnx
import torch
from train_lab import load_model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parent / "models"
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for name in ["D", "Sharp"]:
        model = load_model(name)
        for width, height in [(640, 384), (1920, 1088)]:
            tensor = torch.rand(1, 15, height, width, device="cuda") * 0.18
            path = args.output / (name + ("-640" if width == 640 else "") + ".onnx")
            torch.onnx.export(
                model,
                tensor,
                str(path),
                input_names=["frames"],
                output_names=["output", "merged", "support"],
                opset_version=17,
                dynamo=False,
                do_constant_folding=True,
            )
            onnx.checker.check_model(str(path))
            print(path, flush=True)


if __name__ == "__main__":
    main()
