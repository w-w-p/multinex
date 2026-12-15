"""Validate the archived AVM snapshots without requiring training data."""

import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from orin_lijing_deploy.infer_orin_lijing import PyTorchRunner, pad_to_mult32

WEIGHTS = ROOT / "pretrained_weights" / "avm"
ARCH = ROOT / "basicsr" / "models" / "archs" / "MultinexV2_arch.py"


def test_avm_checkpoints():
    with (WEIGHTS / "checkpoints.csv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    checksums = {}
    for line in (WEIGHTS / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split()
        checksums[filename] = digest
    assert len(records) == len(checksums) > 0
    assert {row["file"] for row in records} == set(checksums) == {p.name for p in WEIGHTS.glob("*.pth")}

    image = np.random.default_rng(42).uniform(0, 35, (61, 91, 3)).astype(np.float32)
    padded, h, w = pad_to_mult32(image)
    for row in records:
        path = WEIGHTS / row["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checksums[path.name]
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        assert ckpt.get("arch", "v2") == row["architecture"]
        assert ckpt["epoch"] == int(row["epoch"])
        assert ckpt["base_ch"] == int(row["base_ch"])
        assert int(ckpt.get("bn_folded", False)) == int(row["bn_folded"])
        runner = PyTorchRunner(str(path), str(ARCH), fp16=False)
        pred = runner.infer(padded)[:h, :w]
        assert pred.shape == image.shape and np.isfinite(pred).all(), path.name
        assert 0 <= pred.min() < pred.max() <= 255, path.name


if __name__ == "__main__":
    test_avm_checkpoints()
    print("All AVM checkpoints passed.")
