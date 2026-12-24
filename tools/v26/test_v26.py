"""CPU invariants. Run with python3 -B tools/v26/test_v26.py."""

import unittest
import numpy as np
import torch
from photometry import finish, pack
from network import V26
from quality import hq, _directional
from train import sample, loss_terms, structure, objective


class TestV26(unittest.TestCase):
    def test_single_frame_and_border(self):
        y = np.full((1080, 1920, 3), 20, np.float32)
        x = pack(y)
        self.assertEqual(x.shape, (1088, 1920, 7))
        self.assertTrue(np.array_equal(x[:, :, :3], x[:, :, 3:6]))
        self.assertEqual(float(x[:, :, 6].max()), 0.0)
        self.assertTrue(np.array_equal(x[1079], x[-1]))
        with self.assertRaises(ValueError):
            pack(y, y, np.zeros((8, 8), np.float32))

    def test_bright_guard(self):
        a = np.full((64, 128, 3), 90, np.float32)
        p = np.full_like(a, 21.0)
        self.assertTrue(np.array_equal(a, finish(p, a)))
        self.assertTrue(np.array_equal(a, hq(a, a, p, a, a[:, :, 0])))
        a[:] = 17.0
        a[30, 22] = 255.0
        self.assertTrue(np.array_equal(finish(p, a)[30, 22], a[30, 22]))

    def test_evidence(self):
        flat = np.full((64, 128, 3), 18, np.float32)
        signal, confidence = _directional(flat[:, :, 0] * 0.0)
        self.assertFalse(signal.any() or confidence.any())
        patch = flat.copy()
        patch[::2] += 2.0
        full = flat * 5
        out = hq(flat, patch, full, full, np.zeros_like(flat[:, :, 0]))
        self.assertTrue(np.array_equal(out, full))
        rows = np.arange(64)[:, None]
        _, w = _directional(
            np.broadcast_to(np.sin(2 * np.pi * rows / 6) * 2, (64, 128)).astype("f")
        )
        self.assertGreater(float(w.mean()), 0.5)

    def test_mixed_training_and_gradients(self):
        torch.manual_seed(8)
        data = [
            (
                torch.randint(0, 255, (1080, 1920, 11), dtype=torch.uint8),
                torch.ones(2, 3),
            )
        ]
        x, gt, m = sample(data, 3, 64, "cpu", detail=True, mix=True)
        model = V26()
        pred = model(x)
        self.assertEqual(pred.shape, gt.shape)
        total = objective(loss_terms(pred, gt, m)) + structure(pred, gt, m)
        total.backward()
        self.assertTrue(
            all(
                t.requires_grad and t.grad is not None and torch.isfinite(t.grad).all()
                for t in model.parameters()
            )
        )
        self.assertEqual(sum(t.numel() for t in model.parameters()), 16350531)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
