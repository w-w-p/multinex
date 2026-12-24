"""Regression checks for real static supervision, separate from synthetic pairs."""

import unittest
import cv2
import numpy as np
import torch
from data import reference_blocks, split_luma
from texture_loss import reliability, teacher, texture_terms, cost
from texture_quality import recover


class TextureTests(unittest.TestCase):
    def test_disjoint(self):
        for t in range(60):
            a, b = reference_blocks(t)

            def frames(group):
                return {8 * i + j for i in group for j in range(8)}

            self.assertEqual(len(frames(a) | frames(b) | set(range(t, t + 5))), 53)
        for invalid in (-1, 60):
            with self.assertRaises(ValueError):
                reference_blocks(invalid)

    def test_native_y_and_no_input_leak(self):
        x = torch.randint(0, 256, (64, 4, 8, 4), dtype=torch.uint8)
        sums = split_luma(x)
        for t in (0, 4, 7, 24, 48, 59):
            alt = x.clone()
            alt[t : t + 5] = 255
            for g in reference_blocks(t):
                v = sums[g].float().sum(0)
                torch.testing.assert_close(v, split_luma(alt)[g].float().sum(0))
                ref = x[..., ::2].reshape(64, 4, 16)[
                    [i * 8 + j for i in g for j in range(8)]
                ]
                torch.testing.assert_close(v, ref.float().sum(0))

    def test_dark_only(self):
        x = torch.full((1, 1, 64, 64), 16.0 / 255.0)
        d = torch.cat((x, x, x * 0), 1)
        p = x.repeat(1, 3, 1, 1) * 5
        g = p.clone()
        g[:, :, :, ::2] = 0.95
        for match in [False, True]:
            a = texture_terms(p, g, torch.ones_like(x), d, matched=match)
            b = texture_terms(p, p, torch.ones_like(x), d, matched=match)
            torch.testing.assert_close(a[5:], b[5:], atol=1e-6, rtol=0.0)
            self.assertGreater(float(a[0]), float(b[0]))

    def test_sign(self):
        y = torch.rand(2, 1, 64, 64) * 0.10 - 0.05
        self.assertEqual(float(reliability(y, -y, 0.1, 3).max()), 0.0)
        self.assertGreater(float(reliability(y, y, 0.1, 3).mean()), 0.9)
        pair = torch.cat((y + 0.1, y + 0.1, torch.zeros_like(y)), 1)
        self.assertGreater(float(teacher(pair)[0][0].std()), 0.01)

    def test_masks(self):
        d = torch.rand(2, 3, 64, 64) * 0.1
        d[:, 2] = 0.0
        g = torch.rand_like(d)
        pred = torch.rand_like(d, requires_grad=True)
        m = torch.zeros_like(d[:, :1])
        for matched in (False, True):
            terms = texture_terms(pred, g, m, d, matched=matched)
            self.assertEqual(float(cost(terms).detach()), 0.0)
            cost(terms).backward()
            self.assertTrue(torch.isfinite(pred.grad).all())
            self.assertEqual(float(pred.grad.abs().max()), 0.0)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        previous = cv2.getNumThreads()
        self.addCleanup(cv2.setNumThreads, previous)
        cv2.setNumThreads(2)
        self.frames = np.full((5, 1080, 1920, 2), 128, np.uint8)
        self.raw = self.frames.reshape(5, -1)
        self.y = self.frames[..., 0]
        self.y[:] = np.rint(15 + 3 * np.sin(np.arange(1920) * np.pi / 3))
        self.base = np.full((1080, 1920, 3), 100, np.float32)

    def test_repeatable_lines_and_motion_gate(self):
        y = recover(self.raw, self.base)[540, 300:1500, 0]
        self.assertGreater(y.std(), 2.0)
        self.assertGreater(np.corrcoef(y, self.y[4, 540, 300:1500])[0, 1], 0.95)
        self.y[:4] += 25
        np.testing.assert_array_equal(recover(self.raw, self.base), self.base)

    def test_flat_bright_and_invalid_input(self):
        self.y[:] = 15
        np.testing.assert_allclose(
            recover(self.raw, self.base), self.base, atol=1e-4, rtol=0
        )
        self.y[:] = 90
        self.base[:, ::2, :] = 150
        np.testing.assert_array_equal(recover(self.raw, self.base), self.base)
        for raw in [self.raw[1:], self.raw.view(np.int8)]:
            with self.assertRaises(ValueError):
                recover(raw, self.base)
        with self.assertRaises(ValueError):
            recover(self.raw, self.base[..., 0])


if __name__ == "__main__":
    unittest.main()
