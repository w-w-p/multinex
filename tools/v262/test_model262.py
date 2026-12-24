"""Contract and signal tests. No external data or GPU needed."""

import unittest

import torch
from model262 import V262, encode, highlight, sensor_safe


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(262)
        torch.set_num_threads(2)

    @torch.inference_mode()
    def test_identity_detail_initialization(self):
        net = V262("A").eval()
        x = encode(torch.rand(1, 15, 64, 96), False)
        out, merged, count = net(x)
        expected = net.core(torch.cat((merged, x[:, 12:], count), 1)).clamp(0, 1)
        self.assertTrue(torch.equal(out, expected))
        self.assertEqual(sum(t.numel() for t in net.detail.parameters()), 34946)

    def test_shoulder_and_clip(self):
        wb = torch.tensor([2, 1, 2.6]).reshape(1, 3, 1, 1)
        ratio = torch.full((1, 1, 1, 1), 100.0)
        values = torch.tensor([0.001, 0.002, 0.01, 0.25, 1.0]).reshape(1, 1, 1, 5)
        x = (wb * values * ratio).repeat(1, 5, 3, 1)
        p = sensor_safe(x, wb, ratio)
        self.assertTrue(torch.equal(p[..., :-1], x[..., :-1]))
        self.assertLess(float(p[..., -1].std()), 1e-4)
        q = encode(p, True)
        self.assertTrue(torch.equal(q[..., :2], encode(x, False)[..., :2]))
        self.assertLessEqual(float(q.max()), 1.0)
        self.assertLess(
            (q[:, 0, 0, 3] - 0.07 - 2 * (q[:, 1, 0, 3] - 0.07)).abs().item(), 1.0e-5
        )
        w, col = highlight(q[:, :3, :, 4:].expand(-1, -1, 3, 3))
        self.assertGreater(float(w.min()), 0.99)
        self.assertLess(float(col.std()), 1e-4)

    @torch.inference_mode()
    def test_shapes_and_channel_contract(self):
        x = torch.rand((1, 15, 64, 96)) * 0.25
        for tag in ["B", "D"]:
            net = V262(tag).eval()
            out, merged, s = net(x)
            self.assertEqual(tuple(out.shape), (1, 3, 64, 96))
            self.assertEqual(tuple(merged.shape), tuple(out.shape))
            self.assertEqual(tuple(s.shape), (1, 1, 64, 96))
            self.assertTrue(torch.isfinite(out).all())
            self.assertTrue((out >= 0).all() and (out <= 1).all())
            self.assertTrue((s >= 0).all() and (s <= 1).all())
            self.assertEqual(
                sum(p.numel() for p in net.parameters()),
                3250396 if tag == "D" else 16402140,
            )


if __name__ == "__main__":
    unittest.main()
