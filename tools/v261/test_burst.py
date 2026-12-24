import unittest
import random
import torch
import numpy as np
from torch.nn import functional as F
from burst_net import BurstNet, shift_axis
from data import coordinates, schedule, decode
from prepare import decode as cpu_decode
from runtime import pack5


class BurstTests(unittest.TestCase):
    def test_frame_coverage(self):
        seq = schedule(32, random.Random(261))
        epoch = [next(seq) for _ in range(32 * 60)]
        self.assertEqual(len(set(epoch)), 1920)
        for j in range(32):
            self.assertEqual(
                {t + k for view, t in epoch if view == j for k in range(5)},
                set(range(64)),
            )

    def test_geometry(self):
        image = torch.rand(1, 1, 360, 360)
        for angle in (-14.0, 90.0, 34.0, 0.0, 180.0, -104.0):
            for zoom in (0.8, 1.0, 1.28):
                a = torch.tensor([coordinates(224, 360, angle, zoom, -1)])
                grid = F.affine_grid(a, (1, 1, 224, 224), align_corners=False)
                if angle != 34.0:
                    self.assertLess(float(grid.abs().max()), 1.0)
                aligned = F.grid_sample(
                    image.repeat(1, 21, 1, 1), grid, align_corners=False
                )
                self.assertEqual(float((aligned - aligned[:, 0:1]).abs().max()), 0.0)

    def test_native_sensor(self):
        raw = np.random.default_rng(5).integers(0, 256, (1080, 960, 4), dtype=np.uint8)
        rgb = decode(torch.from_numpy(raw)).numpy().transpose(1, 2, 0)
        self.assertLess(float(np.abs(cpu_decode(raw.reshape(-1)) - rgb).max()), 0.001)
        buf = np.tile(raw.reshape(1, -1), (5, 1))
        one, gain, x = pack5(buf)
        np.testing.assert_allclose(x[:1080, :, 12:], one * gain)
        np.testing.assert_allclose(x[1087], x[1079])

    def test_alignment(self):
        x = torch.arange(20.0).reshape(1, 1, 4, 5)
        self.assertEqual(
            shift_axis(x, torch.full_like(x, 0.5), 3)[0, 0, 0, 1].item(), 1.5
        )
        self.assertEqual(
            shift_axis(x, torch.full_like(x, -0.25), 2)[0, 0, 1, 1].item(), 4.75
        )

    def test_rejection(self):
        model = BurstNet().eval()
        x = torch.full((1, 15, 64, 64), 0.08)
        x[:, :12] = 0.68
        with torch.no_grad():
            p, y, w = model(x)
        torch.testing.assert_close(y, x[:, 12:])
        self.assertEqual(float(w.max()), 0.0)
        self.assertTrue(bool(torch.isfinite(p).all()))

    def test_gradients(self):
        model = BurstNet()
        x = torch.rand(2, 15, 64, 64) * 0.03 + 0.05
        out = model(x)[0]
        out.square().mean().backward()
        self.assertTrue(
            all(
                v.grad is not None and torch.isfinite(v.grad).all()
                for v in model.parameters()
            )
        )
        self.assertGreater(float(model.align[-1].weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
