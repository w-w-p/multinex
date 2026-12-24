"""CPU sanity tests for day protection, 8-frame denoising and motion rejection."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'orin_lijing_deploy'))
from run_lab import combine, decode, strength


class Checks(unittest.TestCase):
    def test_blend(self):
        x = np.ones((80, 100, 3), 'float32')
        self.assertEqual(strength(x * 18)[1], 1.)
        self.assertEqual(strength(x * 100)[1], 0.)
        self.assertAlmostEqual(strength(x * 52.5)[1], 0.5, places=5)
        x[:8] = 255
        self.assertEqual(strength(x)[1], 1.)

    def test_change(self):
        rng = np.random.default_rng(29)
        frames = [18+rng.standard_normal((80, 100, 3)).astype('float32')*3 for _ in range(8)]
        frames[-1][10:30, 25:40] = 92.
        frames[0][30:40, 50:60] = 220.
        out, count = combine(frames)
        self.assertTrue(np.allclose(out[12:28, 27:38], 92.))
        self.assertLess(out[45:].std(), 1.2)
        self.assertLess(out[32:38, 52:58].mean(), 20.)
        self.assertGreater(count, 6.)
        self.assertTrue(np.array_equal(combine(frames[-1:])[0], frames[-1]))

    def test_range(self):
        frame = np.empty((1080,1920,2), 'uint8')
        frame[:, :, 1] = 128
        frame[:, :, 0] = 16
        frame[540:, :, 0] = 235
        rgb = decode(frame)
        self.assertEqual(rgb.shape, (540,960,3))
        self.assertTrue(np.all(rgb[:270] == 16))
        self.assertTrue(np.all(rgb[270:] == 235))


if __name__ == '__main__':
    unittest.main()
