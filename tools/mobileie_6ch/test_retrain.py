"""CPU checks for the data split, leave-one-out target and training gradients."""

import unittest

import numpy as np
import torch

if __package__:
    from .train_detail import Burst, MobileIE6ChSlim, objective
    from .train_full import full_frame, projection_loss
    from .train_exposure import exposure_loss, tile_loss
else:
    from train_detail import Burst, MobileIE6ChSlim, objective
    from train_full import full_frame, projection_loss
    from train_exposure import exposure_loss, tile_loss


class DetailTraining(unittest.TestCase):
    def test_no_input_in_spatial_reference(self):
        rng = np.random.default_rng(10)
        frames = rng.integers(4, 50, (8, 60, 96, 3), dtype=np.uint8)
        gt = np.full_like(frames[0], 90)
        valid = np.full((60, 96), 255, dtype=np.uint8)
        a = full_frame(Burst("demo", (frames, gt, valid)), 3, "cpu")
        frames[3] = 250
        b = full_frame(Burst("demo", (frames, gt, valid)), 3, "cpu")
        self.assertFalse(torch.equal(a[0], b[0]))
        torch.testing.assert_close(a[3], b[3], rtol=0, atol=0)
        self.assertEqual(b[0].shape, (1, 3, 64, 96))
        self.assertEqual(b[2][..., 60:, :].sum(), 0)

    def test_projection_prefers_consistent_contrast(self):
        ref = torch.zeros(1, 1, 96, 96)
        ref[..., ::6] = 0.08
        old = ref.expand(-1, 3, -1, -1) + 0.2
        faded = old * 0.25
        aligned = old * 1.15
        valid = torch.ones_like(ref)
        self.assertLess(
            projection_loss(aligned, old, ref, valid, True),
            projection_loss(faded, old, ref, valid, True),
        )
        self.assertLess(tile_loss(aligned, old, ref), tile_loss(faded, old, ref))

    def test_backward_is_finite_with_masked_regions(self):
        torch.manual_seed(233)
        model = MobileIE6ChSlim()
        x = torch.rand(2, 3, 96, 96) * 0.13
        gt = x * 3
        ref = torch.rand(2, 1, 96, 96) * 0.15
        mask = torch.ones_like(ref)
        mask[0, :, :10] = 0
        real = torch.tensor([1.0, 0.0]).reshape(2, 1, 1, 1)
        pred = model(x)
        loss, terms = objective(
            pred, gt, mask, ref, ref.mean((2, 3), keepdim=True), real, False
        )
        self.assertTrue(torch.isfinite(terms).all())
        (loss + exposure_loss(pred, gt)).backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
        )
        self.assertGreater(model.tail_6ch.weight.grad.abs().sum(), 0)
        self.assertGreater(model.head_5x5.weight.grad.abs().sum(), 0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
