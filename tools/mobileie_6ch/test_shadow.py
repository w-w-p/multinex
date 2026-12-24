"""CPU checks for the shadow-training objectives and held-out reference frames."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

if __package__:
    from . import train_shadow as train
    from . import train_structure as structure
else:
    import train_shadow as train
    import train_structure as structure


class ShadowTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_repeatable_detail_needs_agreement_and_correct_sign(self):
        pattern = torch.full((1, 1, 96, 96), 1 / 128)
        pattern[..., ::8] *= -1
        a, b = 0.125 + pattern, 0.125 - pattern
        trusted = torch.cat([a, a], 1)
        valid = torch.ones_like(a)
        flat = torch.full_like(a, 0.35)
        aligned = train.repeat_loss(flat + pattern * 5, trusted, valid)
        missing = train.repeat_loss(flat, trusted, valid)
        reversed_sign = train.repeat_loss(flat - pattern * 5, trusted, valid)
        self.assertLess(aligned, missing)
        self.assertLess(missing, reversed_sign)
        self.assertEqual(train.repeat_loss(flat, torch.cat([a, b], 1), valid), 0)
        self.assertEqual(train.repeat_loss(flat, trusted, valid * 0), 0)

    def test_paired_predictions_penalize_flicker_at_fixed_mean(self):
        old = torch.full((1, 3, 96, 96), 0.32)
        ref = torch.full_like(old[:, :2], 0.058)
        mask = torch.ones_like(old[:, :1])
        delta = torch.full_like(old, 0.03)
        delta[..., ::4] *= -1
        args = old, ref, mask, ref.mean()
        locked = structure.stable_loss(torch.cat((old, old)), *args)
        moving = torch.cat((old + delta, old - delta)).requires_grad_()
        loss = structure.stable_loss(moving, *args)
        self.assertGreater(loss, locked)
        loss.backward()
        self.assertTrue(torch.isfinite(moving.grad).all())
        self.assertGreater(moving.grad.abs().mean(), 0)

    def test_thin_edges_prefer_correct_polarity(self):
        target = torch.full((1, 3, 96, 96), 0.24)
        target[..., 45:48] = 0.08
        x = target / 5
        blurred = train.box(target, 9)
        correct = structure.edge_loss(target, target, x)
        soft = structure.edge_loss(blurred, target, x)
        reversed_edge = structure.edge_loss(0.48 - target, target, x)
        self.assertLess(correct, soft)
        self.assertLess(soft, reversed_edge)

    def test_dark_floor_prefers_even_light_at_equal_pixel_error(self):
        target = torch.full((1, 3, 96, 96), 0.125)
        delta = torch.full_like(target, 1 / 32)
        # A constant offset and alternating 16px patches have identical L1 error.
        x = target / 4
        uniform = train.floor_loss(target + delta, target, x)
        self.assertEqual(train.floor_loss(target, target, x), 0)
        self.assertLess(uniform, train.floor_loss(target - delta, target, x))
        delta[..., :16] *= -1
        delta[..., 32:48] *= -1
        delta[..., 64:80] *= -1
        self.assertLess(uniform, train.floor_loss(target + delta, target, x))

    def test_synthetic_lamp_has_a_white_core_in_both_images(self):
        clean = torch.full((1, 3, 256, 256), 0.2)

        def scene(lamp):
            return train.dark_avm(
                clean,
                np.random.default_rng(23),
                torch.Generator().manual_seed(23),
                lamp,
            )

        x, target = scene(True)
        unlit, unlit_target = scene(False)
        core = (x == 1).all(1)
        self.assertGreater(core.sum(), 100)
        self.assertTrue((target == 1).all(1)[core].all())
        for image, reference in ((x, unlit), (target, unlit_target)):
            self.assertTrue(((image >= 0) & (image <= 1)).all())
            torch.testing.assert_close(image[..., :16, :], reference[..., :16, :])

    def test_validation_averages_within_groups_before_weighting(self):
        x = torch.full((1, 3, 96, 96), 0.25)
        ref = x[:, :1] / 4
        pair = torch.cat([ref, ref], 1)
        mask = torch.ones_like(ref)
        shared = [("identity", (x, x + 0.1)), ("identity", (x, x))]
        avm = [("dark", (x, x + 0.02)), ("real", (x, x + 0.03, ref))]
        lab = [
            (k, (x, x, pair * f, mask, ref.mean() * f))
            for k, f in (("real", 1.0), ("dim", 0.7))
        ]
        model = torch.nn.Identity()
        for rows, use_lab in ((avm, False), (lab, True)):
            metrics, score = train.measure(model, shared + rows, use_lab)
            self.assertAlmostEqual(metrics["identity"], 0.05, places=6)
            expected = (
                metrics["real"] + 0.60 * metrics["dim"] + 0.50 * metrics["identity"]
                if use_lab
                else metrics["dark"]
                + 0.50 * metrics["real"]
                + 0.87 * metrics["identity"]
            )
            self.assertAlmostEqual(score, expected)

    def test_dimming_changes_signal_and_preserves_single_frame_noise(self):
        ref = torch.linspace(0.06, 0.18, 96).reshape(1, 1, 1, -1)
        pair = torch.cat([ref - 0.002, ref + 0.002], 1)
        noise = torch.tensor([0.003, -0.002, 0.001]).reshape(1, 3, 1, 1)
        image = ref + noise
        mean = ref.mean()
        mask = torch.ones_like(ref)
        frame = (image, None, mask, None, mean, None)
        rng = np.random.default_rng(7)
        original = train.lab_pair(frame, pair, rng, lower=False)
        torch.testing.assert_close(original, (image, pair, mask, mean))
        x, refs, valid, exposure = train.lab_pair(frame, pair, rng, lower=True)
        fraction = (refs[:, 1] - refs[:, 0]) / (pair[:, 1] - pair[:, 0])
        self.assertTrue(((fraction >= 0.29) & (fraction <= 0.71)).all())
        torch.testing.assert_close(fraction, fraction.mean().expand_as(fraction))
        torch.testing.assert_close(x - refs.mean(1, keepdim=True), noise.expand_as(x))
        torch.testing.assert_close(exposure, refs.mean())
        torch.testing.assert_close(valid, mask)
        self.assertLess(exposure, mean)

    def test_loss_gradients_are_finite_on_shadows_and_empty_masks(self):
        rng = torch.Generator().manual_seed(43)
        pair = torch.rand((1, 2, 96, 96), generator=rng) * 0.03 + 0.05
        ref = pair.mean(1, keepdim=True)
        mask = torch.ones_like(ref)
        old = torch.full((1, 3, 96, 96), 0.30)
        pred = (old + 0.02).requires_grad_()
        losses = [
            train.floor_loss(pred, old, ref),
            train.real_avm_loss(pred, old, ref),
            train.lab_loss(pred, old, pair, mask, ref.mean()),
            train.lab_loss(pred, old, pair * 0, mask * 0, ref.mean() * 0),
        ]
        for loss in losses:
            (grad,) = torch.autograd.grad(loss, pred)
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum(), 0)
            self.assertLess(grad.norm(), 1)

    def test_reference_loader_rejects_contamination_before_array_load(self):
        a = [k for k in range(32) if 1 <= k % 8 <= 6]
        b = [k + 32 for k in a]
        for failure in ("input_overlap", "duplicate", "validation", "registration"):
            with self.subTest(failure=failure), patch.object(train, "REFS") as refs:
                row = {"view": "demo", "group": "train", "mae": [0.01]}
                audit = {"A": a.copy(), "B": b.copy(), "rows": [row]}
                if failure == "input_overlap":
                    audit["A"][0] = 8
                elif failure == "duplicate":
                    audit["B"][0] = a[0]
                elif failure == "validation":
                    row["group"] = "val"
                else:
                    row["mae"] = [0.05]
                (refs / "audit.json").read_text.return_value = json.dumps(audit)
                with self.assertRaises(AssertionError):
                    train.load_references([SimpleNamespace(name="demo")], "cpu")

    @unittest.skipUnless(
        (train.REFS / "audit.json").is_file(), "Lijing cache unavailable"
    )
    def test_cached_reference_frames_do_not_overlap_actual_png_inputs(self):
        audit = json.loads((train.REFS / "audit.json").read_text())
        a, b = set(audit["A"]), set(audit["B"])
        self.assertEqual((len(a), len(b), len(a | b)), (24, 24, 48))
        self.assertTrue((a | b) <= set(range(64)))
        views = {r["view"] for r in audit["rows"] if r["group"] == "train"}
        root = train.ROOT / "datasets/lijing_0lc009b2_pairs_20261214/train/dark_1f"
        self.assertEqual(len(views), 36)
        for name in views:
            inputs = {
                int(p.stem.rsplit("_f", 1)[1]) for p in root.glob(f"{name}_f*.png")
            }
            self.assertEqual(inputs, set(audit["excluded"]))
            self.assertTrue(inputs.isdisjoint(a | b))
        name = min(views)
        loaded = train.load_references([SimpleNamespace(name=name)], "cpu")[name]
        self.assertEqual(loaded.shape, (1, 2, 544, 960))
        self.assertTrue(((loaded >= 0) & (loaded <= 1)).all())
        torch.testing.assert_close(
            loaded[..., 540:, :], loaded[..., 535:539, :].flip(2)
        )


if __name__ == "__main__":
    unittest.main()
