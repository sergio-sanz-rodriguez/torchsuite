"""CPU checks of object-detection training with small, known gradients."""

import unittest
from collections import defaultdict
from contextlib import nullcontext
from unittest.mock import patch

import torch
from torch import nn

from engines.obj_detection import ObjectDetectionEngine


class ToyDetector(nn.Module):
    """Return a scalar detection loss whose gradient equals the input."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, images, targets):
        return {"loss_toy": self.weight * images + 10.0}


class DetectionAccumulationTests(unittest.TestCase):
    def make_engine(self, values, accumulation_steps=2, clipping=False):
        """Exercise the real epoch loop without files, figure output, or CUDA."""
        model = ToyDetector()
        engine = ObjectDetectionEngine(
            model=model, optimizer=torch.optim.SGD(model.parameters(), lr=1),
            device="cpu", log_verbose=False,
        )
        data = [(torch.tensor(x), {}) if x is not None else (None, None) for x in values]
        engine._switch_dataloaders = lambda epoch: data
        engine._progress_bar = lambda dataloader, **kwargs: enumerate(dataloader)
        engine._prepare_data = lambda batch: batch
        engine.clear_cuda_memory = lambda *args: None
        engine.amp = False
        engine.debug_mode = False
        engine.enable_clipping = clipping
        engine.accumulation_steps = accumulation_steps
        engine.results = defaultdict(list)
        return engine

    def test_short_final_window_uses_actual_size(self):
        engine = self.make_engine([2.0, 4.0, 8.0])
        engine._train_step()
        self.assertAlmostEqual(engine.model.weight.item(), -11.0)

    def test_skipped_batches_do_not_drop_pending_gradients(self):
        engine = self.make_engine([2.0, None, 4.0, None, 8.0, None])
        engine._train_step()
        self.assertAlmostEqual(engine.model.weight.item(), -11.0)

    def test_clipping_occurs_once_after_gradients_are_averaged(self):
        engine = self.make_engine([4.0, -2.0], clipping=True)
        engine._train_step()
        self.assertAlmostEqual(engine.model.weight.item(), -1.0, places=5)

    def test_component_and_total_losses_share_valid_batch_average(self):
        engine = self.make_engine([2.0, None, 4.0, 8.0])
        # Keep the weight fixed so every usable batch has loss 10.
        engine.optimizer.param_groups[0]["lr"] = 0.0
        engine._train_step()
        self.assertEqual(engine.results["train_loss_toy"], [10.0])
        self.assertEqual(engine.results["train_total_loss"], [10.0])

    def test_nonfinite_cpu_loss_is_skipped_before_backward(self):
        engine = self.make_engine([2.0, float("nan"), 4.0], clipping=True)
        engine._train_step()
        self.assertAlmostEqual(engine.model.weight.item(), -1.0, places=5)

    def test_an_epoch_with_no_usable_batches_does_not_report_zero_loss(self):
        engine = self.make_engine([None, None])
        with self.assertRaisesRegex(RuntimeError, "No usable"):
            engine._train_step()

    def test_amp_unscales_once_before_clipping(self):
        engine = self.make_engine([4.0, -2.0], clipping=True)
        engine.amp = True
        events = []

        class CpuTestScaler:
            """Emulate scaling to check ordering without a CUDA device."""

            def scale(self, loss):
                return 16 * loss

            def unscale_(self, optimizer):
                events.append("unscale")
                engine.model.weight.grad.div_(16)

            def step(self, optimizer):
                events.append("step")
                optimizer.step()

            def update(self):
                events.append("update")

        clip = nn.utils.clip_grad_norm_

        def record_clip(*args, **kwargs):
            events.append("clip")
            return clip(*args, **kwargs)

        with (
            patch("engines.obj_detection.GradScaler", CpuTestScaler),
            patch("engines.obj_detection.autocast", lambda **kwargs: nullcontext()),
            patch("torch.nn.utils.clip_grad_norm_", side_effect=record_clip),
        ):
            engine._train_step()

        self.assertEqual(events, ["unscale", "clip", "step", "update"])
        self.assertAlmostEqual(engine.model.weight.item(), -1.0, places=5)


if __name__ == "__main__":
    unittest.main()
