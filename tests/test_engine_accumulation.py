"""Test accumulation through the classification, regression and segmentation loops."""

import unittest
from collections import defaultdict
from contextlib import nullcontext
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from engines.classification import ClassificationEngine
from engines.loss_functions import CrossEntropyPAUCLoss
from engines.regression import RegressionEngine
from engines.segmentation import SegmentationEngine


PATHS = [
    (ClassificationEngine, "regular"),
    (ClassificationEngine, "distillation"),
    (ClassificationEngine, "deit"),
    (RegressionEngine, "regular"),
    (RegressionEngine, "distillation"),
    (SegmentationEngine, "regular"),
]


class ToyModel(nn.Module):
    """Return an output with a known gradient for each mini-batch."""

    def __init__(self, deit=False):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.0))
        self.deit = deit

    def forward(self, x):
        predictions = (x * self.weight).expand(2, 2)
        return (predictions, predictions) if self.deit else predictions


class EngineAccumulationTests(unittest.TestCase):
    """No datasets, notebook kernels or CUDA devices are needed."""

    def make_engine(self, engine_class, path, values, clipping=False):
        model = ToyModel(deit=path == "deit")
        engine = engine_class(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=1),
                              device="cpu", log_verbose=False)
        engine.use_distillation = path != "regular"
        engine.model_teacher = ToyModel()
        engine._squeeze = lambda x: x
        engine.get_predictions = lambda x: x
        engine._process_student_output = lambda x: x if isinstance(x, tuple) else (x, None)
        engine.calculate_accuracy = lambda *args: 0.75
        engine.calculate_mask_similarity = lambda *args, **kwargs: 0.75
        engine.num_classes = 2
        engine.amp = False
        engine.debug_mode = False
        engine.enable_clipping = clipping
        engine.accumulation_steps = 2
        engine.results = defaultdict(list)
        engine.clear_cuda_memory = lambda *args: None

        data = []
        for value in values:
            # Advancing to a non-finite batch should not count as backpropagation.
            x = torch.tensor(float("nan") if value is None else value)
            target = torch.tensor([0.0, 1.0]) if engine_class is not RegressionEngine else torch.arange(4.)
            data.append((x, x, target) if engine.use_distillation else (x, target))
        engine._switch_dataloaders = lambda epoch: data
        engine._progress_bar = lambda dataloader, **kwargs: enumerate(dataloader)
        engine.loss_fn = lambda prediction, *args: prediction.mean() + 10.0
        return engine

    def test_short_final_window_uses_actual_size_in_every_path(self):
        for cls, path in PATHS:
            with self.subTest(engine=cls.__name__, path=path):
                e = self.make_engine(cls, path, [2., 4., 8.])
                e._train_step()
                self.assertAlmostEqual(e.model.weight.item(), -11.0)

    def test_nonfinite_batches_do_not_drop_good_gradients_or_dilute_loss(self):
        for cls, path in PATHS:
            with self.subTest(engine=cls.__name__, path=path):
                e = self.make_engine(cls, path, [2., None, 4., None, 8., None])
                e._train_step()
                self.assertAlmostEqual(e.model.weight.item(), -11.0)
                self.assertAlmostEqual(e.results["train_loss"][0], 2.0)
                for metric in ("train_acc", "train_dice", "train_iou"):
                    if metric in e.results:
                        self.assertEqual(e.results[metric], [0.75])

    def test_clipping_is_only_applied_to_the_final_mean_gradient(self):
        for cls, path in PATHS:
            with self.subTest(engine=cls.__name__, path=path):
                e = self.make_engine(cls, path, [4., -2.], clipping=True)
                e._train_step()
                self.assertAlmostEqual(e.model.weight.item(), -1.0, places=5)

    def test_all_nonfinite_batches_fail_without_an_optimizer_update(self):
        for cls, path in PATHS:
            with self.subTest(engine=cls.__name__, path=path):
                e = self.make_engine(cls, path, [None, None])
                with self.assertRaisesRegex(RuntimeError, "No usable"):
                    e._train_step()
                self.assertEqual(e.model.weight.item(), 0.0)
                self.assertNotIn("epoch", e.results)

    def test_amp_unscales_before_clipping_using_cpu_gradscaler(self):
        for cls, path in PATHS:
            with self.subTest(engine=cls.__name__, path=path):
                e = self.make_engine(cls, path, [4., -2., 8.], clipping=True)
                e.amp = True
                scaler = torch.amp.GradScaler("cpu", init_scale=16)
                clip = nn.utils.clip_grad_norm_
                observed = []

                def record_clip(*args, **kwargs):
                    observed.append(e.model.weight.grad.item())
                    return clip(*args, **kwargs)

                with (
                    patch(cls.__module__ + ".GradScaler", return_value=scaler),
                    patch(cls.__module__ + ".autocast", return_value=nullcontext()),
                    patch("torch.nn.utils.clip_grad_norm_", side_effect=record_clip),
                ):
                    e._train_step()

                self.assertEqual(observed, [1.0, 8.0])
                self.assertAlmostEqual(e.model.weight.item(), -2.0, places=5)

    def test_pauc_moving_average_survives_a_skipped_prediction_batch(self):
        # This built-in criterion updates a persistent buffer in forward. An
        # invalid prediction must be rejected before it can poison that state.
        for amp in (False, True):
            with self.subTest(amp=amp):
                model = nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    model.weight.copy_(torch.eye(2))
                optimizer = torch.optim.SGD(model.parameters(), lr=0)
                criterion = CrossEntropyPAUCLoss(recall_threshold=0.0, num_classes=2)
                e = self.make_engine(ClassificationEngine, "regular", [])
                e.model, e.optimizer, e.loss_fn = model, optimizer, criterion
                e.amp, e.accumulation_steps = amp, 1
                logits = torch.tensor([
                    [2., 0.], [0., 2.],
                    [float("nan"), 0.], [0., float("nan")],
                    [2., 0.], [0., 2.],
                ])
                labels = torch.tensor([0, 1, 0, 1, 0, 1])
                loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
                e._switch_dataloaders = lambda _: loader
                steps = []
                optimizer.register_step_post_hook(lambda *_: steps.append(True))

                with (
                    patch("engines.classification.GradScaler",
                          lambda: torch.amp.GradScaler("cpu", init_scale=16)),
                    patch("engines.classification.autocast", lambda **_: nullcontext()),
                ):
                    e._train_step()

                reference = CrossEntropyPAUCLoss(recall_threshold=0.0, num_classes=2)
                reference(logits[:2], labels[:2])
                reference(logits[-2:], labels[-2:])
                torch.testing.assert_close(criterion.ce_moving_avg, reference.ce_moving_avg)
                self.assertTrue(torch.isfinite(criterion.ce_moving_avg).item())
                self.assertEqual(len(steps), 2)

    def test_invalid_student_teacher_and_deit_outputs_never_reach_the_criterion(self):
        cases = [(cls, path, "student") for cls, path in PATHS]
        cases += [(cls, path, "teacher") for cls, path in PATHS if path != "regular"]
        cases += [(ClassificationEngine, "deit", "distillation_head")]
        for cls, path, invalid_output in cases:
            for amp in (False, True):
                with self.subTest(engine=cls.__name__, path=path, output=invalid_output, amp=amp):
                    e = self.make_engine(cls, path, [2., 3., 4.])
                    e.amp = amp
                    selected_model = e.model_teacher if invalid_output == "teacher" else e.model
                    original_forward = selected_model.forward

                    def forward(x):
                        output = original_forward(x)
                        if x.item() != 3.0:
                            return output
                        if isinstance(output, tuple):
                            first, second = output
                            if invalid_output == "distillation_head":
                                return first, second * float("nan")
                            return first * float("nan"), second
                        return output * float("nan")

                    selected_model.forward = forward
                    # A criterion with internal state makes unexpected calls
                    # observable even when the resulting batch is later skipped.
                    totals = []

                    def criterion(predictions, *_):
                        totals.append(predictions.detach().mean().item())
                        return predictions.mean() + 10.0

                    e.loss_fn = criterion
                    with (
                        patch(cls.__module__ + ".GradScaler",
                              lambda: torch.amp.GradScaler("cpu", init_scale=16)),
                        patch(cls.__module__ + ".autocast", lambda **_: nullcontext()),
                    ):
                        e._train_step()
                    self.assertEqual(len(totals), 2)
                    self.assertTrue(all(torch.isfinite(torch.tensor(totals))))
                    self.assertAlmostEqual(e.model.weight.item(), -3.0)


if __name__ == "__main__":
    unittest.main()
