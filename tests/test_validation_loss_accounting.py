"""CPU checks for validation losses used by logs and plateau schedulers."""

from collections import defaultdict
from contextlib import nullcontext
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, TensorDataset

from engines.classification import ClassificationEngine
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


class ValueModel(nn.Module):
    def __init__(self, dual_head=False):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.dual_head = dual_head

    def forward(self, x):
        result = x * self.weight
        return (result, result) if self.dual_head else result


class TracedDataset(TensorDataset):
    def __init__(self, *tensors):
        super().__init__(*tensors)
        self.reads = []

    def __getitem__(self, index):
        self.reads.append(index)
        return super().__getitem__(index)


class SizedValidationStream(IterableDataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples[0])

    def __iter__(self):
        return iter(zip(*self.samples))


class ValidationLossAccountingTests(unittest.TestCase):
    def make_engine(self, engine_class, path, batch_values, invalid_loss=False):
        model = ValueModel(dual_head=path == "deit")
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")

        def criterion(predictions, *_):
            # Each batch has a known scalar loss. Optionally return a non-finite
            # loss for a finite prediction to exercise the post-criterion guard.
            value = predictions.reshape(-1)[0]
            return value * float("nan") if invalid_loss and value.item() == 3.0 else value

        engine = engine_class(model=model, optimizer=optimizer, loss_fn=criterion,
                              scheduler=scheduler, device="cpu", log_verbose=False)
        engine.use_distillation = path != "regular"
        engine.model_teacher = ValueModel()
        engine.apply_validation = True
        engine.amp = False
        engine.debug_mode = False
        engine.enable_clipping = False
        engine.num_classes = 1 if engine_class is SegmentationEngine else 2
        engine.recall_threshold = 0.9
        engine.recall_threshold_pauc = 0.9
        engine.results = defaultdict(list)
        engine._progress_bar = lambda **kwargs: enumerate(kwargs["dataloader"])

        values = [value + offset for value in batch_values for offset in (0., 1.)]
        if engine_class is ClassificationEngine:
            x = torch.tensor([[v, v + 1.] for v in values]).reshape(-1, 2)
            y = torch.tensor([0, 1] * len(batch_values), dtype=torch.long)
        elif engine_class is RegressionEngine:
            x = torch.tensor(values).reshape(-1, 1)
            y = torch.tensor([0., 1.] * len(batch_values))
        else:
            x = torch.tensor(values).reshape(-1, 1, 1, 1).expand(-1, 1, 2, 2)
            y = torch.zeros_like(x)
        dataset = TensorDataset(x, x, y) if engine.use_distillation else TensorDataset(x, y)
        engine.dataloaders = {"test": DataLoader(dataset, batch_size=2, shuffle=False)}
        return engine

    def test_skipped_predictions_do_not_dilute_loss_or_scheduler_input(self):
        for cls, path in PATHS:
            for amp in (False, True):
                with self.subTest(engine=cls.__name__, path=path, amp=amp):
                    engine = self.make_engine(cls, path, [2., float("nan"), 6.])
                    engine.amp = amp
                    with patch("torch.autocast", lambda **_: nullcontext()):
                        engine._test_step()
                    self.assertEqual(engine.results["test_loss"], [4.0])
                    self.assertEqual(engine.scheduler.best, 4.0)
                    self.assertEqual(engine.scheduler.last_epoch, 1)

    def test_nonfinite_loss_is_excluded_before_accumulation_in_both_debug_modes(self):
        for cls, path in PATHS:
            for debug in (False, True):
                with self.subTest(engine=cls.__name__, path=path, debug=debug):
                    engine = self.make_engine(cls, path, [2., 3., 6.], invalid_loss=True)
                    engine.debug_mode = debug
                    engine._test_step()
                    self.assertEqual(engine.results["test_loss"], [4.0])
                    self.assertEqual(engine.scheduler.best, 4.0)

    def test_no_valid_loss_cannot_update_results_or_step_scheduler(self):
        cases = (([], False), ([float("nan")], False), ([3.], True))
        for cls, path in PATHS:
            for values, invalid_loss in cases:
                with self.subTest(engine=cls.__name__, path=path,
                                  values=values, invalid_loss=invalid_loss):
                    engine = self.make_engine(cls, path, values, invalid_loss=invalid_loss)
                    engine.results["sentinel"] = [42]
                    scheduler_state = engine.scheduler.state_dict()
                    with patch.object(engine.scheduler, "step", wraps=engine.scheduler.step) as step:
                        with self.assertRaisesRegex(RuntimeError, "No (valid|usable)"):
                            engine._test_step()
                        step.assert_not_called()
                    self.assertEqual(dict(engine.results), {"sentinel": [42]})
                    self.assertEqual(engine.scheduler.state_dict(), scheduler_state)


    def test_only_sampler_selected_samples_are_read_and_forwarded(self):
        indices = [4, 2, 1, 5, 3]  # Omit dataset[0]; finish with an uneven batch.
        for cls, path in PATHS:
            with self.subTest(engine=cls.__name__, path=path):
                engine = self.make_engine(cls, path, [2., 6., 10.])
                dataset = TracedDataset(*engine.dataloaders["test"].dataset.tensors)
                engine.dataloaders["test"] = DataLoader(
                    dataset, batch_size=2, sampler=indices
                )
                expected_batches = [[10., 6.], [3., 11.], [7.]]
                student_batches, teacher_batches = [], []

                def trace(batches):
                    def record(model, args):
                        # A model incompatible with inference_mode must be
                        # evaluated successfully without a failed startup probe.
                        self.assertFalse(torch.is_grad_enabled())
                        self.assertFalse(torch.is_inference_mode_enabled())
                        self.assertFalse(model.training)
                        x = args[0]
                        batches.append(x.reshape(len(x), -1)[:, 0].tolist())
                    return record

                engine.model.register_forward_pre_hook(trace(student_batches))
                engine.model_teacher.register_forward_pre_hook(trace(teacher_batches))
                initial_weight = engine.model.weight.detach().clone()
                engine._test_step()

                self.assertEqual(dataset.reads, indices)
                self.assertEqual(student_batches, expected_batches)
                self.assertEqual(
                    teacher_batches, expected_batches if engine.use_distillation else []
                )
                self.assertEqual(engine.results["test_loss"], [20. / 3.])
                self.assertEqual(engine.scheduler.best, 20. / 3.)
                self.assertEqual(engine.scheduler.last_epoch, 1)
                torch.testing.assert_close(engine.model.weight, initial_weight)
                self.assertIsNone(engine.model.weight.grad)

    def test_sized_iterable_validation_needs_no_random_access(self):
        for cls, path in PATHS:
            with self.subTest(engine=cls.__name__, path=path):
                engine = self.make_engine(cls, path, [2., 6.])
                stream = SizedValidationStream(engine.dataloaders["test"].dataset.tensors)
                engine.dataloaders["test"] = DataLoader(stream, batch_size=2)
                engine._test_step()
                self.assertEqual(engine.results["test_loss"], [4.0])

    def test_unrelated_forward_failure_is_not_retried_or_recorded(self):
        for cls, path in PATHS:
            with self.subTest(engine=cls.__name__, path=path):
                engine = self.make_engine(cls, path, [2., 6.])
                failure = RuntimeError("model failed on a real validation batch")

                with patch.object(engine.model, "forward", side_effect=failure) as call:
                    with self.assertRaises(RuntimeError) as raised:
                        engine._test_step()

                self.assertIs(raised.exception, failure)
                self.assertEqual(call.call_count, 1)
                self.assertEqual(dict(engine.results), {})
                self.assertEqual(engine.scheduler.last_epoch, 0)


if __name__ == "__main__":
    unittest.main()
