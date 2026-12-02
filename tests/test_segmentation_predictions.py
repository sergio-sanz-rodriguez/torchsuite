"""CPU checks for segmentation prediction values, shapes, and final batches."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from engines.segmentation import SegmentationEngine


class LogitModel(torch.nn.Module):
    def __init__(self, *, structured=False, requires_no_grad=False, broken=False):
        super().__init__()
        self.structured = structured
        self.requires_no_grad = requires_no_grad
        self.broken = broken
        self.calls = []

    def forward(self, inputs):
        self.calls.append((len(inputs), torch.is_inference_mode_enabled()))
        if self.broken:
            raise RuntimeError("unrelated model failure")
        if self.requires_no_grad and torch.is_inference_mode_enabled():
            raise RuntimeError("Inference tensors cannot be saved for backward")
        return SimpleNamespace(logits=inputs) if self.structured else inputs


class SegmentationPredictionTests(unittest.TestCase):
    @staticmethod
    def make_logits(count):
        return (torch.arange(count * 3 * 2 * 2).reshape(count, 3, 2, 2) % 7).float() / 3 - 1

    @staticmethod
    def engine(model):
        engine = SegmentationEngine(model=model, device="cpu", log_verbose=False)
        engine._progress_bar = lambda dataloader, **kwargs: enumerate(dataloader)
        return engine

    def test_all_modes_preserve_batch_layout_and_pad_only_missing_samples(self):
        for count in (4, 5):
            logits = self.make_logits(count)
            labels = logits.argmax(dim=1)
            reference = {
                "softmax": logits.softmax(dim=1),
                "argmax": labels,
                "onehot": F.one_hot(labels, num_classes=3).permute(0, 3, 1, 2).float(),
            }
            for mode in reference:
                with self.subTest(count=count, mode=mode):
                    model = LogitModel()
                    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
                    # Check the default one-hot API used by existing notebooks.
                    options = {} if mode == "onehot" else {"output_type": mode}
                    actual = self.engine(model).predict(loader, num_classes=3, **options)
                    expected = reference[mode]
                    self.assertEqual(actual.shape, ((count + 1) // 2, 2) + expected.shape[1:])
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertEqual(actual.device.type, "cpu")
                    flattened = actual.flatten(0, 1)
                    torch.testing.assert_close(flattened[:count], expected)
                    self.assertEqual(torch.count_nonzero(flattened[count:]).item(), 0)
                    self.assertEqual(model.calls, [(2, True)] * 2 + ([(1, True)] if count == 5 else []))
                    self.assertFalse(model.training)
                    self.assertFalse(actual.requires_grad)

    def test_supported_logit_outputs_use_the_same_conversion(self):
        logits = self.make_logits(1)
        model = LogitModel(structured=True)
        actual = self.engine(model).predict(
            DataLoader(TensorDataset(logits), batch_size=2), num_classes=3, output_type="softmax"
        )
        torch.testing.assert_close(actual[0, :1], logits.softmax(dim=1))
        self.assertEqual(torch.count_nonzero(actual[0, 1:]).item(), 0)

    def test_first_batch_can_fall_back_to_no_grad(self):
        logits = self.make_logits(3)
        model = LogitModel(requires_no_grad=True)
        actual = self.engine(model).predict(
            DataLoader(TensorDataset(logits), batch_size=2), num_classes=3, output_type="argmax"
        )
        torch.testing.assert_close(actual.flatten(0, 1)[:3], logits.argmax(dim=1))
        self.assertEqual(model.calls, [(2, True), (2, False), (1, False)])

    def test_model_failure_still_propagates_after_startup_fallback(self):
        model = LogitModel(broken=True)
        loader = DataLoader(TensorDataset(self.make_logits(2)), batch_size=2)
        with self.assertRaisesRegex(RuntimeError, "unrelated model failure"):
            self.engine(model).predict(loader, num_classes=3)
        self.assertEqual(model.calls, [(2, True), (2, False)])

    def test_empty_loader_reports_no_predictions_without_a_forward(self):
        model = LogitModel()
        loader = DataLoader(TensorDataset(self.make_logits(0)), batch_size=2)
        with self.assertRaisesRegex(ValueError, "yielded no batches"):
            self.engine(model).predict(loader, num_classes=3)
        self.assertEqual(model.calls, [])


if __name__ == "__main__":
    unittest.main()
