"""CPU-only tests for classification and regression prediction startup."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, IterableDataset, TensorDataset

from engines.classification import ClassificationEngine
from engines.regression import RegressionEngine


class CountingDataset(Dataset):
    def __init__(self):
        self.reads = []

    def __len__(self):
        return 4

    def __getitem__(self, index):
        self.reads.append(index)
        return torch.tensor([float(index - 1)]), index


class StreamingDataset(IterableDataset):
    def __iter__(self):
        for value in (2.0, 4.0, 6.0):
            yield torch.tensor([value]), 0


class RecordingModel(nn.Module):
    def __init__(self, *, classification=False, requires_squeeze=False,
                 requires_no_grad=False, broken=False):
        super().__init__()
        self.calls = []
        self.classification = classification
        self.requires_squeeze = requires_squeeze
        self.requires_no_grad = requires_no_grad
        self.broken = broken

    def forward(self, x):
        self.calls.append((tuple(x.shape), torch.is_inference_mode_enabled(),
                           torch.is_grad_enabled()))
        if self.broken:
            raise RuntimeError("unrelated model failure")
        if self.requires_squeeze and x.ndim != 2:
            raise ValueError("expected 2 dimensions for waveform input")
        if self.requires_no_grad and torch.is_inference_mode_enabled():
            raise RuntimeError("model is incompatible with inference mode")
        result = torch.cat((x, -x), dim=1) if self.classification else 2 * x
        return SimpleNamespace(logits=result) if self.classification else result


class WaveformConvModel(nn.Module):
    """Use the real Conv1d rank error produced by a Wav2Vec2-style frontend."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 2, kernel_size=3)
        self.calls = []

    def forward(self, x):
        self.calls.append(tuple(x.shape))
        return self.conv(x[:, None, :]).mean(dim=-1)


class PredictionStartupTests(unittest.TestCase):
    def test_classification_outputs_and_reads_match_only_real_batches(self):
        logits = torch.tensor([[2.0, -2.0], [1.0, -1.0], [-1.0, 1.0]])
        expected = {"logits": logits, "softmax": logits.softmax(dim=1),
                    "argmax": logits.softmax(dim=1).argmax(dim=1)}
        for output_type, target in expected.items():
            with self.subTest(output_type=output_type):
                dataset = CountingDataset()
                loader = DataLoader(dataset, batch_size=2, sampler=[3, 2, 0])
                model = RecordingModel(classification=True)
                engine = ClassificationEngine(model=model, device="cpu", log_verbose=False)
                with patch("torch.cuda.empty_cache") as clear:
                    result = engine.predict(loader, output_type=output_type)
                clear.assert_not_called()
                self.assertEqual(dataset.reads, [3, 2, 0])
                self.assertEqual(model.calls, [((2, 1), True, False), ((1, 1), True, False)])
                self.assertEqual(result.device.type, "cpu")
                self.assertFalse(result.requires_grad)
                self.assertFalse(model.training)
                torch.testing.assert_close(result, target)

    def test_regression_accepts_unsized_iterable_loader(self):
        loader = DataLoader(StreamingDataset(), batch_size=2)
        model = RecordingModel()
        engine = RegressionEngine(model=model, device="cpu", log_verbose=False)
        with patch("torch.cuda.empty_cache") as clear:
            result = engine.predict(loader)
        clear.assert_not_called()
        self.assertEqual(model.calls, [((2, 1), True, False), ((1, 1), True, False)])
        torch.testing.assert_close(result, torch.tensor([[4.0], [8.0], [12.0]]))

    def test_first_batch_retries_in_compatible_shape_and_mode_only(self):
        inputs = torch.arange(6.0).reshape(3, 1, 2)
        loader = DataLoader(TensorDataset(inputs), batch_size=2)
        model = RecordingModel(requires_squeeze=True, requires_no_grad=True)
        engine = RegressionEngine(model=model, device="cpu", log_verbose=False)
        torch.testing.assert_close(engine.predict(loader), 2 * inputs.squeeze(1))
        self.assertEqual(model.calls, [
            ((2, 1, 2), True, False), ((2, 2), True, False),
            ((2, 2), False, False), ((1, 2), False, False),
        ])
        self.assertFalse(engine.squeeze_dim)

    def test_saved_squeeze_preference_needs_no_shape_probe(self):
        inputs = torch.arange(4.0).reshape(2, 1, 2)
        loader = DataLoader(TensorDataset(inputs), batch_size=2)
        model = RecordingModel(requires_squeeze=True)
        engine = RegressionEngine(model=model, device="cpu", log_verbose=False)
        engine.squeeze_dim = True
        torch.testing.assert_close(engine.predict(loader), 2 * inputs.squeeze(1))
        self.assertEqual(model.calls, [((2, 2), True, False)])

    def test_waveform_channel_fallback_handles_real_conv1d_error(self):
        inputs = torch.arange(48.0).reshape(3, 1, 16) / 48
        loader = DataLoader(TensorDataset(inputs), batch_size=2)
        for engine_type in (ClassificationEngine, RegressionEngine):
            with self.subTest(engine=engine_type.__name__):
                model = WaveformConvModel()
                with torch.no_grad():
                    expected = model(inputs.squeeze(1))
                model.calls.clear()
                engine = engine_type(model=model, device="cpu", log_verbose=False)
                if engine_type is ClassificationEngine:
                    result = engine.predict(loader, output_type="logits")
                else:
                    result = engine.predict(loader)
                torch.testing.assert_close(result, expected)
                self.assertEqual(model.calls, [(2, 1, 16), (2, 16), (1, 16)])
                self.assertFalse(engine.squeeze_dim)

    def test_unrelated_model_failure_is_not_retried(self):
        loader = DataLoader(TensorDataset(torch.zeros(2, 1, 4)), batch_size=2)
        model = RecordingModel(broken=True)
        engine = RegressionEngine(model=model, device="cpu", log_verbose=False)
        with self.assertRaisesRegex(RuntimeError, "unrelated model failure"):
            engine.predict(loader)
        self.assertEqual(model.calls, [((2, 1, 4), True, False)])

    def test_empty_loader_has_clear_error_and_no_forward(self):
        loader = DataLoader(TensorDataset(torch.empty(0, 1)), batch_size=2)
        model = RecordingModel()
        engine = RegressionEngine(model=model, device="cpu", log_verbose=False)
        with self.assertRaisesRegex(ValueError, "dataloader yielded no batches"):
            engine.predict(loader)
        self.assertEqual(model.calls, [])


if __name__ == "__main__":
    unittest.main()
