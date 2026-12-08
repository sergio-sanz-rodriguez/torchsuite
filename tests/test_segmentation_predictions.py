"""CPU checks for segmentation prediction values, shapes, and final batches."""

import unittest
from unittest.mock import patch
from contextlib import closing
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, Sampler, TensorDataset

from engines.segmentation import SegmentationEngine


class HostValues(list):
    def to(self, device):
        return torch.tensor(self, device=device)


def collate_host_values(items):
    # Plain Python payloads still exercise real worker lifecycle, while also
    # running in CI sandboxes that disallow Tensor IPC file-descriptor sharing.
    return (HostValues(items),)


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
                    torch.testing.assert_close(flattened[:count], expected, rtol=0, atol=0)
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

    def test_sized_loader_allocates_final_tensor_before_second_forward(self):
        logits = self.make_logits(5)
        model = LogitModel()
        engine = self.engine(model)
        real_empty = torch.empty
        calls = []

        def observe_allocation(*args, **kwargs):
            if args and args[0] == (3, 2, 3, 2, 2):
                calls.append(len(model.calls))
            return real_empty(*args, **kwargs)

        with patch("engines.segmentation.torch.empty", side_effect=observe_allocation), \
                patch("engines.segmentation.torch.cat", side_effect=AssertionError("cat")):
            actual = engine.predict(DataLoader(TensorDataset(logits), batch_size=2), num_classes=3)
        self.assertEqual(calls, [1])
        self.assertEqual(actual.shape, (3, 2, 3, 2, 2))

    def test_standard_drop_last_respects_loader_batch_count(self):
        logits = self.make_logits(5)
        loader = DataLoader(TensorDataset(logits), batch_size=2, drop_last=True)
        actual = self.engine(LogitModel()).predict(loader, output_type="argmax")
        self.assertEqual(actual.shape, (2, 2, 2, 2))
        torch.testing.assert_close(actual.flatten(0, 1), logits[:4].argmax(dim=1))

    def test_preallocation_falls_back_if_model_dtype_changes(self):
        class MixedPrecision(LogitModel):
            def forward(self, inputs):
                logits = super().forward(inputs)
                return logits if len(self.calls) == 1 else logits.double()

        logits = self.make_logits(4)
        loader = DataLoader(TensorDataset(logits), batch_size=2)
        actual = self.engine(MixedPrecision()).predict(loader, output_type="softmax")
        self.assertEqual(actual.dtype, torch.float64)
        torch.testing.assert_close(actual[0], logits[:2].softmax(dim=1).double(), rtol=0, atol=0)
        torch.testing.assert_close(actual[1], logits[2:].double().softmax(dim=1), rtol=0, atol=0)

    def test_custom_sampler_order_and_inaccurate_length(self):
        class CustomSampler(Sampler):
            def __len__(self):
                return 1

            def __iter__(self):
                return iter([3, 1, 4, 0, 3])

        logits = self.make_logits(5)
        loader = DataLoader(TensorDataset(logits), sampler=CustomSampler(), batch_size=2)
        actual = self.engine(LogitModel()).predict(loader, output_type="argmax")
        torch.testing.assert_close(actual.flatten(0, 1)[:5], logits[[3, 1, 4, 0, 3]].argmax(dim=1))
        self.assertEqual(torch.count_nonzero(actual[-1, -1]).item(), 0)

    def test_custom_variable_size_batch_sampler_preserves_batches(self):
        logits = self.make_logits(5)
        loader = DataLoader(TensorDataset(logits), batch_sampler=[[3], [2, 4, 1], [0]])
        model = LogitModel()
        actual = self.engine(model).predict(loader, output_type="argmax")
        self.assertEqual(actual.shape, (3, 3, 2, 2))
        expected = logits.argmax(dim=1)
        torch.testing.assert_close(actual[0, :1], expected[[3]])
        torch.testing.assert_close(actual[1], expected[[2, 4, 1]])
        torch.testing.assert_close(actual[2, :1], expected[[0]])
        self.assertEqual(torch.count_nonzero(actual[[0, 2], 1:]).item(), 0)
        self.assertEqual(model.calls, [(1, True), (3, True), (1, True)])

    def test_unknown_length_iterable_can_stream_and_materialize(self):
        logits = self.make_logits(5)

        class UnknownLength(IterableDataset):
            def __iter__(self):
                return iter((item,) for item in logits)

        loader = DataLoader(UnknownLength(), batch_size=2)
        engine = self.engine(LogitModel())
        batches = list(engine.predict_iter(loader, output_type="argmax"))
        self.assertEqual([len(batch) for batch in batches], [2, 2, 1])
        torch.testing.assert_close(torch.cat(batches), logits.argmax(dim=1))
        actual = engine.predict(loader, output_type="argmax")
        torch.testing.assert_close(actual.flatten(0, 1)[:5], logits.argmax(dim=1))
        self.assertEqual(torch.count_nonzero(actual[-1, -1]).item(), 0)

    def test_compact_outputs_match_defaults_and_keep_zero_padding(self):
        logits = self.make_logits(5)
        loader = DataLoader(TensorDataset(logits), batch_size=2)
        engine = self.engine(LogitModel())
        for mode, dtypes in (
            ("onehot", (torch.bool, torch.uint8)),
            ("argmax", (torch.uint8, torch.int8, torch.int16, torch.int32)),
            ("softmax", (torch.float16, torch.bfloat16, torch.float64)),
        ):
            default = engine.predict(loader, num_classes=3, output_type=mode)
            for dtype in dtypes:
                with self.subTest(mode=mode, dtype=dtype):
                    actual = engine.predict(loader, num_classes=3, output_type=mode, output_dtype=dtype)
                    self.assertEqual(actual.dtype, dtype)
                    torch.testing.assert_close(actual, default.to(dtype=dtype), rtol=0, atol=0)

    def test_output_dtype_and_class_index_range_are_validated(self):
        loader = DataLoader(TensorDataset(torch.zeros(1, 257, 2, 2)), batch_size=1)
        engine = self.engine(LogitModel())
        with self.assertRaisesRegex(ValueError, "Invalid output_dtype"):
            engine.predict(loader, output_dtype=torch.int16)
        with self.assertRaisesRegex(ValueError, "cannot represent 257 classes"):
            engine.predict(loader, output_type="argmax", output_dtype=torch.uint8)
        valid = engine.predict(loader, output_type="argmax", output_dtype=torch.int16)
        self.assertEqual(valid.dtype, torch.int16)
        tied = DataLoader(TensorDataset(torch.zeros(1, 256, 2, 2)), batch_size=1)
        self.assertEqual(engine.predict(tied, output_type="argmax", output_dtype=torch.uint8).dtype, torch.uint8)

    def test_streaming_is_lazy_unpadded_and_does_not_leak_inference_mode(self):
        logits = self.make_logits(3)
        loader = DataLoader(TensorDataset(logits), batch_size=2)
        model = LogitModel()
        engine = self.engine(model)
        stream = engine.predict_iter(loader, output_type="argmax")
        self.assertEqual(model.calls, [])
        with closing(stream) as predictions:
            first = next(predictions)
            self.assertFalse(torch.is_inference_mode_enabled())
            self.assertTrue(torch.is_grad_enabled())
            torch.testing.assert_close(first, logits[:2].argmax(dim=1))
            self.assertEqual(model.calls, [(2, True)])
        self.assertEqual(model.calls, [(2, True)])
        self.assertEqual(list(engine.predict_iter(DataLoader(TensorDataset(logits[:0])))), [])

    def test_iterator_and_progress_are_closed_on_stop_exhaustion_and_model_failure(self):
        class TrackableIterator:
            def __init__(self, iterable):
                self.iterator = iter(iterable)
                self.closed = False

            def __iter__(self):
                return self

            def __next__(self):
                return next(self.iterator)

            def close(self):
                self.closed = True

        for reason in ("stop", "exhaustion", "failure"):
            with self.subTest(reason=reason):
                logits = self.make_logits(3)
                loader = TrackableIterator([(logits[:2],), (logits[2:],)])
                engine = self.engine(LogitModel(broken=reason == "failure"))
                progress = TrackableIterator(enumerate(loader))
                engine._progress_bar = lambda **kwargs: progress
                predictions = engine.predict_iter(loader, output_type="argmax")
                if reason == "stop":
                    with closing(predictions):
                        next(predictions)
                elif reason == "failure":
                    with self.assertRaisesRegex(RuntimeError, "unrelated model failure"):
                        next(predictions)
                else:
                    self.assertEqual([len(batch) for batch in predictions], [2, 1])
                self.assertTrue(loader.closed)
                self.assertTrue(progress.closed)
                self.assertFalse(torch.is_inference_mode_enabled())

    def test_early_close_releases_nonpersistent_dataloader_worker(self):
        logits = self.make_logits(3)
        loader = DataLoader(logits.tolist(), batch_size=1, num_workers=1, timeout=10,
                            collate_fn=collate_host_values)
        workers = []
        make_iterator = loader._get_iterator

        def track_worker():
            iterator = make_iterator()
            workers.extend(iterator._workers)
            return iterator

        with patch.object(loader, "_get_iterator", side_effect=track_worker):
            with closing(self.engine(LogitModel()).predict_iter(loader, output_type="argmax")) as predictions:
                next(predictions)
                self.assertEqual(len(workers), 1)
                self.assertTrue(workers[0].is_alive())
        workers[0].join(timeout=5)
        self.assertFalse(workers[0].is_alive())


if __name__ == "__main__":
    unittest.main()
