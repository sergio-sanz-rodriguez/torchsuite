"""Small CPU integration tests for restricted checkpoint loading and diagnostics."""
from contextlib import redirect_stdout, redirect_stderr
import gzip
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset

from engines._checkpoint import read_resume_checkpoint, save_checkpoint_atomic
from engines.classification import ClassificationEngine
from engines.loss_functions import CrossEntropyPAUCLoss, DiceCrossEntropyLoss
from engines.obj_detection import ObjectDetectionEngine
from engines.regression import RegressionEngine
from engines.segmentation import SegmentationEngine


class InterruptedAfterSave(Exception):
    """Stop without normal training cleanup, after an atomic save."""


class UnregisteredLoss(nn.Module):
    """A plain unsupported custom criterion; no executable pickle hooks."""


class TinyDetector(nn.Module):
    """Expose the detection loss interface while keeping weights deterministic."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.2))

    def forward(self, images, targets):
        return {"loss_classifier": ((torch.stack(list(images)).mean() * self.weight) - .4).square()}


def detection_collate(batch):
    return tuple(zip(*batch))


def make_engine(engine_type):
    """Use a fresh model, optimizer and scheduler on every invocation."""
    torch.manual_seed(29)
    x = torch.linspace(-1, 1, 24).reshape(6, 4)
    if engine_type is ClassificationEngine:
        model, loss = nn.Linear(4, 3), nn.CrossEntropyLoss(
            weight=torch.tensor([1., 2., 3.]), label_smoothing=.1
        )
        loader = DataLoader(TensorDataset(x, torch.arange(6) % 3), batch_size=3)
    elif engine_type is RegressionEngine:
        model, loss = nn.Linear(4, 1), nn.MSELoss()
        loader = DataLoader(TensorDataset(x, x.mean(1)), batch_size=1)
    elif engine_type is SegmentationEngine:
        model, loss = nn.Conv2d(1, 2, 1), DiceCrossEntropyLoss(num_classes=2)
        images = x.reshape(6, 1, 2, 2)
        loader = DataLoader(TensorDataset(images, torch.nn.functional.one_hot((images[:, 0] > 0).long(), 2).permute(0, 3, 1, 2)), batch_size=3)
    else:
        model, loss = TinyDetector(), None
        target = {"boxes": torch.tensor([[0., 0., 1., 1.]]), "labels": torch.tensor([1])}
        data = [(x[i].reshape(1, 2, 2), target) for i in range(6)]
        loader = DataLoader(data, batch_size=3, collate_fn=detection_collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = SequentialLR(optimizer, [CosineAnnealingLR(optimizer, 3, 1e-5),
                                        ConstantLR(optimizer, factor=.01, total_iters=2)], [3])
    kwargs = {} if loss is None else {"loss_fn": loss}
    engine = engine_type(model=model, optimizer=optimizer, scheduler=scheduler,
                         device="cpu", log_verbose=False, **kwargs)
    return engine, {"train": loader, "test": loader}


class CheckpointResumeTests(unittest.TestCase):
    def assert_state_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in expected.items():
                self.assert_state_equal(actual[key], value)
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected):
                self.assert_state_equal(a, b)
        else:
            self.assertEqual(actual, expected)

    def verify_public_resume(self, engine_type):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            target = Path(folder)
            options = dict(model_name="waveform.pth", epochs=5, amp=False, plot_curves=False,
                           save_best_model=None, apply_validation=True, enable_resume=True,
                           enable_clipping=False)
            reference, data = make_engine(engine_type)
            reference.train(target_dir=str(target / "reference"), dataloaders=data, **options)
            first, data = make_engine(engine_type)
            save = first._save_checkpoint

            def interrupt(next_epoch):
                save(next_epoch)
                if next_epoch == 2:
                    raise InterruptedAfterSave

            first._save_checkpoint = interrupt
            with self.assertRaises(InterruptedAfterSave):
                first.train(target_dir=str(target / "resume"), dataloaders=data, **options)

            resumed, data = make_engine(engine_type)
            if engine_type is ClassificationEngine:
                resumed.loss_fn = nn.CrossEntropyLoss()
            resumed.train(target_dir=str(target / "resume"), dataloaders=data, **options)
            self.assertEqual(resumed.start_epoch, 2)
            self.assert_state_equal(resumed.model.state_dict(), reference.model.state_dict())
            self.assert_state_equal(resumed.optimizer.state_dict(), reference.optimizer.state_dict())
            self.assert_state_equal(resumed.scheduler.state_dict(), reference.scheduler.state_dict())
            for key, values in reference.results.items():
                if "time" not in key:
                    torch.testing.assert_close(torch.as_tensor(resumed.results[key]),
                                               torch.as_tensor(values), rtol=0, atol=0, equal_nan=True)
            if engine_type is ClassificationEngine:
                self.assertEqual(resumed.loss_fn.label_smoothing, .1)
                self.assert_state_equal(resumed.loss_fn.weight, reference.loss_fn.weight)

    def test_classification_public_resume(self):
        self.verify_public_resume(ClassificationEngine)

    def test_regression_public_resume(self):
        self.verify_public_resume(RegressionEngine)

    def test_segmentation_public_resume(self):
        self.verify_public_resume(SegmentationEngine)

    def test_detection_public_resume(self):
        self.verify_public_resume(ObjectDetectionEngine)

    def test_legacy_and_atomic_formats_restore_stateful_builtin_loss(self):
        loss = CrossEntropyPAUCLoss(weight=torch.tensor([1., 2.]))
        loss.ce_moving_avg.fill_(.75)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.pth.gz"
            for atomic in (False, True):
                payload = {"loss_fn": loss, "next_epoch": 2}
                if atomic:
                    save_checkpoint_atomic(payload, path)
                else:
                    with gzip.open(path, "wb") as stream:
                        torch.save(payload, stream)
                got = read_resume_checkpoint(path, "cpu", allow_losses=True)
                self.assertEqual(got["next_epoch"], 2)
                self.assertEqual(got["loss_fn"].ce_moving_avg.item(), .75)
                self.assert_state_equal(got["loss_fn"].loss_fn.weight, loss.loss_fn.weight)

    def test_bad_checkpoint_is_chained_even_without_verbose_logging(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "ckpt_waveform.pth.gz"
            fixtures = [
                (b"not gzip", "BadGzipFile"),
                (b"\x1f\x8b\x08", "EOFError"),
            ]
            save_checkpoint_atomic({"loss_fn": UnregisteredLoss()}, path)
            fixtures.append((path.read_bytes(), "UnpicklingError"))
            for payload, cause in fixtures:
                with self.subTest(cause=cause), redirect_stdout(io.StringIO()):
                    path.write_bytes(payload)
                    engine, data = make_engine(ClassificationEngine)
                    with self.assertRaisesRegex(ValueError, "ckpt_waveform.pth.gz") as caught:
                        engine.train(target_dir=str(root), model_name="waveform.pth", dataloaders=data,
                                     epochs=5, plot_curves=False, amp=False)
                    self.assertEqual(type(caught.exception.__cause__).__name__, cause)
                    self.assertEqual(path.read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
