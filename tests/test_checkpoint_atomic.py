"""Check that failed saves do not discard the last usable checkpoint."""

import gzip
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from engines.classification import ClassificationEngine
from engines.common import Logger
from engines.obj_detection import ObjectDetectionEngine
from engines.regression import RegressionEngine
from engines.segmentation import SegmentationEngine


class CheckpointSaveTests(unittest.TestCase):
    def _state(self, path):
        # Provide the training state without starting a training loop.
        model = torch.nn.Linear(2, 1)
        state = SimpleNamespace(
            resume=True, apply_validation=True, checkpoint_path=str(path), model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            scheduler=None, loss_fn=torch.nn.MSELoss(), use_distillation=False,
            target_dir=str(path.parent), device="cpu", accumulation_steps=1,
            augmentation_strategy="always", augmentation_off_epochs=0,
            augmentation_random_prob=0.0, debug_mode=False, amp=False,
            enable_clipping=False, keep_best_models_in_memory=False,
            log_verbose=False, mode="last", model_name="test", epochs=3,
            plot_curves=False, results={}, save_best_model=False,
            squeeze_dim=False, recall_threshold=0.9, recall_threshold_pauc=0.9,
        )
        # Keep the actual engine logger's raising behavior. A no-op mock would
        # conceal wrappers that replace an OSError with a ValueError.
        state.error = MethodType(Logger.error, state)
        return state

    def test_failed_replacement_preserves_previous_checkpoint_for_each_engine(self):
        real_replace = os.replace
        for engine in (ClassificationEngine, RegressionEngine,
                       SegmentationEngine, ObjectDetectionEngine):
            with self.subTest(engine=engine.__name__), TemporaryDirectory() as folder:
                path = Path(folder) / "checkpoint.pth.gz"
                state = self._state(path)
                engine._save_checkpoint(state, 1)
                previous = path.read_bytes()

                failure = PermissionError("simulated replacement failure")

                def reject_publish(source, destination):
                    if Path(destination) == path:
                        raise failure
                    return real_replace(source, destination)

                with patch("os.replace", side_effect=reject_publish):
                    with self.assertRaisesRegex(PermissionError, "replacement failure") as caught:
                        engine._save_checkpoint(state, 2)
                self.assertIs(caught.exception, failure)
                self.assertEqual(path.read_bytes(), previous)
                self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_failed_write_removes_partial_temporary_file(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pth.gz"

            def fail_save(checkpoint, stream):
                stream.write(b"partial")
                raise OSError("simulated write failure")

            with patch("torch.save", side_effect=fail_save):
                with self.assertRaisesRegex(OSError, "write failure"):
                    RegressionEngine._save_checkpoint(self._state(path), 1)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_cleanup_failure_does_not_replace_the_original_write_error(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pth.gz"
            state = self._state(path)
            RegressionEngine._save_checkpoint(state, 1)
            previous = path.read_bytes()
            failure = OSError("original serialization failure")

            with patch("torch.save", side_effect=failure), patch(
                "engines._checkpoint.Path.unlink", side_effect=PermissionError("cleanup denied")
            ):
                with self.assertRaisesRegex(OSError, "original serialization failure") as caught:
                    RegressionEngine._save_checkpoint(state, 2)
            self.assertIs(caught.exception, failure)
            self.assertEqual(path.read_bytes(), previous)
            # A denied cleanup may leave the sibling temporary file behind;
            # it must not replace the usable checkpoint or the primary error.
            self.assertEqual(len(list(Path(folder).glob("*.tmp"))), 1)

    def test_successful_replacement_keeps_existing_checkpoint_format(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pth.gz"
            state = self._state(path)
            ClassificationEngine._save_checkpoint(state, 1)
            with torch.no_grad():
                state.model.weight.fill_(2.0)
            ClassificationEngine._save_checkpoint(state, 2)
            # The locally created training checkpoint includes a loss object.
            with gzip.open(path, "rb") as stream:
                checkpoint = torch.load(stream, map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["next_epoch"], 2)
            torch.testing.assert_close(checkpoint["model_state"]["weight"], state.model.weight)
            self.assertEqual(list(Path(folder).iterdir()), [path])
