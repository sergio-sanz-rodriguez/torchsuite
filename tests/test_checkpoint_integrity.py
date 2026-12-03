"""Check exact discovery and fail-closed public training resume."""
from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from engines._checkpoint import read_resume_checkpoint, save_checkpoint_atomic
from engines.classification import ClassificationEngine
from test_checkpoint_resume import InterruptedAfterSave, make_engine


class CheckpointIntegrityTests(unittest.TestCase):
    options = dict(epochs=5, amp=False, plot_curves=False, save_best_model=None,
                   apply_validation=True, enable_resume=True, enable_clipping=False)

    def interrupted(self, target):
        engine, data = make_engine(ClassificationEngine)
        save = engine._save_checkpoint

        def interrupt(next_epoch):
            save(next_epoch)
            if next_epoch == 2:
                raise InterruptedAfterSave

        engine._save_checkpoint = interrupt
        with self.assertRaises(InterruptedAfterSave), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            engine.train(target_dir=str(target), model_name="waveform.pth", dataloaders=data, **self.options)
        return Path(target, "ckpt_waveform.pth.gz")

    def resume(self, engine, data, target, name="waveform.pth"):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return engine.train(target_dir=str(target), model_name=name, dataloaders=data, **self.options)

    def test_explicit_and_default_destinations_never_search_working_tree(self):
        for name in ("waveform.pth", None):
            with self.subTest(name=name), TemporaryDirectory() as folder:
                engine, data = make_engine(ClassificationEngine)
                with patch("pathlib.Path.rglob", side_effect=AssertionError("unexpected recursive discovery")):
                    self.resume(engine, data, folder, name=name)
                self.assertEqual(engine.start_epoch, 0)
                self.assertEqual(engine.results["epoch"], [1, 2, 3, 4, 5])

    def test_migrated_legacy_payload_keeps_current_destination_and_device(self):
        with TemporaryDirectory() as folder:
            checkpoint = self.interrupted(folder)
            payload = read_resume_checkpoint(checkpoint, "cpu", allow_losses=True)
            del payload["resume_metadata"]
            payload["checkpoint_path"] = r"X:\old-host\ckpt_waveform.pth.gz"
            payload["engine_state"]["target_dir"] = r"X:\old-host"
            payload["engine_state"]["device"] = "cuda:7"
            save_checkpoint_atomic(payload, checkpoint)
            engine, data = make_engine(ClassificationEngine)
            self.resume(engine, data, folder)
            self.assertEqual(engine.start_epoch, 2)
            self.assertEqual(engine.target_dir, folder)
            self.assertEqual(str(engine.device), "cpu")

    def test_rejects_bad_identity_history_and_state_before_model_changes(self):
        cases = {
            "engine": (lambda x: x["resume_metadata"].update(engine="regression"), "saved engine"),
            "model name": (lambda x: x["engine_state"].update(model_name="other.pth"), "saved model name"),
            "epoch": (lambda x: x.update(next_epoch=6), "next_epoch"),
            "history": (lambda x: x["engine_state"]["results"].update(lr=[.1]), "metric history"),
            "model shape": (lambda x: x["model_state"].update(weight=torch.ones(5, 5)), "shape mismatch"),
            "optimizer groups": (lambda x: x["optimizer_state"].update(param_groups=[]), "group count"),
            "scheduler missing": (lambda x: x.update(scheduler_state=None), "scheduler state"),
            "parameter order": (lambda x: x["resume_metadata"]["optimizer_parameters"][0].reverse(),
                                "optimizer_parameters"),
        }
        with TemporaryDirectory() as folder:
            checkpoint = self.interrupted(folder)
            reference = checkpoint.read_bytes()
            for case, (modify, message) in cases.items():
                with self.subTest(case=case):
                    checkpoint.write_bytes(reference)
                    payload = read_resume_checkpoint(checkpoint, "cpu", allow_losses=True)
                    modify(payload)
                    save_checkpoint_atomic(payload, checkpoint)
                    saved_bytes = checkpoint.read_bytes()
                    engine, data = make_engine(ClassificationEngine)
                    weights = {k: v.clone() for k, v in engine.model.state_dict().items()}
                    with self.assertRaisesRegex(ValueError, message):
                        self.resume(engine, data, folder)
                    for key, value in engine.model.state_dict().items():
                        torch.testing.assert_close(value, weights[key], rtol=0, atol=0)
                    self.assertEqual(checkpoint.read_bytes(), saved_bytes)

    def test_bad_scheduler_and_partial_apply_require_fresh_engine(self):
        with TemporaryDirectory() as folder:
            self.interrupted(folder)
            wrong, data = make_engine(ClassificationEngine)
            wrong.scheduler = torch.optim.lr_scheduler.StepLR(wrong.optimizer, step_size=2)
            with self.assertRaisesRegex(ValueError, "saved scheduler"):
                self.resume(wrong, data, folder)

            engine, data = make_engine(ClassificationEngine)
            original = engine.model.load_state_dict

            def apply_then_fail(state):
                original(state)
                raise RuntimeError("model hook failed after applying weights")

            with patch.object(engine.model, "load_state_dict", side_effect=apply_then_fail):
                with self.assertRaisesRegex(ValueError, "model hook failed") as raised:
                    self.resume(engine, data, folder)
            self.assertIsInstance(raised.exception.__cause__, RuntimeError)
            with self.assertRaisesRegex(ValueError, "fresh engine"):
                self.resume(engine, data, folder)


if __name__ == "__main__":
    unittest.main()
