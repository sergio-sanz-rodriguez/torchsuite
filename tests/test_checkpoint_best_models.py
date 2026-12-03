"""CPU checks for historically best model preservation on resume."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from engines._best_models import checkpoint_best_models, initialize_best_models
from engines.classification import ClassificationEngine, _BEST_CRITERIA as CLASSIFICATION
from engines.obj_detection import ObjectDetectionEngine, _BEST_CRITERIA as DETECTION
from engines.regression import RegressionEngine, _BEST_CRITERIA as REGRESSION
from engines.segmentation import SegmentationEngine, _BEST_CRITERIA as SEGMENTATION


ENGINES = (
    (ClassificationEngine, CLASSIFICATION),
    (RegressionEngine, REGRESSION),
    (SegmentationEngine, SEGMENTATION),
    (ObjectDetectionEngine, DETECTION),
)


class CheckpointBestModelTests(unittest.TestCase):
    def make_engine(self, engine_type, root, *, in_memory=False, validate=True):
        model = nn.Linear(2, 2)
        engine = engine_type(model=model, device="cpu", log_verbose=False)
        engine.target_dir = root
        engine.model_name = "net.pth"
        engine.mode = ["last"]
        engine.resume = False
        engine.start_epoch = 0
        engine.save_best_model = True
        engine.keep_best_models_in_memory = in_memory
        engine.apply_validation = validate
        engine.results = {"epoch": []}
        return engine

    def append_epoch(self, engine, criteria, scores, weight):
        engine.results["epoch"].append(len(engine.results["epoch"]) + 1)
        prefix = "test" if engine.apply_validation else "train"
        for mode, value in scores.items():
            key, _ = criteria[mode]
            engine.results.setdefault(f"{prefix}_{key}", []).append(value)
        with torch.no_grad():
            engine.model.weight.fill_(weight)
        engine._update_model()

    def resume_engine(self, engine_type, previous, criteria, *, metadata=True):
        engine = self.make_engine(
            engine_type, previous.target_dir,
            in_memory=previous.keep_best_models_in_memory, validate=previous.apply_validation,
        )
        engine.mode = previous.mode
        engine.start_epoch = previous.results["epoch"][-1]
        engine.results = {key: values.copy() for key, values in previous.results.items()}
        engine.model.load_state_dict(previous.model.state_dict())
        if metadata:
            engine._checkpoint_bests = checkpoint_best_models(previous)
        initialize_best_models(engine, criteria)
        return engine

    def test_all_supported_criteria_retain_winners_after_worse_and_tied_epochs(self):
        for engine_type, criteria in ENGINES:
            for in_memory in (False, True):
                with self.subTest(engine=engine_type.__name__, memory=in_memory), TemporaryDirectory() as root:
                    original = self.make_engine(engine_type, root, in_memory=in_memory)
                    original.mode += list(criteria)
                    initialize_best_models(original, criteria)
                    best = {mode: (0.25 if minimize else 0.75) for mode, (_, minimize) in criteria.items()}
                    worse = dict.fromkeys(criteria, 0.5)
                    better = {mode: (0.125 if minimize else 0.875) for mode, (_, minimize) in criteria.items()}

                    self.append_epoch(original, criteria, best, 1)
                    self.append_epoch(original, criteria, worse, 2)
                    old_paths = {mode: Path(root) / f"net_{mode}_epoch1.pth" for mode in criteria}
                    old_bytes = {mode: path.read_bytes() for mode, path in old_paths.items()}
                    resumed = self.resume_engine(engine_type, original, criteria)
                    for mode in criteria:
                        self.assertEqual(getattr(resumed, f"best_test_{mode}"), best[mode])
                        model = getattr(resumed, f"model_{mode}")
                        if in_memory:
                            torch.testing.assert_close(model.weight, torch.ones_like(model.weight))
                            self.assertIs(resumed._load_inference_model(mode), model)
                        else:
                            self.assertIsNone(model)

                    self.append_epoch(resumed, criteria, worse, 3)
                    self.append_epoch(resumed, criteria, best, 4)
                    for mode, path in old_paths.items():
                        self.assertEqual(path.read_bytes(), old_bytes[mode])
                        self.assertEqual(getattr(resumed, f"best_test_{mode}"), best[mode])
                        self.assertFalse((Path(root) / f"net_{mode}_epoch3.pth").exists())
                        self.assertFalse((Path(root) / f"net_{mode}_epoch4.pth").exists())

                    self.append_epoch(resumed, criteria, better, 5)
                    for mode, path in old_paths.items():
                        self.assertFalse(path.exists())
                        self.assertTrue((Path(root) / f"net_{mode}_epoch5.pth").is_file())
                        self.assertEqual(getattr(resumed, f"best_test_{mode}"), better[mode])

    def test_classification_engine_roundtrips_legacy_and_current_checkpoint(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy), TemporaryDirectory(dir=".") as root:
                loader = DataLoader(
                    TensorDataset(torch.tensor([[0.0, 1.0], [1.0, 0.0]]), torch.tensor([0, 1])),
                    batch_size=2,
                )
                options = dict(
                    target_dir=root, model_name="net.pth", enable_resume=True,
                    dataloaders={"train": loader, "test": loader}, save_best_model=["last", "loss", "acc"],
                    keep_best_models_in_memory=False, epochs=4, amp=False, plot_curves=False,
                )

                def create_engine():
                    model = nn.Linear(2, 2)
                    return ClassificationEngine(
                        model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                        loss_fn=nn.CrossEntropyLoss(), device="cpu", log_verbose=False,
                    )

                def finish_epoch(engine, score, accuracy, weight):
                    excluded = {"epoch", "test_loss", "test_acc"}
                    for key in engine.results.keys() - excluded:
                        engine.results[key].append(0.0)
                    self.append_epoch(engine, CLASSIFICATION, {"loss": score, "acc": accuracy}, weight)

                original = create_engine()
                original._init_train(**options)
                finish_epoch(original, 0.25, 0.75, 1)
                original._save_checkpoint(next_epoch=1)
                finish_epoch(original, 0.5, 0.5, 2)
                if legacy:
                    # Emulate an older checkpoint with the same metrics and no
                    # explicit historical-best metadata.
                    with patch("engines.classification.checkpoint_best_models", return_value=None):
                        original._save_checkpoint(next_epoch=2)
                else:
                    original._save_checkpoint(next_epoch=2)

                names = ["net_loss_epoch1.pth", "net_acc_epoch1.pth"]
                before = [Path(root, name).read_bytes() for name in names]
                resumed = create_engine()
                # Fixtures serialize only an intentionally created standard loss.
                # This scoped allowlist also permits testing with PyTorch 2.6.
                with torch.serialization.safe_globals([nn.CrossEntropyLoss, set]):
                    resumed._init_train(**options)
                self.assertEqual(resumed.start_epoch, 2)
                self.assertEqual(resumed.best_test_loss, 0.25)
                self.assertEqual(resumed.best_test_acc, 0.75)
                finish_epoch(resumed, 0.9, 0.1, 3)
                resumed._save_checkpoint(next_epoch=3)
                self.assertEqual([Path(root, name).read_bytes() for name in names], before)
                self.assertEqual(resumed.best_test_loss, 0.25)
                self.assertEqual(resumed.best_test_acc, 0.75)
                self.assertEqual([p.name for p in Path(root).glob("net_epoch*.pth")], ["net_epoch3.pth"])

    def test_legacy_recovery_uses_the_same_training_metric_when_validation_is_off(self):
        for engine_type, criteria in ENGINES:
            with self.subTest(engine=engine_type.__name__), TemporaryDirectory() as root:
                original = self.make_engine(engine_type, root, in_memory=True, validate=False)
                original.mode = ["loss"]
                initialize_best_models(original, criteria)
                self.append_epoch(original, criteria, {"loss": 0.2}, 1)
                self.append_epoch(original, criteria, {"loss": 0.3}, 2)
                # Other histories are not the decision source for this run.
                original.results["test_loss"] = [0.8, 0.1]
                recovered = self.resume_engine(engine_type, original, criteria, metadata=False)
                self.assertEqual(recovered.best_test_loss, 0.2)
                self.assertEqual(checkpoint_best_models(recovered)["records"]["loss"]["epoch"], 1)
                torch.testing.assert_close(recovered.model_loss.weight, torch.ones_like(recovered.model_loss.weight))

    def test_missing_and_mismatched_artifacts_fail_without_fabrication(self):
        for issue in ("missing", "legacy-wrong-shape", "same-shape-wrong-digest", "bad-history"):
            with self.subTest(issue=issue), TemporaryDirectory() as root:
                original = self.make_engine(ClassificationEngine, root)
                original.mode = ["loss"]
                initialize_best_models(original, CLASSIFICATION)
                self.append_epoch(original, CLASSIFICATION, {"loss": 0.2}, 1)
                path = Path(root) / "net_loss_epoch1.pth"
                metadata = issue != "legacy-wrong-shape"
                if issue == "missing":
                    path.rename(Path(root) / "net_loss_epoch2.pth")
                elif issue == "legacy-wrong-shape":
                    torch.save(nn.Linear(100, 1).state_dict(), path)
                elif issue == "same-shape-wrong-digest":
                    torch.save(nn.Linear(2, 2).state_dict(), path)
                else:
                    original.results["test_loss"].clear()
                before = {item.name: item.read_bytes() for item in Path(root).iterdir()}
                with self.assertRaisesRegex(ValueError, "Cannot restore best"):
                    self.resume_engine(ClassificationEngine, original, CLASSIFICATION, metadata=metadata)
                self.assertEqual(before, {item.name: item.read_bytes() for item in Path(root).iterdir()})

    def test_nonfinite_values_do_not_supplant_valid_results_or_use_last_weights(self):
        with TemporaryDirectory() as root:
            original = self.make_engine(ClassificationEngine, root, in_memory=True)
            original.mode = ["loss", "acc"]
            initialize_best_models(original, CLASSIFICATION)
            self.append_epoch(original, CLASSIFICATION, {"loss": float("-inf"), "acc": float("inf")}, 1)
            resumed = self.resume_engine(ClassificationEngine, original, CLASSIFICATION)
            self.assertEqual(resumed._best_records, {})
            with self.assertRaisesRegex(ValueError, "No verified in-memory model"):
                resumed._load_inference_model("loss")
            self.append_epoch(resumed, CLASSIFICATION, {"loss": 0.25, "acc": 0.75}, 2)
            self.append_epoch(resumed, CLASSIFICATION, {"loss": float("nan"), "acc": float("inf")}, 3)
            self.assertEqual(resumed.best_test_loss, 0.25)
            self.assertEqual(resumed.best_test_acc, 0.75)

    def test_failed_artifact_write_keeps_previous_file_metric_and_memory(self):
        with TemporaryDirectory() as root:
            original = self.make_engine(ClassificationEngine, root, in_memory=True)
            original.mode = ["loss"]
            initialize_best_models(original, CLASSIFICATION)
            self.append_epoch(original, CLASSIFICATION, {"loss": 0.25}, 1)
            path = Path(root) / "net_loss_epoch1.pth"
            before = path.read_bytes()
            failure = OSError("test model write failure")

            def fail_write(model, target_dir, model_name):
                Path(target_dir, model_name).write_bytes(b"partial")
                raise failure

            with patch.object(original, "save", side_effect=fail_write):
                with self.assertRaises(OSError) as raised:
                    self.append_epoch(original, CLASSIFICATION, {"loss": 0.125}, 2)
            self.assertIs(raised.exception, failure)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(original.best_test_loss, 0.25)
            self.assertFalse((Path(root) / "net_loss_epoch2.pth").exists())
            torch.testing.assert_close(original.model_loss.weight, torch.ones_like(original.model_loss.weight))

    def test_failure_after_new_model_save_before_checkpoint_commit_keeps_previous_artifact(self):
        with TemporaryDirectory() as root:
            original = self.make_engine(ClassificationEngine, root)
            original.mode = ["loss"]
            initialize_best_models(original, CLASSIFICATION)
            self.append_epoch(original, CLASSIFICATION, {"loss": 0.25}, 1)
            old_checkpoint = checkpoint_best_models(original)
            old_record = old_checkpoint["records"]["loss"].copy()
            original.resume = True
            self.append_epoch(original, CLASSIFICATION, {"loss": 0.125}, 2)
            self.assertTrue(Path(root, "net_loss_epoch1.pth").exists())
            self.assertTrue(Path(root, "net_loss_epoch2.pth").exists())

            # A crash before committing epoch two leaves epoch one's checkpoint.
            recovered = self.make_engine(ClassificationEngine, root)
            recovered.mode = ["loss"]
            recovered.start_epoch = 1
            recovered.results = {"epoch": [1], "test_loss": [0.25]}
            recovered._checkpoint_bests = {"version": 1, "split": "test", "records": {"loss": old_record}}
            initialize_best_models(recovered, CLASSIFICATION)
            self.assertEqual(recovered.best_test_loss, 0.25)


if __name__ == "__main__":
    unittest.main()
