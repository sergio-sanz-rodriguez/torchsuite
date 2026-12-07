"""Verify stage timing does not replace the first real training batch."""
from contextlib import redirect_stdout
import io
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engines.classification import ClassificationEngine
from engines.obj_detection import ObjectDetectionEngine
from engines.regression import RegressionEngine
from engines.segmentation import SegmentationEngine


class Loader:
    """Track iterator and batch acquisition separately from progress setup."""

    num_workers = 4
    persistent_workers = False
    pin_memory = True
    prefetch_factor = 2
    timeout = 0

    def __init__(self, events, fail=None):
        self.events = events
        self.fail = fail

    def __iter__(self):
        self.events.append("iterator")
        if self.fail == "iterator":
            raise RuntimeError("loader failed")
        return self.batches()

    def batches(self):
        for batch in (10, 20):
            self.events.append(batch)
            if self.fail == "batch":
                raise RuntimeError("loader failed")
            if self.fail == "empty":
                return
            yield batch


class ResumeDiagnosticsTests(unittest.TestCase):
    def exercise(self, engine_type, *, flag="1", stage="train",
                 epoch=6, start_epoch=6, fail=None):
        log = io.StringIO()
        events = []
        active = Loader(events, fail)
        engine = SimpleNamespace(
            resume=True, start_epoch=start_epoch, color_train_plt=None,
            color_test_plt=None, _is_notebook=lambda: True,
            _inject_notebook_tqdm_style=lambda: events.append("css"),
            dataloaders={"train": Loader([]), "train_aug_off": active},
        )

        def progress_factory(iterable, **kwargs):
            events.append("progress")
            if fail == "progress":
                raise RuntimeError("widget failed")
            self.assertEqual(kwargs, {"total": 2, "colour": None})
            return Progress(iterable)

        class Progress:
            def __init__(self, iterable):
                self.iterable = iterable

            def set_description(self, desc):
                events.append("description")
                if not desc.strip():
                    raise AssertionError("progress description was empty")

            def __iter__(self):
                return iter(self.iterable)

        with (patch.dict(os.environ, {"TORCHSUITE_RESUME_DIAGNOSTICS": flag}),
              patch(f"{engine_type.__module__}.tqdm", side_effect=progress_factory),
              redirect_stdout(log)):
            if fail == "iterator":
                with self.assertRaisesRegex(RuntimeError, "loader failed"):
                    engine_type._progress_bar(engine, active, 2, stage, epoch)
            elif fail == "progress":
                with self.assertRaisesRegex(RuntimeError, "widget failed"):
                    engine_type._progress_bar(engine, active, 2, stage, epoch)
            else:
                result = engine_type._progress_bar(engine, active, 2, stage, epoch)
                self.assertEqual(events, ["css", "iterator", "progress", "description"])
                if fail == "batch":
                    with self.assertRaisesRegex(RuntimeError, "loader failed"):
                        next(iter(result))
                else:
                    self.assertEqual(list(result), [] if fail == "empty" else [(0, 10), (1, 20)])
        return log.getvalue().splitlines(), events

    def test_all_engines_keep_iterator_widget_and_batch_order(self):
        for engine_type in (ClassificationEngine, RegressionEngine,
                            SegmentationEngine, ObjectDetectionEngine):
            with self.subTest(engine=engine_type):
                lines, events = self.exercise(engine_type)
                self.assertEqual(events, ["css", "iterator", "progress", "description", 10, 20])
                self.assertEqual(len(lines), 7)
                self.assertIn("epoch=7, loader=train_aug_off", lines[0])
                self.assertIn("num_workers=4, persistent_workers=False, pin_memory=True", lines[0])
                for line, label in zip(lines[1:], (
                    "DataLoader iterator: starting", "DataLoader iterator: ready",
                    "progress bar: starting", "progress bar: ready",
                    "first batch: starting", "first batch: received on host",
                )):
                    self.assertIn(label, line)

    def test_default_and_non_resume_progress_are_quiet(self):
        for kwargs in ({"flag": ""}, {"stage": "validation"},
                       {"start_epoch": 0, "epoch": 0}, {"epoch": 7}):
            with self.subTest(kwargs=kwargs):
                lines, events = self.exercise(ClassificationEngine, **kwargs)
                self.assertEqual(lines, [])
                self.assertEqual(events, ["css", "iterator", "progress", "description", 10, 20])

    def test_errors_propagate_with_last_started_stage(self):
        for fail, expected in (("iterator", "DataLoader iterator: starting"),
                               ("progress", "progress bar: starting"),
                               ("batch", "first batch: starting")):
            with self.subTest(fail=fail):
                lines, _ = self.exercise(ClassificationEngine, fail=fail)
                self.assertTrue(lines[-1].endswith(expected), lines)

    def test_empty_loader_does_not_report_a_received_batch(self):
        lines, _ = self.exercise(ClassificationEngine, fail="empty")
        self.assertIn("first batch: loader exhausted", lines[-1])


if __name__ == "__main__":
    unittest.main()
