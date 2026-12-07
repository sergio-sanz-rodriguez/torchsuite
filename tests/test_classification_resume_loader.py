"""Public CPU resume checks for the classification augmentation loaders."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from engines.classification import ClassificationEngine


class InterruptedAfterSave(Exception):
    """Simulate an interruption immediately after a complete checkpoint."""


class TaggedDataset(Dataset):
    """Give augmented and plain batches distinct values; track parent reads."""

    def __init__(self, value, fail_probe=False):
        self.value = value
        self.fail_probe = fail_probe
        self.parent_reads = 0

    def __len__(self):
        return 4

    def __getitem__(self, index):
        if torch.utils.data.get_worker_info() is None:
            self.parent_reads += 1
            if self.fail_probe:
                raise RuntimeError("inactive augmented data was probed")
        return torch.full((4,), self.value), index % 2


class RecordingEngine(ClassificationEngine):
    """Record the selected loader and first batch from the public train path."""

    def _train_step(self, epoch=1):
        self.dataloaders["train"].dataset.fail_probe = False
        return super()._train_step(epoch)

    def _progress_bar(self, dataloader, total, stage, epoch=1, **kwargs):
        progress = super()._progress_bar(dataloader, total, stage, epoch, **kwargs)
        for index, batch in progress:
            if stage == "train" and index == 0:
                key = "train" if dataloader is self.dataloaders["train"] else "train_aug_off"
                self.first_batches.append((epoch, key, batch[0][0, 0].item()))
            yield index, batch


class ClassificationResumeLoaderTests(unittest.TestCase):
    def make_run(self, *, workers=0, fail_inactive_probe=False):
        torch.manual_seed(197)
        model = nn.Linear(4, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=.5)
        engine = RecordingEngine(model=model, optimizer=optimizer, scheduler=scheduler,
                                 loss_fn=nn.CrossEntropyLoss(), device="cpu", log_verbose=False)
        engine.first_batches = []
        options = dict(batch_size=2, num_workers=workers)
        if workers:
            # Spawn mirrors Windows and bounds a stuck worker in this optional test.
            options.update(multiprocessing_context="spawn", timeout=15)
        train = DataLoader(TaggedDataset(1., fail_inactive_probe), **options)
        plain = DataLoader(TaggedDataset(2.), **options)
        test = DataLoader(TaggedDataset(3.), batch_size=2)
        return engine, {"train": train, "train_aug_off": plain, "test": test}

    def train(self, engine, loaders, folder, strategy, off_epochs=5, stdout=None):
        with redirect_stdout(stdout or io.StringIO()), redirect_stderr(io.StringIO()):
            return engine.train(target_dir=folder, model_name="resume.pth", dataloaders=loaders,
                                augmentation_strategy=strategy, augmentation_off_epochs=off_epochs,
                                epochs=8, amp=False, plot_curves=False, save_best_model=None,
                                apply_validation=True, enable_resume=True, enable_clipping=False)

    def verify_resume(self, strategy, cut, expected, *, workers=0, fail_inactive_probe=False):
        with TemporaryDirectory() as folder:
            first, data = self.make_run(workers=workers)
            save = first._save_checkpoint

            def interrupt(next_epoch):
                save(next_epoch)
                if next_epoch == cut:
                    raise InterruptedAfterSave

            first._save_checkpoint = interrupt
            with self.assertRaises(InterruptedAfterSave):
                self.train(first, data, folder, strategy)
            resumed, data = self.make_run(workers=workers, fail_inactive_probe=fail_inactive_probe)
            # Deliberately pass conflicting arguments: the stored strategy must win.
            requested = "always" if strategy != "always" else "off_first"
            self.train(resumed, data, folder, requested, off_epochs=1)
            self.assertEqual(resumed.start_epoch, cut)
            self.assertEqual(resumed.augmentation_strategy, strategy)
            self.assertEqual(resumed.augmentation_off_epochs, 5)
            self.assertEqual(resumed.first_batches, [
                (epoch, "train" if marker == 1 else "train_aug_off", float(marker))
                for epoch, marker in enumerate(expected, start=cut)
            ])
            if workers:
                # The only parent read is the shape probe, never the first worker batch.
                self.assertEqual(data["train"].dataset.parent_reads, int(expected[0] == 1))
                self.assertEqual(data["train_aug_off"].dataset.parent_reads, int(expected[0] == 2))

    def test_strategies_resume_before_and_at_transition(self):
        for strategy, cut, expected in (
            ("always", 4, [1, 1, 1, 1]),
            ("always", 5, [1, 1, 1]),
            ("off_first", 4, [2, 1, 1, 1]),
            ("off_first", 5, [1, 1, 1]),
            ("off_last", 2, [1, 2, 2, 2, 2, 2]),
            ("off_last", 3, [2, 2, 2, 2, 2]),
        ):
            with self.subTest(strategy=strategy, cut=cut):
                self.verify_resume(strategy, cut, expected)

    def test_off_first_resume_does_not_probe_inactive_augmented_dataset(self):
        self.verify_resume("off_first", 4, [2, 1, 1, 1], fail_inactive_probe=True)

    def test_epoch_seven_trace_reports_the_restored_loader_and_real_first_batch(self):
        with TemporaryDirectory() as folder:
            original, loaders = self.make_run()
            save = original._save_checkpoint

            def interrupt(next_epoch):
                save(next_epoch)
                if next_epoch == 6:
                    raise InterruptedAfterSave

            original._save_checkpoint = interrupt
            with self.assertRaises(InterruptedAfterSave):
                self.train(original, loaders, folder, "off_first")

            # Reuse the loader objects, but construct a new engine and deliberately
            # pass an argument that conflicts with the checkpoint's saved strategy.
            resumed, _ = self.make_run()
            log = io.StringIO()
            with patch.dict(os.environ, {"TORCHSUITE_RESUME_DIAGNOSTICS": "1"}):
                self.train(resumed, loaders, folder, "always", stdout=log)
            self.assertEqual(resumed.augmentation_strategy, "off_first")
            self.assertEqual(resumed.first_batches, [(6, "train", 1.0), (7, "train", 1.0)])
            self.assertIn("epoch=7, loader=train, batches=2, num_workers=0", log.getvalue())
            self.assertEqual(log.getvalue().count("first batch: received on host"), 1)
            self.assertNotIn("epoch=8, loader=", log.getvalue())

    def test_random_startup_does_not_consume_an_epoch_decision(self):
        engine, data = self.make_run()
        engine.dataloaders = data
        engine.epochs = 8
        engine.augmentation_strategy = "random"
        engine.augmentation_random_prob = .5
        with patch("engines.classification.random.random", return_value=.8) as draw:
            self.assertIs(engine._switch_dataloaders(4, for_verification=True), data["train"])
            draw.assert_not_called()
            self.assertIs(engine._switch_dataloaders(4), data["train_aug_off"])
            draw.assert_called_once_with()

    @unittest.skipUnless(os.environ.get("TORCHSUITE_TEST_SPAWN") == "1",
                         "enable the actual spawned-worker check with TORCHSUITE_TEST_SPAWN=1")
    def test_spawned_workers_deliver_first_batches_on_both_sides_of_transition(self):
        for strategy, cut, expected in (
            ("always", 5, [1, 1, 1]),
            ("off_first", 4, [2, 1, 1, 1]),
            ("off_first", 5, [1, 1, 1]),
            ("off_last", 3, [2, 2, 2, 2, 2]),
        ):
            with self.subTest(strategy=strategy, cut=cut):
                self.verify_resume(strategy, cut, expected, workers=1)


if __name__ == "__main__":
    unittest.main()
