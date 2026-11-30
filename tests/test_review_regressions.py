"""Small CPU regressions for dataset and scheduler correctness."""
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from dataloaders.obj_dect_dataloaders import ProcessDatasetYOLO
from engines.schedulers import FixedLRSchedulerWrapper, WarmupCosineAnnealingLR


class YoloDatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "images").mkdir()
        (self.root / "labels").mkdir()

    def image(self, stem):
        Image.new("RGB", (10, 10)).save(self.root / "images" / f"{stem}.png")

    def label(self, stem, *classes):
        (self.root / "labels" / f"{stem}.txt").write_text(
            "".join(f"{class_id} 0.5 0.5 0.4 0.4\n" for class_id in classes),
            encoding="utf-8",
        )

    def dataset(self):
        return ProcessDatasetYOLO(self.root, "images", "labels", num_classes=2)

    def test_fails_before_using_a_different_images_labels(self):
        self.image("a")
        self.image("b")
        self.label("a", 0)
        self.label("c", 1)
        with self.assertRaisesRegex(ValueError, "missing labels.*b"):
            self.dataset()

    def test_pairs_by_stem_and_ignores_non_labels(self):
        self.image("a")
        self.image("b")
        self.label("a", 0)
        self.label("b", 1)
        (self.root / "labels" / "README.md").write_text("notes", encoding="utf-8")
        ds = self.dataset()
        self.assertEqual(ds[0][1]["labels"].tolist(), [1])
        self.assertEqual(ds[1][1]["labels"].tolist(), [2])

    def test_same_class_id_maps_identically_with_and_without_class_zero(self):
        self.image("a")
        self.image("b")
        self.label("a", 0, 1)
        self.label("b", 1)
        ds = self.dataset()
        self.assertEqual(ds[0][1]["labels"].tolist(), [1, 2])
        self.assertEqual(ds[1][1]["labels"].tolist(), [2])

    def test_duplicate_image_stem_is_rejected(self):
        self.image("a")
        Image.new("RGB", (10, 10)).save(self.root / "images" / "a.jpg")
        self.label("a", 0)
        with self.assertRaisesRegex(ValueError, "duplicate image stem"):
            self.dataset()


class SchedulerTests(unittest.TestCase):
    def test_warmup_and_cosine_share_the_configured_base_lr(self):
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))], lr=0.1)
        schedule = WarmupCosineAnnealingLR(optimizer, warmup_epochs=2, T_max=4, eta_min=0.02)
        actual = [optimizer.param_groups[0]["lr"]]
        for _ in range(4):
            optimizer.step()
            schedule.step()
            actual.append(optimizer.param_groups[0]["lr"])
        for lr, expected in zip(actual, [0.02, 0.06, 0.10, 0.06, 0.02]):
            self.assertAlmostEqual(float(lr), expected, places=7)

    def test_invalid_warmup_interval_is_rejected(self):
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))], lr=0.1)
        with self.assertRaisesRegex(ValueError, "warmup_epochs"):
            WarmupCosineAnnealingLR(optimizer, warmup_epochs=2, T_max=2)

    def test_fixed_lr_reporting_covers_all_groups(self):
        optimizer = torch.optim.SGD([
            {"params": [torch.nn.Parameter(torch.zeros(()))], "lr": 0.1},
            {"params": [torch.nn.Parameter(torch.zeros(()))], "lr": 0.2},
        ])
        schedule = FixedLRSchedulerWrapper(
            torch.optim.lr_scheduler.StepLR(optimizer, step_size=1),
            fixed_lr=0.01,
            fixed_epoch=1,
        )
        optimizer.step()
        schedule.step()
        self.assertEqual(schedule.get_last_lr(), [0.01, 0.01])
        self.assertEqual(schedule.get_last_lr(), [g["lr"] for g in optimizer.param_groups])


if __name__ == "__main__":
    unittest.main()
