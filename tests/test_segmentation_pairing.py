"""CPU regressions for matching real segmentation images and masks."""

import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from dataloaders.segmentation_dataloaders import ProcessDatasetSegmentation


class SegmentationPairingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.images = self.root / "images"
        self.masks = self.root / "masks"
        self.images.mkdir()
        self.masks.mkdir()

    def write_image(self, name, value=10):
        Image.new("RGB", (3, 2), (value,) * 3).save(self.images / name)

    def write_mask(self, name, label=0):
        Image.new("L", (3, 2), label).save(self.masks / name)

    def dataset(self):
        return ProcessDatasetSegmentation(
            self.root, "images", "masks", class_dictionary={0: "background", 7: "vehicle"}
        )

    def test_pairs_by_stem_not_filename_order_and_skips_non_samples(self):
        # The two directory orders differ when sorted by full filename:
        # a.JPG precedes a.middle.png, but a.middle.PNG precedes a.png.
        self.write_image("a.middle.png", 20)
        self.write_image("a.JPG", 10)
        self.write_mask("a.png", 7)
        self.write_mask("a.middle.PNG", 0)
        for directory in (self.images, self.masks):
            (directory / "README.txt").write_text("not a sample", encoding="utf-8")
            (directory / "archive.png").mkdir()
            (directory / ".ignored.png").touch()

        dataset = self.dataset()
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.imgs, ["a.JPG", "a.middle.png"])
        self.assertEqual(dataset.masks, ["a.png", "a.middle.PNG"])
        first_image, first_mask = dataset[0]
        second_image, second_mask = dataset[1]
        torch.testing.assert_close(first_image, torch.full_like(first_image, 10 / 255))
        torch.testing.assert_close(second_image, torch.full_like(second_image, 20 / 255))
        self.assertEqual(first_mask.sum(dim=(1, 2)).tolist(), [0, 6])
        self.assertEqual(second_mask.sum(dim=(1, 2)).tolist(), [6, 0])

    def test_rejects_equal_counts_with_different_stems(self):
        self.write_image("a.png")
        self.write_mask("b.png")
        with self.assertRaisesRegex(ValueError, r"missing masks for image stems: a.*orphan mask stems: b"):
            self.dataset()

    def test_rejects_missing_mask(self):
        self.write_image("a.png")
        self.write_mask("a.png")
        self.write_image("b.png")
        with self.assertRaisesRegex(ValueError, r"missing masks for image stems: b"):
            self.dataset()

    def test_rejects_orphan_mask(self):
        self.write_image("a.png")
        self.write_mask("a.png")
        self.write_mask("b.png")
        with self.assertRaisesRegex(ValueError, r"orphan mask stems: b"):
            self.dataset()

    def test_rejects_duplicate_image_stem(self):
        self.write_image("a.jpg")
        self.write_image("a.png")
        self.write_mask("a.png")
        with self.assertRaisesRegex(ValueError, r"duplicate image stem 'a'.*a.jpg.*a.png"):
            self.dataset()

    def test_rejects_duplicate_mask_stem(self):
        self.write_image("a.png")
        self.write_mask("a.jpg")
        self.write_mask("a.png")
        with self.assertRaisesRegex(ValueError, r"duplicate mask stem 'a'.*a.jpg.*a.png"):
            self.dataset()

    def test_empty_split_stays_empty(self):
        self.assertEqual(len(self.dataset()), 0)


if __name__ == "__main__":
    unittest.main()
