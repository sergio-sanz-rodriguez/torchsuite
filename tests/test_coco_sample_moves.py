"""Regressions for preserving image and mask files while moving COCO pairs."""
import tempfile
import unittest
from pathlib import Path

from utils.coco_dataset_utils import move_samples


class MoveSamplesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.images = self.root / "source_images"
        self.masks = self.root / "source_masks"
        self.images.mkdir()
        self.masks.mkdir()
        self.validation = self.root / "validation"
        self.test = self.root / "test"

    def pair(self, stem, image_suffix=".png", mask_suffix=".png"):
        (self.images / f"{stem}{image_suffix}").write_bytes(f"image:{stem}".encode())
        (self.masks / f"{stem}{mask_suffix}").write_bytes(f"mask:{stem}".encode())

    def snapshot_sources(self):
        return {
            str(path.relative_to(self.root)): path.read_bytes()
            for directory in (self.images, self.masks)
            for path in directory.iterdir()
            if path.is_file()
        }

    def move(self, count):
        move_samples(self.images, self.masks, self.validation, self.test, count)

    def test_same_named_images_and_masks_both_survive_in_each_split(self):
        for stem in ("a", "b", "c", "d"):
            self.pair(stem)

        self.move(2)

        observed = set()
        for split in (self.validation, self.test):
            image_files = sorted((split / "images").iterdir())
            self.assertEqual(len(image_files), 2)
            self.assertEqual(
                {path.name for path in image_files},
                {path.name for path in (split / "masks").iterdir()},
            )
            for path in image_files:
                self.assertEqual(path.read_bytes(), f"image:{path.stem}".encode())
                self.assertEqual((split / "masks" / path.name).read_bytes(), f"mask:{path.stem}".encode())
                observed.add(path.stem)
        self.assertEqual(observed, {"a", "b", "c", "d"})
        self.assertEqual(self.snapshot_sources(), {})

    def test_pairs_by_stem_and_retains_different_extensions(self):
        self.pair("a", image_suffix=".jpg")
        self.move(1)
        self.assertEqual((self.test / "images" / "a.jpg").read_bytes(), b"image:a")
        self.assertEqual((self.test / "masks" / "a.png").read_bytes(), b"mask:a")

    def test_zero_moves_no_pairs_to_test(self):
        self.pair("a")
        self.pair("b")
        self.move(0)
        self.assertEqual({p.name for p in (self.validation / "images").iterdir()}, {"a.png", "b.png"})
        self.assertEqual(list((self.test / "images").iterdir()), [])
        self.assertEqual(list((self.test / "masks").iterdir()), [])
        for stem in ("a", "b"):
            self.assertEqual((self.validation / "masks" / f"{stem}.png").read_bytes(), f"mask:{stem}".encode())

    def test_collision_is_rejected_before_any_source_move(self):
        self.pair("a")
        self.pair("b")
        before = self.snapshot_sources()
        destination = self.validation / "masks" / "b.png"
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"existing-mask")

        with self.assertRaisesRegex(ValueError, "destination already exists"):
            self.move(0)

        self.assertEqual(self.snapshot_sources(), before)
        self.assertEqual(destination.read_bytes(), b"existing-mask")

    def test_missing_and_mismatched_pairs_are_rejected_without_moves(self):
        self.pair("a")
        (self.images / "b.png").write_bytes(b"image:b")
        for extra_mask in (False, True):
            with self.subTest(extra_mask=extra_mask):
                if extra_mask:
                    (self.masks / "c.png").write_bytes(b"mask:c")
                before = self.snapshot_sources()
                with self.assertRaisesRegex(ValueError, "image/mask mismatch"):
                    self.move(1)
                self.assertEqual(self.snapshot_sources(), before)

    def test_duplicate_stems_are_rejected_without_moves(self):
        self.pair("a")
        (self.images / "a.jpg").write_bytes(b"second-image")
        before = self.snapshot_sources()
        with self.assertRaisesRegex(ValueError, "duplicate image stem"):
            self.move(1)
        self.assertEqual(self.snapshot_sources(), before)

    def test_invalid_counts_are_rejected_without_moves(self):
        self.pair("a")
        before = self.snapshot_sources()
        for count in (-1, 2, 0.5, True):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    self.move(count)
                self.assertEqual(self.snapshot_sources(), before)

    def test_overlapping_outputs_are_rejected_without_moves(self):
        self.pair("a")
        before = self.snapshot_sources()
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            move_samples(self.images, self.masks, self.validation, self.validation, 1)
        self.assertEqual(self.snapshot_sources(), before)


if __name__ == "__main__":
    unittest.main()
