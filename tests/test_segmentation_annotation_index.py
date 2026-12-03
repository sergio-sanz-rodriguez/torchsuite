"""Regression tests for the shared segmentation annotation index."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

from dataloaders import prepare_data_segmentation as prepare


class SegmentationAnnotationIndexTests(unittest.TestCase):
    def test_lookup_preserves_row_order_duplicates_and_missing_ids(self):
        # Nonunique pandas index labels must not affect positional lookup.
        annotations = pd.DataFrame(
            {
                "id": ["a", "b", "a", None, "a"],
                "class": ["stomach", "small_bowel", "stomach", "large_bowel", "large_bowel"],
                "segmentation": ["1 1", "3 2", "7 1", "2 4", np.nan],
            },
            index=[3, 5, 3, 1, 0],
        )
        original = annotations.copy(deep=True)
        index = prepare._index_annotation_rows(annotations)
        for image_id in ("a", "b", "unknown", None):
            with self.subTest(image_id=image_id):
                pd.testing.assert_frame_equal(
                    prepare._rows_for_image(annotations, image_id, index),
                    annotations[annotations["id"] == image_id],
                )
        pd.testing.assert_frame_equal(annotations, original)

    def test_generation_builds_one_index_across_folders_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "images"
            records = []
            for patient in (1, 2):
                prefix = f"case{patient}_day0"
                scan = images / f"case{patient}" / prefix / "scans"
                scan.mkdir(parents=True)
                for frame in range(1, 5):
                    pixels = np.arange(12, dtype=np.uint16).reshape(3, 4)
                    pixels = np.roll(pixels * 70, frame + patient)
                    self.assertTrue(cv2.imwrite(str(scan / f"slice_{frame:04}_4_3_1.00_1.00.png"), pixels))
                # Overlapping positive masks and a NaN-only anchor exercise the
                # existing grayscale conversion and both dropna policies.
                records += [
                    (f"{prefix}_slice_0001", "large_bowel", "1 3"),
                    (f"{prefix}_slice_0001", "small_bowel", "2 3"),
                    (f"{prefix}_slice_0001", "stomach", "6 1"),
                    (f"{prefix}_slice_0003", "stomach", None),
                    (f"{prefix}_slice_0004", "stomach", "12 1"),
                ]
            csv_path = root / "annotations.csv"
            pd.DataFrame(records, columns=["id", "class", "segmentation"]).to_csv(csv_path, index=False)

            for dimension in ("2d", "2.5d"):
                for dropna in (False, True):
                    with self.subTest(dimension=dimension, remove_non_seg=dropna):
                        expected = root / f"unindexed-{dimension}-{dropna}"
                        actual = root / f"indexed-{dimension}-{dropna}"
                        args = (dimension, 1, str(csv_path), str(images))
                        kwargs = {"valid_patients": ["2"], "remove_non_seg": dropna, "mask_rgb": True}
                        # Exercise the original boolean row filter in the same writer.
                        with patch.object(prepare, "_rows_for_image",
                                          side_effect=lambda df, key, ix: df[df["id"] == key]):
                            prepare.main(*args, str(expected), **kwargs)
                        with patch.object(prepare, "_index_annotation_rows",
                                          wraps=prepare._index_annotation_rows) as builder:
                            prepare.main(*args, str(actual), **kwargs)
                        builder.assert_called_once()
                        self.assertEqual(self._manifest(expected), self._manifest(actual))
                        self.assertEqual(len(self._manifest(actual)), 12 if dropna else 18)
                        for split, patient in (("train", 1), ("valid", 2)):
                            directory = actual / split
                            prefix = f"case{patient}_day0_slice_"
                            for kind in ("images", "masks", "masks_rgb"):
                                produced = [p.name for p in (directory / kind).glob("*.png")]
                                expected_frames = [1, 4] if dropna else [1, 3, 4]
                                self.assertCountEqual(
                                    produced,
                                    [f"{prefix}{n:04}_4_3_1.00_1.00.png" for n in expected_frames],
                                )
                            gray = cv2.imread(str(directory / "masks" / f"{prefix}0001_4_3_1.00_1.00.png"),
                                              cv2.IMREAD_UNCHANGED)
                            np.testing.assert_array_equal(gray[0], [3, 0, 0, 2])
                            if not dropna:
                                blank = cv2.imread(str(directory / "masks" / f"{prefix}0003_4_3_1.00_1.00.png"),
                                                   cv2.IMREAD_UNCHANGED)
                                self.assertFalse(blank.any())

    @staticmethod
    def _manifest(directory):
        """Compare filenames and decoded arrays, not PNG encoder metadata."""
        result = {}
        for path in directory.rglob("*.png"):
            pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            result[path.relative_to(directory)] = (pixels.shape, pixels.dtype.str, pixels.tobytes())
        return result


if __name__ == "__main__":
    unittest.main()
