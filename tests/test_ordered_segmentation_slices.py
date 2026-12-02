"""CPU tests for ordering, grouping and writing 2.5D segmentation slices."""
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from dataloaders.prepare_data_segmentation import get_folder_files_2p5d, load_img_2p5d


PREPARE_SCRIPT = Path(__file__).resolve().parents[1] / "dataloaders" / "prepare_data_segmentation.py"


class OrderedSegmentationSlicesTests(unittest.TestCase):
    def test_neighbors_are_numeric_not_filesystem_or_lexical_order(self):
        scan = "/images/case11/case11_day0/scans"
        listing = ["slice_11.png", "README.txt", "slice_1.png", "slice_2.jpg",
                   "slice_10.png", "slice_2.png", "preview.png"]
        selected = ["case11_day0_slice_11", "case11_day0_slice_1"]
        with patch("dataloaders.prepare_data_segmentation.os.walk",
                   return_value=[(scan, [], listing)]):
            paths, ids = get_folder_files_2p5d(scan, selected)
        self.assertEqual(ids, ["case11_day0_slice_1", "case11_day0_slice_11"])
        self.assertEqual([[Path(p).name for p in triplet] for triplet in paths],
                         [["slice_1.png", "slice_2.png", "slice_10.png"],
                          ["slice_11.png", "slice_11.png", "slice_11.png"]])

    def test_stride_is_by_sorted_position_and_clamps_at_the_end(self):
        scan = "/images/case11/case11_day0/scans"
        listing = ["slice_100.png", "slice_1.png", "slice_3.png", "slice_25.png"]
        selected = ["case11_day0_slice_1", "case11_day0_slice_25"]
        for stride, expected in (
            (2, [["slice_1.png", "slice_25.png", "slice_100.png"],
                 ["slice_25.png", "slice_100.png", "slice_100.png"]]),
            (0, [["slice_1.png"] * 3, ["slice_25.png"] * 3]),
        ):
            with self.subTest(stride=stride), patch(
                "dataloaders.prepare_data_segmentation.os.walk", return_value=[(scan, [], listing)]
            ):
                paths, _ = get_folder_files_2p5d(scan, selected, stride=stride)
                self.assertEqual([[Path(p).name for p in triplet] for triplet in paths], expected)

    def test_same_case_day_separate_directories_do_not_mix(self):
        with tempfile.TemporaryDirectory() as temp:
            case_day = Path(temp) / "case11_day0"
            scan_a, scan_b = case_day / "scan_a", case_day / "scan_b"
            scan_a.mkdir(parents=True)
            scan_b.mkdir()
            (scan_a / "slice_1.png").touch()
            (scan_b / "slice_2.png").touch()
            paths, ids = get_folder_files_2p5d(case_day, ["case11_day0_slice_1"])
            self.assertEqual(ids, ["case11_day0_slice_1"])
            self.assertEqual(paths, [[str(scan_a / "slice_1.png")] * 3])

    def test_flat_case_days_do_not_mix(self):
        scan = "/images/flat"
        listing = ["case11_day1_slice_2.png", "case11_day0_slice_3.png",
                   "case11_day0_slice_1.png", "case12_day0_slice_2.png"]
        with patch("dataloaders.prepare_data_segmentation.os.walk",
                   return_value=[(scan, [], listing)]):
            paths, ids = get_folder_files_2p5d(scan, ["case11_day0_slice_1"])
        self.assertEqual(ids, ["case11_day0_slice_1"])
        self.assertEqual([Path(p).name for p in paths[0]],
                         ["case11_day0_slice_1.png", "case11_day0_slice_3.png",
                          "case11_day0_slice_3.png"])

    def test_ambiguous_slice_number_fails_within_one_scan(self):
        scan = "/images/case11_day0/scans"
        listing = ["slice_1.png", "slice_02_3_3_1.00_1.00.png", "slice_2_4_4_1.00_1.00.png"]
        with patch("dataloaders.prepare_data_segmentation.os.walk",
                   return_value=[(scan, [], listing)]):
            with self.assertRaisesRegex(ValueError, "duplicate slice number 2"):
                get_folder_files_2p5d(scan, ["case11_day0_slice_1"])

    def test_negative_stride_does_not_wrap_to_the_end(self):
        with self.assertRaisesRegex(ValueError, "stride"):
            get_folder_files_2p5d("/not/opened", [], stride=-1)

    def test_constant_slice_is_zero_and_mismatched_shape_reports_path(self):
        pixels = np.full((3, 4), 900, dtype=np.uint16)
        with patch("dataloaders.prepare_data_segmentation.cv2.imread", return_value=pixels):
            channels = load_img_2p5d(["anchor.png", "next.png", "last.png"])
        self.assertEqual(channels.shape, (3, 4, 3))
        self.assertEqual(channels.dtype, np.uint8)
        self.assertFalse(channels.any())

        with patch("dataloaders.prepare_data_segmentation.cv2.imread",
                   side_effect=[pixels, pixels[:, :2]]):
            with self.assertRaisesRegex(ValueError, "shape differs.*neighbor.png"):
                load_img_2p5d(["anchor.png", "neighbor.png", "last.png"])

    def test_cli_preserves_anchor_mask_and_channel_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "images"
            scan = images / "case11" / "case11_day0" / "scans"
            scan.mkdir(parents=True)
            for i, col in ((10, 2), (1, 0), (2, 1)):
                pixels = np.zeros((3, 4), dtype=np.uint16)
                pixels[0, col] = 4095
                self.assertTrue(cv2.imwrite(str(scan / f"slice_{i}_4_3_1.00_1.00.png"), pixels))

            annotations = root / "train.csv"
            with annotations.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "class", "segmentation"])
                writer.writerow(["case11_day0_slice_1", "large_bowel", "1 1"])
            out = root / "output"
            result = subprocess.run(
                [sys.executable, str(PREPARE_SCRIPT), "-dimension", "2.5d", "-csv",
                 str(annotations), "-input_dir", str(images), "-output_dir", str(out)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            filename = "case11_day0_slice_1_4_3_1.00_1.00.png"
            rendered = cv2.imread(str(out / "valid" / "images" / filename), cv2.IMREAD_UNCHANGED)
            mask = cv2.imread(str(out / "valid" / "masks" / filename), cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(rendered)
            self.assertIsNotNone(mask)
            self.assertEqual(rendered.shape, (3, 4, 3))
            self.assertEqual(mask.shape, (3, 4))
            expected_row = np.zeros((4, 3), dtype=np.uint8)
            expected_row[:3, :] = np.eye(3, dtype=np.uint8) * 255
            np.testing.assert_array_equal(rendered[0], expected_row)
            self.assertEqual(np.count_nonzero(mask), 1)
            self.assertEqual(mask[0, 0], 3)


if __name__ == "__main__":
    unittest.main()
