"""Regression cases for bounded 2.5D input reuse in segmentation generation."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from dataloaders import prepare_data_segmentation as prepare


class SegmentationSliceCacheTests(unittest.TestCase):
    def test_writer_matches_uncached_pixels_masks_and_names_across_scans(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_dir = root / "input"
            annotations = root / "labels.csv"
            paths = {}
            rows = []
            for patient, day in ((11, 0), (12, 0), (12, 2)):
                case_day = f"case{patient}_day{day}"
                scan = input_dir / f"case{patient}" / case_day / "scans"
                scan.mkdir(parents=True)
                # Slice 2 is an unlabeled neighbor; slice 10 is constant.
                for number in (10, 2, 1, 11):
                    path = scan / f"slice_{number}_4_3_1.00_1.00.png"
                    pixels = np.full((3, 4), 450 + day, dtype=np.uint16)
                    if number != 10:
                        pixels[0, (patient + number + day) % 4] = 1000 + number
                        pixels[1, 1] = 650 + number
                    self.assertTrue(cv2.imwrite(str(path), pixels))
                    paths[(case_day, number)] = str(path)
                    if number != 2:
                        rows.append((f"{case_day}_slice_{number}", "large_bowel", "1 1"))
            with annotations.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("id", "class", "segmentation"))
                writer.writerows(rows)

            for stride in (0, 1, 2, 5):
                with self.subTest(stride=stride):
                    output = root / f"output-{stride}"
                    selected = [row[0] for row in rows]
                    triplets, ids = prepare.get_folder_files_2p5d(input_dir, selected, stride)
                    expected = {}
                    for triplet, sample_id in zip(triplets, ids):
                        case_day, _, number = sample_id.rpartition("_slice_")
                        number = int(number)
                        ordered = (1, 2, 10, 11)
                        anchor = ordered.index(number)
                        expected_paths = [
                            paths[(case_day, ordered[min(anchor + step * stride, 3)])]
                            for step in range(3)
                        ]
                        self.assertEqual(triplet, expected_paths)
                        split = "valid" if case_day.startswith("case11_") else "train"
                        name = f"{case_day}_{Path(triplet[0]).name}"
                        expected[(split, name)] = prepare.load_img_2p5d(triplet)

                    # Count input decodes only during the actual public writer entry point.
                    with patch.object(cv2, "imread", wraps=cv2.imread) as reads:
                        prepare.main("2.5d", stride, str(annotations), str(input_dir),
                                     str(output), ["11"], False, True)
                    self.assertEqual(reads.call_count, len({p for triplet in triplets for p in triplet}))
                    self.assertLess(reads.call_count, 3 * len(triplets))

                    expected_files = {
                        f"{split}/{folder}/{name}"
                        for split, name in expected
                        for folder in ("images", "masks", "masks_rgb")
                    }
                    actual_files = {p.relative_to(output).as_posix() for p in output.rglob("*.png")}
                    self.assertEqual(actual_files, expected_files)
                    for (split, name), expected_pixels in expected.items():
                        np.testing.assert_array_equal(
                            cv2.imread(str(output / split / "images" / name), cv2.IMREAD_UNCHANGED),
                            expected_pixels,
                        )
                        mask = np.zeros((3, 4), dtype=np.uint8)
                        mask[0, 0] = 3
                        np.testing.assert_array_equal(
                            cv2.imread(str(output / split / "masks" / name), cv2.IMREAD_UNCHANGED), mask
                        )
                        mask_bgr = np.zeros((3, 4, 3), dtype=np.uint8)
                        mask_bgr[0, 0] = (0, 0, 255)
                        np.testing.assert_array_equal(
                            cv2.imread(str(output / split / "masks_rgb" / name), cv2.IMREAD_UNCHANGED),
                            mask_bgr,
                        )

    def test_cache_evicts_lru_entries_and_does_not_store_oversized_slices(self):
        cache = prepare._NormalizedSliceCache(max_bytes=8, max_entries=3)
        tiny = np.arange(4, dtype=np.uint8).reshape(2, 2)
        oversized = np.zeros((3, 3), dtype=np.uint8)
        with patch.object(prepare, "_read_normalized_slice", side_effect=lambda p, _: (
            oversized if p == "big" else tiny
        )) as decode:
            for path in ("a", "b", "a", "c", "a", "b", "big", "big"):
                cache.read(path, None)
                self.assertLessEqual(cache._bytes, 8)
            self.assertEqual([x.args[0] for x in decode.call_args_list],
                             ["a", "b", "c", "b", "big", "big"])
        cache = prepare._NormalizedSliceCache(max_bytes=100, max_entries=1)
        with patch.object(prepare, "_read_normalized_slice", return_value=tiny) as decode:
            for path in ("a", "b", "a"):
                cache.read(path, None)
            self.assertEqual(decode.call_count, 3)
            self.assertEqual(len(cache._items), 1)

    def test_cache_hits_still_validate_shape_and_stacks_do_not_modify_slices(self):
        cache = prepare._NormalizedSliceCache()
        small = np.arange(4, dtype=np.uint8).reshape(2, 2)
        large = np.zeros((3, 3), dtype=np.uint8)
        with patch.object(prepare, "_read_normalized_slice", side_effect=lambda p, _: (
            large if p == "large" else small
        )):
            stack = prepare._stack_2p5d(["small"] * 3, cache.read)
            stack.fill(0)
            np.testing.assert_array_equal(cache.read("small", None), np.arange(4).reshape(2, 2))
            with self.assertRaisesRegex(ValueError, "shape differs.*small"):
                prepare._stack_2p5d(["large", "small", "large"], cache.read)

    def test_a_new_writer_call_rereads_replaced_source_and_public_load_is_uncached(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "slice_1.png"
            images, masks = root / "images", root / "masks"
            images.mkdir()
            masks.mkdir()
            annotations = prepare.pd.DataFrame(
                [("case11_day0_slice_1", "large_bowel", "1 1")],
                columns=("id", "class", "segmentation"),
            )
            for high, expected in ((True, [255, 0]), (False, [0, 255])):
                self.assertTrue(cv2.imwrite(
                    str(src), np.array([[4095, 0]] if high else [[0, 4095]], dtype=np.uint16)
                ))
                prepare.create_and_write_img_msk_2p5d(
                    [[str(src)] * 3], ["case11_day0_slice_1"], str(images), str(masks),
                    annotations, False,
                )
                actual = cv2.imread(str(images / "case11_day0_slice_1.png"), cv2.IMREAD_UNCHANGED)
                np.testing.assert_array_equal(actual[..., 0], np.array([expected]))
            with patch.object(cv2, "imread", wraps=cv2.imread) as reads:
                prepare.load_img_2p5d([str(src)] * 3)
            self.assertEqual(reads.call_count, 3)


if __name__ == "__main__":
    unittest.main()
