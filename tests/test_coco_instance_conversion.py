"""COCO polygons must remain separate instances after PNG and loader roundtrips."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from dataloaders.obj_dect_dataloaders import ProcessDataset
from utils import coco_dataset_utils


def square(left, top, size=2):
    return [left, top, left + size, top, left + size, top + size, left, top + size]


def person(*polygons):
    return {"category_id": 1, "segmentation": list(polygons)}


class CocoInstanceConversionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.annotations = self.root / "annotations.json"
        self.annotations.write_text(
            json.dumps({"categories": [{"id": 1, "name": "person"}]}),
            encoding="utf-8",
        )

    def convert(self, annotations, size=(12, 12)):
        # Replace only the external dataset reader. Rasterization, PNG I/O and
        # instance extraction are the production implementations.
        source = [(Image.new("RGB", size), annotations)]
        with patch.object(coco_dataset_utils.datasets, "CocoDetection", return_value=source):
            coco_dataset_utils.COCO_2_PennFudanPed(
                str(self.root), str(self.annotations),
                str(self.root / "images"), str(self.root / "masks"),
            )
        dataset = ProcessDataset(self.root, "images", "masks", transforms=None, num_classes=1)
        return dataset[0]

    def test_two_people_produce_two_boxes_and_masks(self):
        _, target = self.convert([person(square(1, 1)), person(square(7, 7))])
        self.assertEqual(target["labels"].tolist(), [1, 1])
        self.assertEqual(target["boxes"].tolist(), [[1.0, 1.0, 3.0, 3.0], [7.0, 7.0, 9.0, 9.0]])
        self.assertEqual(tuple(target["masks"].shape), (2, 12, 12))
        self.assertFalse(torch.any(target["masks"][0] & target["masks"][1]).item())

    def test_polygon_parts_of_one_person_share_an_instance(self):
        _, target = self.convert([
            person(square(1, 1), square(5, 1)),
            person(square(7, 7)),
        ])
        self.assertEqual(target["boxes"].tolist(), [[1.0, 1.0, 7.0, 3.0], [7.0, 7.0, 9.0, 9.0]])
        self.assertEqual(target["masks"].shape[0], 2)
        self.assertEqual(target["masks"][0, 2, 2].item(), 1)
        self.assertEqual(target["masks"][0, 2, 6].item(), 1)
        self.assertEqual(target["masks"][0, 2, 4].item(), 0)

    def test_more_than_255_instances_survive_16_bit_png_roundtrip(self):
        annotations = [
            person(square(1 + column * 3, 1 + row * 3, size=1))
            for row in range(16)
            for column in range(16)
        ]
        _, target = self.convert(annotations, size=(50, 50))
        self.assertEqual(target["labels"].tolist(), [1] * 256)
        self.assertEqual(tuple(target["boxes"].shape), (256, 4))
        self.assertEqual(torch.unique(target["boxes"], dim=0).shape[0], 256)
        self.assertTrue(torch.all(target["masks"].sum(dim=(1, 2)) == 4).item())
        with Image.open(self.root / "masks" / "000000.png") as mask:
            self.assertEqual(mask.getextrema(), (0, 256))

    def test_person_covering_image_is_not_mistaken_for_background(self):
        _, target = self.convert([person(square(0, 0, size=11))])
        self.assertEqual(target["labels"].tolist(), [1])
        self.assertEqual(target["boxes"].tolist(), [[0.0, 0.0, 11.0, 11.0]])
        self.assertTrue(torch.all(target["masks"] == 1).item())

    def test_thin_polygons_are_filtered_without_losing_valid_targets(self):
        # Both polygons have positive continuous area, but integer coordinates
        # rasterize them as one column or one row respectively.
        thin_column = [1, 1, 1.8, 1, 1.8, 4, 1, 4]
        thin_row = [5, 2, 8, 2, 8, 2.8, 5, 2.8]
        _, target = self.convert([
            person(thin_column), person(square(7, 7)), person(thin_row),
        ])
        self.assertEqual(target["boxes"].tolist(), [[7.0, 7.0, 9.0, 9.0]])
        expected_mask = torch.zeros((1, 12, 12), dtype=torch.uint8)
        expected_mask[0, 7:10, 7:10] = 1
        torch.testing.assert_close(target["masks"], expected_mask)
        self.assertEqual(target["labels"].tolist(), [1])
        self.assertEqual(target["area"].tolist(), [4.0])
        self.assertEqual(target["iscrowd"].tolist(), [0])

    def test_image_with_only_a_thin_instance_has_empty_detection_targets(self):
        thin_column = [1, 1, 1.8, 1, 1.8, 4, 1, 4]
        img, target = self.convert([person(thin_column)])
        self.assertEqual(tuple(img.shape), (3, 12, 12))
        self.assertEqual(tuple(target["boxes"].shape), (0, 4))
        self.assertEqual(tuple(target["masks"].shape), (0, 12, 12))
        self.assertEqual(target["boxes"].dtype, torch.float32)
        self.assertEqual(target["masks"].dtype, torch.uint8)
        for key in ("labels", "area", "iscrowd"):
            with self.subTest(key=key):
                self.assertEqual(tuple(target[key].shape), (0,))

    def test_instance_count_exceeding_png_range_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at most 65535"):
            self.convert([person(square(1, 1))] * 65536)
        self.assertEqual(list((self.root / "images").iterdir()), [])
        self.assertEqual(list((self.root / "masks").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
