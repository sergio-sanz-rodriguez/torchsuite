"""COCO polygons must remain separate instances after PNG and loader roundtrips."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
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
        # Replace only the optional pycocotools index, not image decoding or
        # rasterization. The real-index tests below check ordering and I/O.
        filename = "sample.png"
        Image.new("RGB", size).save(self.root / filename)
        categories = json.loads(self.annotations.read_text(encoding="utf-8"))
        coco = SimpleNamespace(
            dataset=categories,
            getAnnIds=lambda imgIds: range(len(annotations)),
            loadAnns=lambda ids: [annotations[index] for index in ids],
            loadImgs=lambda image_id: [{"file_name": filename}],
        )
        source = SimpleNamespace(ids=[1], root=self.root, coco=coco)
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


@unittest.skipUnless(importlib.util.find_spec("pycocotools"), "requires pycocotools")
class CocoAnnotationFirstTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.image_dir = self.root / "images"
        self.mask_dir = self.root / "masks"
        self.annotations = self.root / "annotations.json"

        # File metadata order differs from image ID order. On image 6,
        # annotation 90 must be drawn before annotation 3, not sorted by ID.
        image_ids = (6, 2, 1, 4, 3, 5)
        specifications = [
            (90, 6, 1, [square(1, 1, size=6)]),
            (3, 6, 2, [square(3, 3, size=5)]),
            (5, 2, 2, [square(1, 1)]),
            (6, 3, 1, {"size": [12, 12], "counts": [144]}),
            (7, 4, 1, [[1, 2, 3, 4]]),
            (20, 1, 1, [square(0, 0), square(7, 7)]),
        ]
        for image_id in image_ids:
            Image.new("RGB", (12, 12), (image_id, 0, 0)).save(self.source / f"{image_id}.png")
        self.annotations.write_text(json.dumps({
            "images": [{"id": i, "file_name": f"{i}.png"} for i in image_ids],
            "categories": [{"id": 2, "name": "other"}, {"id": 1, "name": "person"}],
            "annotations": [
                {"id": i, "image_id": image, "category_id": category, "segmentation": polygons}
                for i, image, category, polygons in specifications
            ],
        }), encoding="utf-8")

    def convert(self, converter, **kwargs):
        opened_sources = []
        open_image = Image.open

        def observe_decode(path, *args, **kw):
            if Path(path).parent == self.source:
                opened_sources.append(Path(path).name)
            return open_image(path, *args, **kw)

        with patch.object(Image, "open", side_effect=observe_decode):
            mapping = converter(
                self.source, self.annotations, self.image_dir, self.mask_dir, label="x", **kwargs,
            )
        return opened_sources, mapping

    def assert_output_ids(self, *expected):
        counts = len(expected)
        names = [f"{i:06d}_x.png" for i in range(counts)]
        self.assertEqual(sorted(p.name for p in self.image_dir.iterdir()), names)
        self.assertEqual(sorted(p.name for p in self.mask_dir.iterdir()), names)
        for name, image_id in zip(names, expected):
            with Image.open(self.image_dir / name) as image:
                self.assertEqual(image.mode, "RGBA")
                self.assertEqual(image.getpixel((0, 0)), (image_id, 0, 0, 255))

    def test_pennfudan_filters_before_decode_in_ascending_image_order(self):
        opened, _ = self.convert(coco_dataset_utils.COCO_2_PennFudanPed)
        self.assertEqual(opened, ["1.png", "6.png"])
        self.assert_output_ids(1, 6)
        with Image.open(self.mask_dir / "000000_x.png") as mask:
            self.assertEqual((mask.getpixel((1, 1)), mask.getpixel((8, 8))), (1, 1))

    def test_semantic_converter_only_decodes_selected_polygon_images(self):
        opened, mapping = self.convert(coco_dataset_utils.COCO_2_ImgMsk, class_dictionary={8: "person"})
        self.assertEqual(opened, ["1.png", "6.png"])
        self.assertEqual(mapping, {1: 8})
        self.assert_output_ids(1, 6)
        with Image.open(self.mask_dir / "000001_x.png") as mask:
            self.assertEqual(mask.getpixel((3, 3)), 8)

    def test_all_categories_preserve_category_and_polygon_order(self):
        opened, mapping = self.convert(coco_dataset_utils.COCO_2_ImgMsk)
        self.assertEqual(opened, ["1.png", "2.png", "6.png"])
        self.assertEqual(list(mapping.items()), [(2, 2), (1, 1)])
        self.assert_output_ids(1, 2, 6)
        with Image.open(self.mask_dir / "000002_x.png") as mask:
            self.assertEqual((mask.getpixel((1, 1)), mask.getpixel((3, 3))), (1, 2))

    def test_no_matching_category_performs_no_decodes(self):
        opened, mapping = self.convert(coco_dataset_utils.COCO_2_ImgMsk, class_dictionary={8: "missing"})
        self.assertEqual(opened, [])
        self.assertEqual(mapping, {})
        self.assert_output_ids()


if __name__ == "__main__":
    unittest.main()
