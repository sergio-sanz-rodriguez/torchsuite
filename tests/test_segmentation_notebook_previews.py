"""Run both notebook preview sections against the real CPU prediction API."""

import json
import random
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.utils.data import DataLoader, Dataset

from engines.segmentation import SegmentationEngine


ROOT = Path(__file__).resolve().parents[1]


class PreviewSamples(Dataset):
    """Image values identify each sample, independently of its class mask."""

    def __init__(self, count):
        self.count = count
        self.reads = []

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        self.reads.append(index)
        display = torch.full((3, 2, 2), index / 64)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        mask = torch.zeros(3, 2, 2)
        mask[index % 3] = 1
        return (display - mean) / std, mask


class PreviewModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, inputs):
        indices = ((inputs[:, 0, 0, 0] * 0.229 + 0.485) * 64).round().long()
        self.seen.extend(indices.tolist())
        result = inputs.new_zeros(inputs.shape)
        result[torch.arange(len(inputs)), indices % 3] = 1
        return result


class SegmentationNotebookPreviewTests(unittest.TestCase):
    def run_preview(self, name, loader_name, count):
        notebook = ROOT / f"image_segmentation_{name}.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        dataset = PreviewSamples(count)
        loader = DataLoader(dataset, batch_size=4, shuffle=False)
        model = PreviewModel()
        engine = SegmentationEngine(model=model, device="cpu", log_verbose=False)
        engine._progress_bar = lambda dataloader, **kwargs: enumerate(dataloader)
        plots = []
        env = {
            "engine": engine,
            "torch": torch,
            "random": random,
            "SEED": 42,
            "NUM_CLASSES": 3,
            loader_name: loader,
            "THEME": "light",
            "color_map": {},
            "target_categories": {0: "background", 1: "A", 2: "B"},
            "plt": SimpleNamespace(subplots=lambda *args, **kwargs: (None, (0, 1)), show=lambda: None),
            "collapse_one_hot_mask": lambda mask: mask.argmax(dim=0),
            "create_label_class_dict": lambda mask, categories: categories,
            "display_image_with_mask": lambda image, mask, **kw: plots.append(
                (round(image[0, 0, 0].item() * 64), mask[0, 0].item(), kw["ax"])
            ),
        }
        for i, cell in enumerate(cells[-2:]):
            exec(compile("".join(cell["source"]), f"{notebook}:preview-{i}", "exec"), env)
        return dataset, loader, model, plots, env

    def test_selects_only_displayed_inputs_and_never_renders_padding(self):
        for name, loader_name in (("organs", "val_dataloader"), ("vehicles", "test_dataloader")):
            for count, expected_count in ((40, 14), (25, 13)):
                with self.subTest(notebook=name, samples=count):
                    dataset, loader, model, plots, env = self.run_preview(name, loader_name, count)
                    indices = env["preview_indices"]
                    self.assertEqual(len(indices), expected_count)
                    self.assertEqual(len(set(indices)), expected_count)
                    for start in range(0, min(count, 28), 4):
                        self.assertEqual(
                            sum(start <= i < start + 4 for i in indices),
                            min(2, count - start),
                        )
                    self.assertEqual(model.seen, indices)
                    self.assertEqual(dataset.reads, indices + indices)  # Predict, then display.
                    self.assertEqual(plots, [(i, i % 3, ax) for i in indices for ax in (0, 1)])
                    self.assertEqual(len(loader.dataset), count)  # Full loader is untouched.

    def test_empty_heldout_split_does_not_invoke_inference_or_plot(self):
        for name, loader_name in (("organs", "val_dataloader"), ("vehicles", "test_dataloader")):
            with self.subTest(notebook=name):
                dataset, _, model, plots, env = self.run_preview(name, loader_name, 0)
                self.assertEqual(dataset.reads, [])
                self.assertEqual(model.seen, [])
                self.assertEqual(plots, [])
                self.assertIsNone(env["preview_predictions"])


if __name__ == "__main__":
    unittest.main()
