"""Check notebook worker settings without running models or GPU cells."""

import ast
import importlib
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
import wave

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor


ROOT = Path(__file__).resolve().parents[1]
FACTORY_MODULES = {"dataloaders.audio_dataloaders", "dataloaders.image_dataloaders"}


def notebook_worker_config(notebook):
    """Find the worker setting and all TorchSuite loader calls in code cells."""
    cells = []
    for index, cell in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"], start=1):
        if cell["cell_type"] == "code":
            # Make notebook shell commands and magic lines parseable, not executable.
            source = re.sub(r"^(\s*)[%!].*", r"\1pass", "".join(cell["source"]), flags=re.M)
            cells.append((index, ast.parse(source, filename=f"{notebook}:cell {index}")))
    imports = {}
    workers = []
    for _, cell in cells:
        for node in ast.walk(cell):
            if isinstance(node, ast.ImportFrom) and node.module in FACTORY_MODULES:
                for alias in node.names:
                    if alias.name.startswith("create_") and "dataloader" in alias.name:
                        imports[alias.asname or alias.name] = (node.module, alias.name)
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "NUM_WORKERS"
                for target in node.targets
            ):
                workers.append(node.value)
    calls = [
        (index, node)
        for index, cell in cells
        for node in ast.walk(cell)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in imports
    ]
    return workers, imports, calls


class NotebookWorkerConfigurationTest(unittest.TestCase):
    def test_every_notebook_factory_uses_its_worker_setting(self):
        for notebook in sorted(ROOT.rglob("*.ipynb")):
            if ".ipynb_checkpoints" in notebook.parts:
                continue
            with self.subTest(notebook=notebook.name):
                workers, _, calls = notebook_worker_config(notebook)
                if workers or calls:
                    self.assertEqual(len(workers), 1, "Expected one NUM_WORKERS setting")
                    self.assertTrue(calls, "Defined NUM_WORKERS without any factory calls")
                for index, call in calls:
                    with self.subTest(cell=index, factory=call.func.id, line=call.lineno):
                        worker_args = [kw.value for kw in call.keywords if kw.arg == "num_workers"]
                        self.assertEqual(len(worker_args), 1, "Missing num_workers argument")
                        self.assertIsInstance(worker_args[0], ast.Name)
                        self.assertEqual(worker_args[0].id, "NUM_WORKERS")

    def test_real_factories_build_loaders_with_notebook_worker_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "test"):
                folder = root / split / "example"
                folder.mkdir(parents=True)
                Image.new("RGB", (8, 8)).save(folder / "sample.png")
                with wave.open(str(folder / "sample.wav"), "wb") as track:
                    track.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                    track.writeframes(b"\x00\x00" * 32)

            scores = pd.DataFrame({"image_path": ["train/example/sample.png"], "score": [0.5]})
            to_tensor = ToTensor()
            for notebook in sorted(ROOT.glob("*.ipynb")):
                workers, imports, calls = notebook_worker_config(notebook)
                if not calls:
                    continue
                env = {
                    "os": SimpleNamespace(cpu_count=lambda: 16),
                    "TRAIN_DIR": root / "train", "TEST_DIR": root / "test",
                    "TARGET_DIR": root, "BATCH_SIZE": 1, "IMG_SIZE": 224, "SEED": 42,
                    "train_data": scores, "test_data": scores,
                    "get_transform_train": None, "get_transform_test": None,
                }
                env.update(dict.fromkeys((
                    "transform_train_std", "transform_train_tch", "transform_test_std",
                    "transform_test_tch", "train_transforms", "test_transforms",
                ), to_tensor))
                for alias, (module, factory) in imports.items():
                    env[alias] = getattr(importlib.import_module(module), factory)
                # Execute only each loader call, not the surrounding notebook cells.
                default = eval(compile(ast.Expression(workers[0]), str(notebook), "eval"), env)
                self.assertEqual(default, 0 if notebook.stem == "image_regression" else 4)
                for index, call in calls:
                    code = compile(ast.Expression(call), str(notebook), "eval")
                    for count in (default, 4 if default == 0 else 0):
                        with self.subTest(notebook=notebook.name, cell=index, workers=count):
                            env["NUM_WORKERS"] = count
                            train, heldout, *_ = eval(code, env)
                            self.assertIsInstance(train, DataLoader)
                            self.assertIsInstance(heldout, DataLoader)
                            self.assertEqual((train.num_workers, heldout.num_workers), (count, count))
