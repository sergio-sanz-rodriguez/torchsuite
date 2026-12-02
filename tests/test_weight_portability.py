"""Verify CPU loading of model weights regardless of the saved device tag."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from engines.common import Common
from utils.common_utils import load_model


class WeightPortabilityTests(unittest.TestCase):
    def test_weights_tagged_for_cuda_load_into_cpu_models(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "weights.pt"
            source = torch.nn.Linear(2, 1)
            # Save actual CPU tensors with a CUDA location tag. No GPU or
            # CUDA runtime is needed to test remapping at load time.
            with patch("torch.serialization.location_tag", return_value="cuda:0"):
                torch.save(source.state_dict(), path)
            with patch("torch.cuda.is_available", return_value=False):
                self._assert_both_loads(source, path)

    def test_ordinary_cpu_weights_still_load(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "weights.pt"
            source = torch.nn.Linear(2, 1)
            torch.save(source.state_dict(), path)
            self._assert_both_loads(source, path)

    def _assert_both_loads(self, source, path):
        for loader in (Common().load_model, load_model):
            with self.subTest(loader=loader.__qualname__):
                target = torch.nn.Linear(2, 1)
                self.assertIs(loader(target, str(path.parent), path.name), target)
                torch.testing.assert_close(target.state_dict(), source.state_dict())
                self.assertEqual(target.weight.device.type, "cpu")
