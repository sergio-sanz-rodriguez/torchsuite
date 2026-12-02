"""CPU checks for the public native U-Net factory."""

import unittest

import torch
from torch import nn

from models.unet import UNetEnhanced, UNetVanilla, create_unet


class UNetFactoryTests(unittest.TestCase):
    def test_default_and_vanilla_names_produce_segmentation_logits(self):
        for options in ({}, {"model_type": "vanilla"}, {"model_type": "standard"}):
            with self.subTest(options=options):
                model = create_unet(in_channels=1, num_classes=3, **options).eval()
                self.assertIsInstance(model, UNetVanilla)
                with torch.inference_mode():
                    output = model(torch.randn(1, 1, 32, 32))
                self.assertEqual(tuple(output.shape), (1, 3, 32, 32))
                self.assertTrue(torch.isfinite(output).all())
                del model

    def test_enhanced_names_forward_configuration_and_predict(self):
        for name in ("enhanced", "flexible"):
            with self.subTest(model_type=name):
                model = create_unet(
                    model_type=name, in_channels=2, num_classes=4,
                    num_layers=3, batch_norm=False,
                ).eval()
                self.assertIsInstance(model, UNetEnhanced)
                self.assertFalse(any(isinstance(m, nn.BatchNorm2d) for m in model.modules()))
                with torch.inference_mode():
                    output = model(torch.randn(1, 2, 16, 16))
                self.assertEqual(tuple(output.shape), (1, 4, 16, 16))
                self.assertTrue(torch.isfinite(output).all())

    def test_unknown_model_type_lists_supported_names(self):
        with self.assertRaisesRegex(ValueError, "'enhanced', 'vanilla', or 'pretrained'"):
            create_unet(model_type="unknown")


if __name__ == "__main__":
    unittest.main()
