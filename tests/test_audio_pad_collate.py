"""Check that audio collation preserves values, layouts and ownership."""
import unittest

import numpy as np
import torch

from dataloaders.audio_dataloaders import pad_collate_fn


class AudioPadCollateTests(unittest.TestCase):
    def test_mono_padding_and_labels_preserve_dtype_and_order(self):
        waves = [torch.arange(5, dtype=torch.float64), torch.arange(2, dtype=torch.float64) + 10]
        actual, labels = pad_collate_fn(list(zip(waves, [3, 1])))
        expected = torch.tensor([[[0, 1, 2, 3, 4]], [[10, 11, 0, 0, 0]]], dtype=torch.float64)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(labels, torch.tensor([3, 1]), rtol=0, atol=0)

    def test_stereo_channels_first_and_time_first(self):
        first = torch.arange(10, dtype=torch.float32).reshape(2, 5)
        second = torch.arange(6, dtype=torch.float32).reshape(2, 3).T
        actual, _ = pad_collate_fn([(first, 1), (second, 0)])
        expected = torch.stack([first, torch.nn.functional.pad(second.T, (0, 2))])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_supported_non_tensor_array_is_unchanged(self):
        wave = np.arange(8, dtype=np.int16).reshape(2, 4)
        actual, _ = pad_collate_fn([(wave, 4)])
        torch.testing.assert_close(actual, torch.tensor(wave).unsqueeze(0), rtol=0, atol=0)
        actual.zero_()
        np.testing.assert_array_equal(wave, np.arange(8, dtype=np.int16).reshape(2, 4))

    def test_detach_and_padding_leave_input_unchanged(self):
        wave = torch.arange(10, dtype=torch.float32, requires_grad=True).reshape(2, 5)
        original = wave.detach().clone()
        actual, _ = pad_collate_fn([(wave, 0)])
        self.assertFalse(actual.requires_grad)
        self.assertIsNone(actual.grad_fn)
        actual.zero_()
        torch.testing.assert_close(wave, original, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
