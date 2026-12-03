"""Verify opt-in cache parity, invalidation, bounds and split isolation."""

import os
from pathlib import Path
import pickle
import socket
import tempfile
import unittest
from unittest.mock import patch
import warnings
import wave

import numpy as np
import torch
import torchaudio
from torch.utils.data import DataLoader, Subset

from dataloaders.audio_dataloaders import (
    AudioDataset, AudioSpectrogramTransforms, CachedAudioSpectrogramDataset,
    create_dataloaders_spectrogram,
)


_OPTIONS = dict(
    fft_analysis_method="single", sample_rate=16000, new_sample_rate=8000,
    target_length=512, n_fft=64, n_mels=12, hop_length=16, img_size=(24, 24),
)


def _write_wav(path, variant=0):
    """Use deterministic fixture audio, independent of optional TorchAudio I/O."""
    values = np.random.default_rng(42 + variant).integers(-16000, 16000, 1024, dtype=np.int16)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(values.astype("<i2", copy=False).tobytes())


def _decode_wav(path):
    """Portable decode double for unit tests; a real backend is used in spawn/bench."""
    with wave.open(str(path), "rb") as stream:
        data = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        return torch.from_numpy(data.astype(np.float32)).unsqueeze(0) / 32768, stream.getframerate()


class ValidationSpectrogramCacheTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for directory in ("train/a", "train/b", "test/b"):
            target = self.root / directory
            target.mkdir(parents=True)
            _write_wav(target / "one.wav")
            _write_wav(target / "two.wav", 1)

    @property
    def _base(self):
        return AudioDataset(self.root / "test")

    def test_exact_parity_ownership_and_label_lookup(self):
        base = self._base
        cached = CachedAudioSpectrogramDataset(Subset(base, [1, 0]), max_cache_bytes=100000, **_OPTIONS)
        plain = AudioDataset(self.root / "test", AudioSpectrogramTransforms(augmentation=False, **_OPTIONS))
        with patch("dataloaders.audio_dataloaders.load_audio", wraps=_decode_wav) as decode:
            expected, label = plain[1]
            first, target = cached[0]
            self.assertEqual(label, target)
            self.assertIs(type(first), type(expected))
            torch.testing.assert_close(first, expected, rtol=0, atol=0)
            first.zero_()
            hit, hit_label = cached[0]
            self.assertIs(type(hit), type(expected))
            torch.testing.assert_close(hit, expected, rtol=0, atol=0)
            self.assertEqual(hit_label, label)
            hit.zero_()
            base.labels[1] = 9  # Labels are not part of the tensor cache.
            new, target = cached[0]
            self.assertEqual(target, 9)
            self.assertIs(type(new), type(expected))
            torch.testing.assert_close(new, expected, rtol=0, atol=0)
            self.assertEqual(decode.call_count, 2)

    def test_same_size_replacement_and_option_changes(self):
        base = self._base
        cached = CachedAudioSpectrogramDataset(base, max_cache_bytes=100000, **_OPTIONS)
        source = Path(base.files[0])
        times = source.stat()
        with patch("dataloaders.audio_dataloaders.load_audio", wraps=_decode_wav) as decode:
            first, _ = cached[0]
            replacement = source.with_suffix(".tmp")
            _write_wav(replacement, 4)
            self.assertEqual(times.st_size, replacement.stat().st_size)
            replacement.replace(source)
            os.utime(source, ns=(times.st_atime_ns, times.st_mtime_ns))
            after, _ = cached[0]
            self.assertFalse(torch.equal(first, after))
            other = CachedAudioSpectrogramDataset(
                base, max_cache_bytes=100000, **{**_OPTIONS, "img_size": (32, 32)}
            )
            resized, _ = other[0]
            self.assertEqual(resized.shape[-2:], (32, 32))
            self.assertEqual(decode.call_count, 3)

    def test_lru_budget_and_oversized_items(self):
        one_tensor = 3 * 24 * 24 * 4
        with patch("dataloaders.audio_dataloaders.load_audio", wraps=_decode_wav) as decode:
            cached = CachedAudioSpectrogramDataset(self._base, max_cache_bytes=one_tensor, **_OPTIONS)
            for index in (0, 0, 1, 0):
                cached[index]
                self.assertEqual(cached.cached_bytes, one_tensor)
            self.assertEqual(decode.call_count, 3)
            tiny = CachedAudioSpectrogramDataset(self._base, max_cache_bytes=one_tensor - 1, **_OPTIONS)
            tiny[0]
            tiny[0]
            self.assertEqual(tiny.cached_bytes, 0)
            self.assertEqual(decode.call_count, 5)

    def test_factory_reuses_remapped_test_ids_and_leaves_training_stochastic(self):
        train_transform = AudioSpectrogramTransforms(augmentation=True, **_OPTIONS)
        _, plain, expected_classes = create_dataloaders_spectrogram(
            self.root / "train", self.root / "test", test_transform=AudioSpectrogramTransforms(
                augmentation=False, **_OPTIONS
            ), num_test_samples=1, batch_size=1, num_workers=0,
        )
        train, cached, actual_classes = create_dataloaders_spectrogram(
            self.root / "train", self.root / "test", train_transform=train_transform,
            test_spectrogram_cache_bytes=100000, test_spectrogram_options=_OPTIONS,
            num_test_samples=1, batch_size=1, num_workers=0,
        )
        with patch("dataloaders.audio_dataloaders.load_audio", side_effect=_decode_wav):
            expected, labels = next(iter(plain))
            new, targets = next(iter(cached))
            torch.testing.assert_close(new, expected, rtol=0, atol=0)
            torch.testing.assert_close(targets, labels, rtol=0, atol=0)
            self.assertEqual(targets.tolist(), [1])
            self.assertEqual(expected_classes, actual_classes)
            with torch.random.fork_rng():
                torch.manual_seed(7)
                first, _ = train.dataset[0]
                second, _ = train.dataset[0]
                self.assertFalse(torch.equal(first, second))
        self.assertIs(train.dataset.transform, train_transform)

    def test_capacity_advice_is_nonfatal_and_uses_selected_count_without_decode(self):
        cache_limit = 3 * 24 * 24 * 4
        args = (self.root / "train", self.root / "test")
        options = dict(test_spectrogram_cache_bytes=cache_limit, test_spectrogram_options=_OPTIONS)
        category = "dataloaders.audio_dataloaders"
        with patch(f"{category}.load_audio") as decode, warnings.catch_warnings():
            warnings.simplefilter("error")
            with self.assertLogs(category, level="WARNING") as advisory:
                _, loader, _ = create_dataloaders_spectrogram(*args, num_workers=0, **options)
            self.assertEqual(len(advisory.output), 1)
            self.assertIn("6,912 bytes configured per loader process", advisory.output[0])
            self.assertIn("13,824 bytes needed by one loader process", advisory.output[0])
            self.assertIn("2 validation samples; 13,824 bytes total", advisory.output[0])
            self.assertEqual(len(loader.dataset), 2)
            for selected in (0, 1):
                with self.subTest(selected=selected), self.assertNoLogs(category, level="WARNING"):
                    _, loader, _ = create_dataloaders_spectrogram(
                        *args, num_workers=0, num_test_samples=selected, **options,
                    )
                    self.assertEqual(len(loader.dataset), selected)
            decode.assert_not_called()

    def test_capacity_advice_accounts_for_whole_batches_and_uneven_last_batch(self):
        for i in range(8):
            _write_wav(self.root / "test/b" / f"additional-{i}.wav", variant=i)
        args = (self.root / "train", self.root / "test")
        category = "dataloaders.audio_dataloaders"
        tensor_bytes = 3 * 24 * 24 * 4
        for selected, optimistic in ((10, 6), (7, 4), (2, 2)):
            with self.subTest(selected=selected):
                # 10 -> 3+3+3+1 needs 6 in the heaviest worker even with ideal
                # dispatch. 7 -> 3+3+1 needs 4. 2 is a single partial batch.
                options = dict(
                    num_test_samples=selected, num_workers=2, batch_size=3,
                    test_spectrogram_options=_OPTIONS, test_persistent_workers=True,
                )
                with self.assertLogs(category, level="WARNING") as advisory:
                    create_dataloaders_spectrogram(
                        *args, **options, test_spectrogram_cache_bytes=tensor_bytes * optimistic - 1,
                    )
                self.assertEqual(len(advisory.output), 1)
                self.assertIn(f"{tensor_bytes * optimistic:,} bytes needed by one worker", advisory.output[0])
                self.assertIn(f"{selected} validation samples; {tensor_bytes * selected:,} bytes total",
                              advisory.output[0])
                self.assertNotIn("Nonpersistent", advisory.output[0])
                with self.assertNoLogs(category, level="WARNING"):
                    create_dataloaders_spectrogram(
                        *args, **options, test_spectrogram_cache_bytes=tensor_bytes * optimistic,
                    )

    def test_capacity_advice_omits_unknown_tensor_shape_and_uncached_loader(self):
        category = "dataloaders.audio_dataloaders"
        args = (self.root / "train", self.root / "test")
        with self.assertNoLogs(category, level="WARNING"):
            create_dataloaders_spectrogram(*args, num_workers=0)
            create_dataloaders_spectrogram(
                *args, num_workers=0, test_spectrogram_cache_bytes=1,
                test_spectrogram_options={**_OPTIONS, "mean_std_norm": False},
            )
        with self.assertLogs(category, level="WARNING") as advisory:
            create_dataloaders_spectrogram(
                *args, num_workers=2, test_spectrogram_cache_bytes=1, test_spectrogram_options=_OPTIONS,
            )
        self.assertIn("Nonpersistent workers also start with an empty cache each epoch", advisory.output[0])

    def test_validation_worker_persistence_preserves_default_and_training_settings(self):
        # Construct loaders only; the worker lifecycle is a PyTorch feature and
        # can be checked here without starting workers or requiring an IPC backend.
        args = (self.root / "train", self.root / "test", None, None, None, None, 2, 2, 42)
        cache = dict(test_spectrogram_cache_bytes=100000, test_spectrogram_options=_OPTIONS)
        for settings in ({}, cache):
            with self.subTest(cache_enabled=bool(settings)):
                train, validation, classes = create_dataloaders_spectrogram(*args, **settings)
                opt_train, opt_validation, opt_classes = create_dataloaders_spectrogram(
                    *args, test_persistent_workers=True, **settings,
                )
                self.assertEqual(classes, opt_classes)
                self.assertFalse(train.persistent_workers)
                self.assertFalse(opt_train.persistent_workers)
                self.assertFalse(validation.persistent_workers)
                self.assertTrue(opt_validation.persistent_workers)
                self.assertEqual(opt_train.num_workers, 2)
                self.assertEqual(opt_validation.num_workers, 2)
                self.assertIs(type(opt_validation.dataset), type(validation.dataset))

    def test_validation_worker_persistence_requires_positive_workers(self):
        with self.assertRaisesRegex(ValueError, "test_persistent_workers=True requires num_workers > 0"):
            create_dataloaders_spectrogram(
                self.root / "train", self.root / "test", num_workers=0, test_persistent_workers=True,
            )

    def test_rejects_stochastic_or_custom_transform(self):
        with self.assertRaisesRegex(ValueError, "must not use augmentation"):
            CachedAudioSpectrogramDataset(self._base, max_cache_bytes=1000, augmentation=True, **_OPTIONS)
        base = self._base
        base.transform = lambda x: x
        with self.assertRaisesRegex(ValueError, "without a transform"):
            CachedAudioSpectrogramDataset(base, max_cache_bytes=1000, **_OPTIONS)
        with self.assertRaisesRegex(ValueError, "not test_transform"):
            create_dataloaders_spectrogram(
                self.root / "train", self.root / "test", test_transform=base.transform,
                test_spectrogram_cache_bytes=1000,
            )

    def test_worker_serialization_drops_cache_without_changing_samples(self):
        cache = CachedAudioSpectrogramDataset(self._base, max_cache_bytes=100000, **_OPTIONS)
        with patch("dataloaders.audio_dataloaders.load_audio", wraps=_decode_wav) as decode:
            expected, label = cache[0]
            self.assertGreater(cache.cached_bytes, 0)
            clone = pickle.loads(pickle.dumps(cache))  # Trusted same-process fixture.
            self.assertEqual(clone.cached_bytes, 0)
            actual, new_label = clone[0]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(new_label, label)
            self.assertEqual(decode.call_count, 2)

    @unittest.skipUnless(torchaudio.list_audio_backends(), "an installed TorchAudio WAV backend is required")
    def test_spawn_workers_read_exact_outputs_without_sharing_parent_cache(self):
        # Linux's default tensor-sharing strategy may require AF_UNIX sockets.
        if os.name == "posix" and hasattr(socket, "AF_UNIX"):
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM):
                    pass
            except PermissionError:
                self.skipTest("the sandbox does not allow local worker sharing sockets")
        cached = CachedAudioSpectrogramDataset(self._base, max_cache_bytes=100000, **_OPTIONS)
        expected = [cached[i][0] for i in range(len(cached))]
        parent_bytes = cached.cached_bytes
        loader = DataLoader(
            cached, batch_size=1, num_workers=2, multiprocessing_context="spawn", persistent_workers=True, timeout=30,
        )
        for _ in range(2):
            for (images, labels), reference in zip(loader, expected, strict=True):
                torch.testing.assert_close(images[0], reference, rtol=0, atol=0)
                self.assertEqual(labels.tolist(), [0])
        self.assertEqual(cached.cached_bytes, parent_bytes)


if __name__ == "__main__":
    unittest.main()
