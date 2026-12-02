"""CPU checks for stable class IDs across directory-based train/test splits."""

import tempfile
import unittest
import wave
from pathlib import Path

import torchaudio
from PIL import Image
from torchvision.transforms import ToTensor

from dataloaders.audio_dataloaders import create_dataloaders_spectrogram, create_dataloaders_waveform
from dataloaders.image_dataloaders import (
    create_classification_dataloaders,
    create_classification_dataloaders_swin,
    create_classification_dataloaders_vit,
    create_classification_dataloaders_with_resampling,
    create_distillation_dataloaders,
)


class ClassificationSplitLabelsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.train = Path(directory.name) / "train"
        self.test = Path(directory.name) / "test"
        self.to_tensor = ToTensor()
        self.loader_kwargs = dict(batch_size=2, num_workers=0)

    @staticmethod
    def write_image(root, class_name):
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8)).save(class_dir / "sample.png")

    @staticmethod
    def write_audio(root, class_name):
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        with wave.open(str(class_dir / "sample.wav"), "wb") as track:
            track.setnchannels(1)
            track.setsampwidth(2)
            track.setframerate(8_000)
            track.writeframes(b"\x00\x00" * 64)

    def image_split(self, test_classes=("dog",)):
        for name in ("cat", "dog"):
            self.write_image(self.train, name)
        for name in test_classes:
            self.write_image(self.test, name)

    def audio_split(self, test_classes=("dog",)):
        for name in ("cat", "dog"):
            self.write_audio(self.train, name)
        for name in test_classes:
            self.write_audio(self.test, name)

    def image_loaders(self, factory=create_classification_dataloaders, **kwargs):
        return factory(self.train, self.test, self.to_tensor, self.to_tensor, **self.loader_kwargs, **kwargs)

    def assert_image_metadata(self, dataset, targets):
        self.assertEqual(dataset.classes, ["cat", "dog"])
        self.assertEqual(dataset.class_to_idx, {"cat": 0, "dog": 1})
        self.assertEqual(dataset.targets, targets)
        self.assertEqual([label for _, label in dataset.samples], targets)
        self.assertIs(dataset.imgs, dataset.samples)

    @staticmethod
    def collected_labels(loader):
        return [label for batch in loader for label in batch[-1].tolist()]

    def test_classifier_remaps_holdout_labels_and_metadata(self):
        self.image_split()
        train, test, class_names = self.image_loaders()
        self.assertEqual(class_names, ["cat", "dog"])
        self.assert_image_metadata(train.dataset, [0, 1])
        self.assert_image_metadata(test.dataset, [1])
        self.assertEqual(self.collected_labels(test), [1])

    def test_matching_class_folders_keep_original_ids(self):
        self.image_split(test_classes=("cat", "dog"))
        _, test, class_names = self.image_loaders()
        self.assertEqual(class_names, ["cat", "dog"])
        self.assertEqual(self.collected_labels(test), [0, 1])

    def test_unbalanced_multiclass_holdout_keeps_noncontiguous_ids(self):
        self.image_split(test_classes=("cat", "zebra"))
        self.write_image(self.train, "zebra")
        _, test, class_names = self.image_loaders()
        self.assertEqual(class_names, ["cat", "dog", "zebra"])
        self.assertEqual(self.collected_labels(test), [0, 2])

    def test_classifier_holds_ids_when_images_are_resampled(self):
        self.image_split()
        _, test, _ = self.image_loaders(num_test_samples=3)
        self.assertEqual(self.collected_labels(test), [1, 1, 1])
        self.assert_image_metadata(test.dataset.dataset, [1])

    def test_distillation_keeps_the_same_id_for_both_views(self):
        self.image_split()
        _, test, class_names = create_distillation_dataloaders(
            self.train, self.test, *(self.to_tensor,) * 4, num_test_samples=2, **self.loader_kwargs
        )
        self.assertEqual(class_names, ["cat", "dog"])
        student, teacher, labels = next(iter(test))
        self.assertEqual(student.shape, teacher.shape)
        self.assertEqual(labels.tolist(), [1, 1])
        self.assert_image_metadata(test.dataset.image_folder.dataset, [1])

    def test_vit_and_swin_inherit_training_mapping(self):
        self.image_split()
        for factory, model in (
            (create_classification_dataloaders_vit, "vit_b_16_224"),
            (create_classification_dataloaders_swin, "swin_t_224"),
        ):
            with self.subTest(model=model):
                _, test, _ = factory(
                    model=model, train_dir=self.train, test_dir=self.test, aug=False, **self.loader_kwargs
                )
                self.assertEqual(self.collected_labels(test), [1])
                self.assert_image_metadata(test.dataset, [1])

    def test_binary_resampling_targets_canonical_test_label(self):
        self.image_split()
        _, test, _ = self.image_loaders(
            create_classification_dataloaders_with_resampling, test_class_1_samples=3, test_class_0_samples=0
        )
        self.assertEqual(self.collected_labels(test), [1, 1, 1])
        self.assert_image_metadata(test.dataset.dataset, [1])

    def test_binary_resampling_combination_keeps_test_ids(self):
        self.image_split()
        combined, class_names = self.image_loaders(
            create_classification_dataloaders_with_resampling, combine_train_test=True
        )
        self.assertEqual(class_names, ["cat", "dog"])
        self.assertEqual(sorted(self.collected_labels(combined)), [0, 1, 1])

    def test_binary_resampling_rejects_missing_requested_class(self):
        self.image_split()
        with self.assertRaisesRegex(ValueError, "class 0.*no samples"):
            self.image_loaders(
                create_classification_dataloaders_with_resampling, test_class_0_samples=1
            )

    def test_binary_loader_rejects_multiclass_instead_of_dropping_examples(self):
        self.image_split()
        self.write_image(self.train, "zebra")
        with self.assertRaisesRegex(ValueError, "Binary resampling"):
            self.image_loaders(create_classification_dataloaders_with_resampling)

    def test_image_loaders_reject_unseen_holdout_classes(self):
        self.image_split(test_classes=("dog", "fox"))
        for make_loaders in (
            self.image_loaders,
            lambda: self.image_loaders(create_classification_dataloaders_with_resampling),
            lambda: create_distillation_dataloaders(
                self.train, self.test, *(self.to_tensor,) * 4, **self.loader_kwargs
            ),
        ):
            with self.subTest(factory=make_loaders), self.assertRaisesRegex(ValueError, "unseen.*fox"):
                make_loaders()

    def test_images_support_known_empty_folders_with_valid_holdout_samples(self):
        self.image_split()
        (self.test / "cat").mkdir()
        _, test, _ = self.image_loaders()
        self.assertEqual(self.collected_labels(test), [1])

    @unittest.skipUnless(torchaudio.list_audio_backends(), "Audio backend needed to read the tiny WAV fixtures")
    def test_audio_factories_preserve_training_labels_before_subsampling(self):
        self.audio_split()
        for factory in (create_dataloaders_waveform, create_dataloaders_spectrogram):
            with self.subTest(factory=factory.__name__):
                train, test, class_names = factory(
                    self.train, self.test, num_test_samples=1, **self.loader_kwargs
                )
                self.assertEqual(class_names, ["cat", "dog"])
                self.assertEqual(sorted(self.collected_labels(train)), [0, 1])
                self.assertEqual(self.collected_labels(test), [1])
                self.assertEqual(test.dataset.dataset.classes, class_names)
                self.assertEqual(test.dataset.dataset.class_to_idx, {"cat": 0, "dog": 1})
                self.assertEqual(test.dataset.dataset.labels, [1])

    def test_audio_factories_reject_unseen_holdout_classes(self):
        self.audio_split(test_classes=("dog", "fox"))
        for factory in (create_dataloaders_waveform, create_dataloaders_spectrogram):
            with self.subTest(factory=factory.__name__), self.assertRaisesRegex(ValueError, "unseen.*fox"):
                factory(self.train, self.test, **self.loader_kwargs)


if __name__ == "__main__":
    unittest.main()
