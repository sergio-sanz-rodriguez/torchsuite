"""CPU regressions for the detection engine's validation loss path."""

import unittest
from unittest.mock import Mock

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign

from engines.obj_detection import ObjectDetectionEngine


class LossDetector(nn.Module):
    """A tiny detector with loss-returning training branches and real BatchNorm."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.BatchNorm2d(1)
        self.loss_head = nn.Identity()

    def forward(self, images, targets):
        # Like torchvision detectors, both the model and its loss head need
        # training mode to produce a loss dictionary.
        if not self.training or not self.loss_head.training:
            raise AssertionError("Detector loss requires training mode")
        if torch.is_grad_enabled():
            raise AssertionError("Validation must not record gradients")
        self.backbone(torch.stack(images))
        target = targets[0]
        if target.get("reject"):
            raise RuntimeError("Synthetic invalid detection batch")
        return {"loss_detector": target["loss"]}


def sample(loss, **metadata):
    return torch.full((1, 2, 2), 6.0), {"loss": torch.tensor(loss), **metadata}


def collate_one(batch):
    """Keep the image and target sequences expected by the detection engine."""
    image, target = batch[0]
    return (None, None) if image is None else ([image], [target])


class DetectionValidationTest(unittest.TestCase):
    def make_engine(self, samples, model=None):
        model = LossDetector() if model is None else model
        # Mixed modes are intentional: the context must restore each flag,
        # not only the root model's mode.
        model.eval()
        model.backbone.train()
        engine = ObjectDetectionEngine(model=model, log_verbose=False, device="cpu")
        engine.apply_validation = True
        engine.amp = False
        engine.enable_clipping = True
        engine.dataloaders = {
            "test": DataLoader(samples, batch_size=1, collate_fn=collate_one),
        }
        engine._init_results({"loss_detector": 0})
        engine._progress_bar = lambda dataloader, **kwargs: enumerate(dataloader)
        engine._scheduler_step = Mock()
        return engine

    def test_validation_does_not_change_batchnorm_buffers_or_modes(self):
        engine = self.make_engine([sample(2.0)])
        modes = [module.training for module in engine.model.modules()]
        buffers = {name: buffer.clone() for name, buffer in engine.model.named_buffers()}
        engine._test_step()
        for name, buffer in engine.model.named_buffers():
            torch.testing.assert_close(buffer, buffers[name], msg=name)
        self.assertEqual([module.training for module in engine.model.modules()], modes)

    def test_average_excludes_empty_and_failed_batches(self):
        engine = self.make_engine([
            sample(2.0),
            (None, None),
            sample(0.0, reject=True),
            sample(6.0),
        ])
        engine._test_step()
        self.assertEqual(engine.results["test_loss_detector"], [4.0])
        self.assertEqual(engine.results["test_total_loss"], [4.0])
        engine._scheduler_step.assert_called_once_with(test_loss=4.0)

    def test_all_rejected_batches_cannot_record_zero_or_step_the_scheduler(self):
        engine = self.make_engine([sample(0.0, reject=True)])
        modes = [module.training for module in engine.model.modules()]
        with self.assertRaisesRegex(RuntimeError, "No valid batches"):
            engine._test_step()
        self.assertEqual(engine.results["test_total_loss"], [])
        engine._scheduler_step.assert_not_called()
        self.assertEqual([module.training for module in engine.model.modules()], modes)

    def test_nonfinite_loss_is_not_logged_as_a_score(self):
        engine = self.make_engine([sample(2.0), sample(float("nan"))])
        engine._test_step()
        self.assertEqual(engine.results["test_loss_detector"], [2.0])
        self.assertEqual(engine.results["test_total_loss"], [2.0])

    def test_torchvision_faster_rcnn_still_returns_validation_losses(self):
        # Exercise real torchvision detection branches without weights or data downloads.
        backbone = nn.Sequential(nn.Conv2d(3, 4, 3, stride=4, padding=1), nn.BatchNorm2d(4))
        backbone.out_channels = 4
        model = FasterRCNN(
            backbone,
            num_classes=2,
            min_size=32,
            max_size=32,
            rpn_anchor_generator=AnchorGenerator(((8,),), ((1.0,),)),
            box_roi_pool=MultiScaleRoIAlign(["0"], output_size=2, sampling_ratio=2),
            rpn_pre_nms_top_n_train=10,
            rpn_post_nms_top_n_train=5,
        )
        target = {"boxes": torch.tensor([[6.0, 6.0, 18.0, 18.0]]), "labels": torch.tensor([1])}
        engine = self.make_engine([(torch.ones((3, 32, 32)), target)], model=model)
        expected_losses = ("loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg")
        engine._init_results(dict.fromkeys(expected_losses, 0))
        modes = [module.training for module in model.modules()]
        count = backbone[1].num_batches_tracked.clone()
        engine._test_step()
        for key in expected_losses:
            values = engine.results[f"test_{key}"]
            self.assertEqual(len(values), 1, key)
            self.assertTrue(torch.isfinite(torch.tensor(values)).all(), key)
        torch.testing.assert_close(backbone[1].num_batches_tracked, count)
        self.assertEqual([module.training for module in model.modules()], modes)

    def test_first_sample_can_be_skipped(self):
        engine = self.make_engine([(None, None), sample(2.0)])
        engine._test_step()
        self.assertEqual(engine.results["test_total_loss"], [2.0])


if __name__ == "__main__":
    unittest.main()
