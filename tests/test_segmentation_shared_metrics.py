"""Parity checks for shared Dice/IoU arithmetic and segmentation engine integration."""

from collections import defaultdict
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from engines.common import Common
from engines.segmentation import SegmentationEngine


def reference_mask_similarity(target, predictions, metric, classes, from_logits, eps, reduction):
    """Keep the original single-metric formula independent of the shared helpers."""
    if target.ndim != 4:
        target = target.unsqueeze(0)
    if predictions.ndim != 4:
        predictions = predictions.unsqueeze(0)
    target = target.float()
    if from_logits:
        predictions = predictions.sigmoid() if classes == 1 else predictions.softmax(dim=1)
    if classes != 1:
        predictions = F.one_hot(predictions.argmax(dim=1), classes).permute(0, 3, 1, 2).float()
    intersection = (target * predictions).sum(dim=(2, 3))
    total = target.sum(dim=(2, 3)) + predictions.sum(dim=(2, 3))
    if metric == 'dice':
        score = (2. * intersection + eps) / (total + eps)
    else:
        score = (intersection + eps) / (total - intersection + eps)
    score = score.clamp(0, 1)
    if reduction == 'mean':
        return score.mean().item()
    if reduction == 'sum':
        return score.sum().item()
    return score.cpu()


class SegmentationSharedMetricTests(unittest.TestCase):
    def assert_score_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            self.assertEqual(actual, expected)

    def test_public_and_fused_results_match_historical_formulas(self):
        generator = torch.Generator().manual_seed(17)
        cases = []
        for classes in (1, 4):
            predictions = torch.randn(2, classes, 5, 7, generator=generator)
            target = torch.rand(2, classes, 5, 7, generator=generator)
            target[:, -1] = 0  # An absent mask class.
            hard_target = (
                target.gt(.5) if classes == 1 else
                F.one_hot(target.argmax(dim=1), classes).permute(0, 3, 1, 2).bool()
            )
            cases.extend([
                (classes, hard_target, predictions, True),
                (classes, target, predictions, True),
                (classes, target[0], predictions[0].sigmoid(), False),  # Unbatched probabilities.
                (classes, torch.zeros_like(target), torch.zeros_like(predictions), False),
            ])
        # Near-tied FP16 logits can become tied after softmax.
        logits = torch.tensor([0., .0001, -3., -3.], dtype=torch.float16).reshape(1, 4, 1, 1)
        cases.append((4, torch.tensor([1, 0, 0, 0]).reshape(1, 4, 1, 1), logits, True))
        for classes, target, predictions, from_logits in cases:
            helper = Common(log_verbose=False)
            helper.num_classes = classes
            for reduction in ('mean', 'sum', 'none'):
                with self.subTest(classes=classes, reduction=reduction, from_logits=from_logits):
                    options = dict(num_classes=classes, from_logits=from_logits, eps=1e-4, reduction=reduction)
                    fused = helper._mask_similarity_pair(target, predictions, **options)
                    for metric, actual in zip(('dice', 'iou'), fused):
                        expected = reference_mask_similarity(
                            target, predictions, metric, classes, from_logits, 1e-4, reduction
                        )
                        self.assert_score_equal(actual, expected)
                        self.assert_score_equal(
                            helper.calculate_mask_similarity(target, predictions, metric=metric, **options),
                            expected,
                        )

    def test_pair_computes_activation_once_and_does_not_keep_a_graph(self):
        helper = Common(log_verbose=False)
        helper.num_classes = 1
        predictions = torch.randn(2, 1, 3, 5, requires_grad=True)
        target = torch.ones_like(predictions)
        with patch("torch.sigmoid", wraps=torch.sigmoid) as sigmoid:
            dice, iou = helper._mask_similarity_pair(target, predictions, 1, reduction='none')
        self.assertEqual(sigmoid.call_count, 1)
        for score in (dice, iou):
            self.assertFalse(score.requires_grad)
            self.assertIsNone(score.grad_fn)
        # The public unreduced single-metric method remains differentiable.
        legacy = helper.calculate_mask_similarity(target, predictions, num_classes=1, reduction='none')
        self.assertTrue(legacy.requires_grad)

    def test_separate_warnings_and_clamping_remain(self):
        helper = Common(log_verbose=False)
        helper.num_classes = 1
        target = torch.full((1, 1, 2, 2), 2.)
        predictions = target.clone()
        with patch.object(helper, 'warning') as warning:
            self.assertEqual(helper._mask_similarity_pair(target, predictions, 1, from_logits=False), (1., 1.))
        # IoU has a different denominator and each metric keeps its own warning.
        self.assertEqual(
            [call.args[0] for call in warning.call_args_list],
            [
                "Mask similarity: dice coefficient out of range for class.",
                "Mask similarity: iou coefficient out of range for class.",
            ],
        )

    def test_train_and_validation_match_separate_calls_and_optimizer_updates(self):
        class SeparateMetrics(SegmentationEngine):
            def calculate_mask_similarity(self, target, predictions, metric, num_classes):
                self.metric_calls.append(metric)
                return reference_mask_similarity(target, predictions, metric, num_classes, True, 1e-6, 'mean')

        generator = torch.Generator().manual_seed(23)
        inputs = torch.randn(5, 1, 3, 5, generator=generator)
        labels = (inputs > 0).float()
        # The middle batch is skipped; legacy validation metrics still divide by total batches.
        inputs[2] = float('nan')
        loader = DataLoader(TensorDataset(inputs, labels), batch_size=2)
        results = []
        for engine_class in (SeparateMetrics, SegmentationEngine):
            model = nn.Conv2d(1, 1, kernel_size=1)
            with torch.no_grad():
                model.weight.fill_(.25)
                model.bias.fill_(.05)
            optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.8)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max')
            engine = engine_class(
                model=model, optimizer=optimizer, loss_fn=nn.BCEWithLogitsLoss(),
                scheduler=scheduler, device='cpu', log_verbose=False,
            )
            engine.num_classes = 1
            engine.amp = engine.debug_mode = engine.enable_clipping = False
            engine.apply_validation = True
            engine.accumulation_steps = 2
            engine.results = defaultdict(list)
            engine.metric_calls = []
            engine.dataloaders = {'test': loader}
            engine._switch_dataloaders = lambda epoch: loader
            engine._progress_bar = lambda **kwargs: enumerate(kwargs['dataloader'])
            with patch.object(engine, '_mask_similarity_pair', wraps=engine._mask_similarity_pair) as pair:
                engine._train_step()
                engine._test_step()
            if isinstance(engine, SeparateMetrics):
                self.assertEqual(engine.metric_calls, ['dice', 'iou'] * 4)
                pair.assert_not_called()
            else:
                self.assertEqual(pair.call_count, 4)
            results.append((
                {key: value for key, value in engine.results.items() if not key.endswith('[s]')},
                scheduler.state_dict(),
                model.state_dict(),
                optimizer.state_dict(),
            ))
        self.assertEqual(results[0][:2], results[1][:2])
        torch.testing.assert_close(results[0][2:], results[1][2:], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
