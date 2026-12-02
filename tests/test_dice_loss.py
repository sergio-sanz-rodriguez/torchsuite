"""CPU regression tests for the public segmentation losses."""

import unittest

import torch
import torch.nn.functional as F

from engines.loss_functions import DiceCrossEntropyLoss, DiceLoss


class DiceLossTest(unittest.TestCase):
    def setUp(self):
        # Two images, three classes and an absent class in the second image.
        self.multiclass_probs = torch.tensor(
            [[[[0.6, 0.3]], [[0.3, 0.5]], [[0.1, 0.2]]],
             [[[0.2, 0.1]], [[0.3, 0.3]], [[0.5, 0.6]]]],
            dtype=torch.float64,
        )
        self.multiclass_targets = F.one_hot(
            torch.tensor([[[0, 1]], [[2, 2]]]), num_classes=3
        ).permute(0, 3, 1, 2).to(torch.uint8)
        self.binary_probs = torch.tensor([[[[0.75, 0.25]]], [[[0.5, 0.5]]]])
        self.binary_targets = torch.tensor([[[[1, 0]]], [[[0, 1]]]], dtype=torch.uint8)
        self.eps = 0.1

    def test_multiclass_soft_values_and_reductions(self):
        # Expected values from the fixture's intersection and summed mask sizes.
        expected = 1 - torch.tensor(
            [[1.2 + self.eps, 1.0 + self.eps, self.eps],
             [self.eps, self.eps, 2.2 + self.eps]],
            dtype=torch.float64,
        ) / torch.tensor(
            [[1.9 + self.eps, 1.8 + self.eps, 0.3 + self.eps],
             [0.3 + self.eps, 0.6 + self.eps, 3.1 + self.eps]],
            dtype=torch.float64,
        )
        for from_logits in (True, False):
            scores = self.multiclass_probs.log() if from_logits else self.multiclass_probs
            for reduction, expected_value in (
                (None, expected), ('none', expected),
                ('sum', expected.sum()), ('mean', expected.mean()),
            ):
                with self.subTest(from_logits=from_logits, reduction=reduction):
                    loss = DiceLoss(3, from_logits, self.eps, reduction)
                    torch.testing.assert_close(loss(self.multiclass_targets, scores), expected_value)

    def test_multiclass_has_useful_gradients(self):
        for from_logits in (True, False):
            with self.subTest(from_logits=from_logits):
                scores = self.multiclass_probs.log() if from_logits else self.multiclass_probs.clone()
                scores.requires_grad_()
                loss = DiceLoss(3, from_logits)(self.multiclass_targets, scores)
                self.assertTrue(loss.requires_grad)
                loss.backward()
                self.assertTrue(torch.isfinite(scores.grad).all())
                # The first pixel belongs to class 0. Descent should raise its score
                # and lower the competing class 1 score despite an unchanged argmax.
                self.assertLess(scores.grad[0, 0, 0, 0].item(), 0)
                self.assertGreater(scores.grad[0, 1, 0, 0].item(), 0)

    def test_multiclass_low_precision_uses_fp32_reductions(self):
        # A class contributes more than the maximum FP16 sum on a larger mask.
        height, width = 256, 512
        count = height * width
        probs = torch.tensor([0.75, 0.25])
        targets = torch.zeros((1, 2, height, width), dtype=torch.uint8)
        targets[:, 0] = 1
        for dtype in (torch.float16, torch.bfloat16):
            for from_logits in (True, False):
                with self.subTest(dtype=dtype, from_logits=from_logits):
                    scores = (probs.log() if from_logits else probs).to(dtype)
                    reference = scores.float().softmax(0) if from_logits else scores.float()
                    scores = scores.reshape(1, 2, 1, 1).expand_as(targets)
                    loss = DiceLoss(2, from_logits, self.eps)(targets, scores)
                    expected = 1 - (
                        (2 * reference[0] * count + self.eps) / ((1 + reference[0]) * count + self.eps)
                        + self.eps / (reference[1] * count + self.eps)
                    ) / 2
                    torch.testing.assert_close(loss, expected)

    def test_binary_values_and_reductions_are_unchanged(self):
        expected = 1 - torch.tensor([[1.5 + self.eps], [1 + self.eps]]) / (2 + self.eps)
        for from_logits in (True, False):
            scores = self.binary_probs.logit() if from_logits else self.binary_probs
            for reduction, expected_value in (
                (None, expected), ('none', expected),
                ('sum', expected.sum()), ('mean', expected.mean()),
            ):
                with self.subTest(from_logits=from_logits, reduction=reduction):
                    loss = DiceLoss(1, from_logits, self.eps, reduction)
                    torch.testing.assert_close(loss(self.binary_targets, scores), expected_value)

    def test_compound_multiclass_dice_contributes_gradient(self):
        logits = self.multiclass_probs.log().float().requires_grad_()
        # With alpha=1, CE contributes no gradient, so Dice must train on its own.
        combined = DiceCrossEntropyLoss(num_classes=3, alpha=1)(logits, self.multiclass_targets)
        grad, = torch.autograd.grad(combined, logits)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)

        # Also check that the mixed loss retains the existing class smoothing and weights.
        alpha, smoothing = 0.25, 0.2
        expected = alpha * DiceLoss(num_classes=3)(self.multiclass_targets, logits)
        expected += (1 - alpha) * F.cross_entropy(
            logits, self.multiclass_targets.float(), label_smoothing=smoothing,
        )
        actual = DiceCrossEntropyLoss(3, alpha, label_smoothing=smoothing)(
            logits, self.multiclass_targets,
        )
        torch.testing.assert_close(actual, expected)

    def test_compound_binary_expects_logits_even_with_legacy_zero_threshold(self):
        logits = self.binary_probs.logit().requires_grad_()
        alpha = 0.4
        expected = alpha * DiceLoss(1, True, self.eps)(self.binary_targets, logits)
        expected += (1 - alpha) * F.binary_cross_entropy_with_logits(
            logits, self.binary_targets.float(),
        )
        for threshold in (0.5, 0.0):
            with self.subTest(threshold=threshold):
                # Keep the original positional constructor and argument order.
                loss = DiceCrossEntropyLoss(1, alpha, threshold, self.eps)
                torch.testing.assert_close(loss(logits, self.binary_targets), expected)


if __name__ == '__main__':
    unittest.main()
