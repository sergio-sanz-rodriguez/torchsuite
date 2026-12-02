"""CPU regression tests for recall cutoffs and low-FPR ROC area."""

import unittest

import numpy as np
import torch
from sklearn.metrics import auc, roc_auc_score, roc_curve

from engines.common import Common


class RecallMetricsTest(unittest.TestCase):
    def setUp(self):
        self.metrics = Common(log_verbose=False)

    def test_highest_binary_threshold_from_class_and_instance(self):
        labels = [0, 1, 0, 1, 0]
        scores = [0.95, 0.9, 0.8, 0.7, 0.2]
        self.assertAlmostEqual(Common.calculate_threshold_at_recall(labels, scores, 0.5), 0.9)
        self.assertAlmostEqual(self.metrics.calculate_threshold_at_recall(labels, scores, 0.5), 0.9)
        self.assertAlmostEqual(self.metrics.calculate_threshold_at_recall(labels, scores, 1.0), 0.7)

    def test_binary_threshold_zero_recall_predicts_no_positives(self):
        labels = [0, 1, 1]
        scores = [0.95, 0.75, 0.7]
        self.assertEqual(Common.calculate_threshold_at_recall(labels, scores, 0.0), np.inf)

    def test_threshold_ties_preserve_recall(self):
        self.assertEqual(Common.calculate_threshold_at_recall([1, 0, 1], [0.5, 0.5, 0.5], 0.5), 0.5)

    def test_threshold_requires_positives_but_not_negatives(self):
        self.assertIsNone(Common.calculate_threshold_at_recall([0, 0], [0.4, 0.6]))
        self.assertIsNone(Common.calculate_threshold_at_recall([0, 0], [0.4, 0.6], 0.0))
        self.assertAlmostEqual(Common.calculate_threshold_at_recall([1, 1], [0.4, 0.6], 1.0), 0.4)

    def test_one_vs_rest_thresholds_include_none_for_an_absent_class(self):
        labels = torch.tensor([0, 1, 1])
        scores = torch.tensor([[0.9, 0.05, 0.05], [0.1, 0.7, 0.2], [0.3, 0.6, 0.1]])
        for calculator in (Common, self.metrics):
            thresholds = calculator.calculate_thresholds_at_recall(labels, scores, 1.0)
            np.testing.assert_allclose(thresholds[:2], [0.9, 0.6])
            self.assertIsNone(thresholds[2])

    def test_fpr_recall_endpoints_and_absent_class(self):
        labels = [torch.tensor([0, 1]), torch.tensor([0, 1])]
        scores = [
            torch.tensor([[0.8, 0.1, 0.1], [0.6, 0.35, 0.05]]),
            torch.tensor([[0.4, 0.5, 0.1], [0.2, 0.7, 0.1]]),
        ]
        self.assertEqual(self.metrics.calculate_fpr_at_recall(labels, scores, 0.0), 0.0)
        self.assertEqual(self.metrics.calculate_fpr_at_recall(labels, scores, 1.0), 0.5)

    def test_roc_metrics_are_undefined_when_no_class_has_both_outcomes(self):
        labels = torch.tensor([0, 0])
        scores = torch.tensor([[0.7, 0.3], [0.2, 0.8]])
        for recall_target in (0.0, 0.8, 1.0):
            self.assertTrue(np.isnan(self.metrics.calculate_fpr_at_recall(labels, scores, recall_target)))
            self.assertTrue(np.isnan(self.metrics.calculate_pauc_at_recall(labels, scores, recall_target)))

    def test_pauc_keeps_raw_low_fpr_area_including_endpoints(self):
        labels = np.array([0, 1, 0, 1, 0, 1])
        scores = np.array([
            [0.7, 0.3], [0.8, 0.2], [0.4, 0.6],
            [0.2, 0.8], [0.9, 0.1], [0.4, 0.6],
        ])
        self.assertEqual(self.metrics.calculate_pauc_at_recall(labels, scores, 1.0), 0.0)
        expected_full_auc = np.mean([roc_auc_score(labels == c, scores[:, c]) for c in range(2)])
        self.assertAlmostEqual(self.metrics.calculate_pauc_at_recall(labels, scores, 0.0), expected_full_auc)
        for recall_target in (0.25, 0.5, 0.8, 0.95):
            max_fpr = 1.0 - recall_target
            expected = []
            for class_idx in range(2):
                fpr, tpr, _ = roc_curve(labels == class_idx, scores[:, class_idx])
                # Independent check: the original convention is a clipped,
                # unnormalized ROC integral, not area above a TPR floor.
                tpr_at_limit = np.interp(max_fpr, fpr, tpr)
                through_limit = fpr <= max_fpr
                expected.append(auc(np.r_[fpr[through_limit], max_fpr],
                                    np.r_[tpr[through_limit], tpr_at_limit]))
            self.assertAlmostEqual(
                self.metrics.calculate_pauc_at_recall(labels, scores, recall_target, 2),
                np.mean(expected),
            )

    def test_absent_class_does_not_erase_valid_pauc(self):
        labels = [0, 1, 0, 1]
        scores = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.8, 0.1, 0.1], [0.2, 0.7, 0.1]])
        self.assertAlmostEqual(self.metrics.calculate_pauc_at_recall(labels, scores, 0.8, 3), 0.2)

    def test_invalid_recall_targets_are_rejected(self):
        labels = np.array([0, 1])
        scores = np.array([[0.9, 0.1], [0.1, 0.9]])
        for bad_target in (-0.1, 1.1, np.nan):
            with self.subTest(bad_target=bad_target):
                for fn, inputs in (
                    (self.metrics.calculate_threshold_at_recall, (labels, scores[:, 1])),
                    (self.metrics.calculate_thresholds_at_recall, (labels, scores)),
                    (self.metrics.calculate_fpr_at_recall, (labels, scores)),
                    (self.metrics.calculate_pauc_at_recall, (labels, scores)),
                ):
                    with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                        fn(*inputs, bad_target)


if __name__ == "__main__":
    unittest.main()
