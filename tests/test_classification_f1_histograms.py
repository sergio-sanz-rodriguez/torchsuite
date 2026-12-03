"""Preserve F1 conventions and exact CPU outputs when counting class histograms."""

from collections import defaultdict
import math
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from engines.classification import ClassificationEngine
from engines.common import Common


AVERAGES = ("macro", "weighted", "micro")


def reference_f1(truth, pred, num_classes, average):
    """The original per-class masks and Python/float32 arithmetic."""
    truth, pred = truth.int(), pred.int()
    tps, fps, fns, f1s = [], [], [], []
    for i in range(num_classes):
        tp = ((truth == i) & (pred == i)).sum().item()
        fp = ((truth != i) & (pred == i)).sum().item()
        fn = ((truth == i) & (pred != i)).sum().item()
        tps.append(tp)
        fps.append(fp)
        fns.append(fn)
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1s.append(2 * (precision * recall) / (precision + recall) if precision + recall else 0)
    scores = torch.tensor(f1s, dtype=torch.float)
    if average == "macro":
        return scores.mean().item()
    if average == "weighted":
        counts = torch.tensor([(truth == i).sum().item() for i in range(num_classes)], dtype=torch.float)
        return (scores * (counts / counts.sum())).sum().item() if counts.sum() > 0 else 0
    tp, fp, fn = sum(tps), sum(fps), sum(fns)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return 2 * (precision * recall) / (precision + recall) if precision + recall else 0


class ClassificationF1HistogramTests(unittest.TestCase):
    def setUp(self):
        self.metrics = Common(log_verbose=False)

    def verify_scores(self, labels, predictions, classes):
        for average in AVERAGES:
            with self.subTest(classes=classes, average=average):
                want = reference_f1(labels, predictions, classes, average)
                got = self.metrics.calculate_f1_score(labels, predictions, classes, average)
                self.assertIs(type(got), type(want))
                if math.isnan(want):
                    self.assertTrue(math.isnan(got))
                else:
                    self.assertEqual(got.hex() if isinstance(got, float) else got,
                                     want.hex() if isinstance(want, float) else want)

    def test_histograms_match_reference_for_sparse_and_imbalanced_labels(self):
        generator = torch.Generator().manual_seed(850)
        for size, present, registered in ((8, 2, 2), (64, 3, 5), (1024, 17, 200), (2048, 1000, 1000)):
            labels, preds = torch.randint(present, (2, size * 2), generator=generator)
            labels[::4] = preds[::4]  # Strongly increase the first class's support.
            labels[1::4] = 0
            self.verify_scores(labels[::2], preds[::2], registered)  # Noncontiguous tensors.

    def test_out_of_range_ids_only_count_on_the_in_range_side(self):
        labels = torch.tensor([0, 1, 0, 2, -1, 2**40 + 1, 999, 999])
        predictions = torch.tensor([0, -2, 999, 0, 1, 1, 1, 999])
        self.verify_scores(labels, predictions, 3)
        # Keep the original .int() conversion for float inputs as well.
        self.verify_scores(torch.tensor([0.75, -1.2, 1.99, float("nan")]),
                           torch.tensor([0.8, 0.1, 1.2, float("inf")]), 2)

    def test_empty_absent_and_all_wrong_cases(self):
        empty = torch.empty(0)
        self.verify_scores(empty, empty, 3)
        self.verify_scores(empty, empty, 0)
        self.verify_scores(torch.zeros(5), torch.ones(5), 2)
        self.verify_scores(torch.zeros(5), torch.tensor([0, 0, 1, -1, 0]), 1)
        self.verify_scores(torch.full((5,), -1), torch.full((5,), 9), 2)
        self.verify_scores(torch.zeros(3), torch.zeros(3), 9)

    def test_near_equal_class_scores_keep_reduction_bits(self):
        labels = torch.cat((torch.zeros(10_003), torch.ones(10_005)))
        predictions = labels.clone()
        predictions[:3802] = 1
        predictions[-3803:] = 0
        self.verify_scores(labels, predictions, 2)

    def test_legacy_broadcasting_falls_back_to_native_masks(self):
        with patch.object(self.metrics, '_f1_cpu_histograms', side_effect=AssertionError):
            self.verify_scores(torch.tensor([[0], [1]]), torch.tensor([[0, 1], [1, 0]]), 2)

    def test_bad_arguments_keep_the_original_errors(self):
        with self.assertRaisesRegex(ValueError, "must be the same"):
            self.metrics.calculate_f1_score(torch.zeros(2), torch.zeros(1), 2)
        with self.assertRaisesRegex(ValueError, "Invalid value for 'average'"):
            self.metrics.calculate_f1_score(torch.zeros(2), torch.zeros(2), 2, "other")

    def test_native_training_and_validation_record_identical_macro_score(self):
        logits = torch.tensor([
            [2., .1, 0.], [.3, 1.4, 0.], [1., 1., 1.], [1.5, 0., 0.], [0., 0., 2.]
        ])
        labels = torch.tensor([0, 1, 0, 2, 2])
        expected = reference_f1(labels, logits.softmax(dim=1).argmax(dim=1), 3, "macro")
        model = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(3))
        engine = ClassificationEngine(
            model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0),
            loss_fn=nn.CrossEntropyLoss(), device="cpu", log_verbose=False,
        )
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
        engine.dataloaders = {"train": loader, "test": loader}
        engine._switch_dataloaders = lambda _epoch: loader
        engine._progress_bar = lambda **kwargs: enumerate(kwargs["dataloader"])
        engine.apply_validation = True
        engine.accumulation_steps = 2
        engine.amp = engine.debug_mode = engine.enable_clipping = False
        engine.num_classes = 3
        engine.recall_threshold = engine.recall_threshold_pauc = 0.9
        engine.results = defaultdict(list)

        with patch.object(engine, '_f1_cpu_histograms', wraps=engine._f1_cpu_histograms) as call:
            engine._train_step()
            engine._test_step()
        self.assertEqual(call.call_count, 2)
        self.assertEqual(engine.results['train_f1'], [expected])
        self.assertEqual(engine.results['test_f1'], [expected])


if __name__ == "__main__":
    unittest.main()
