"""Exercise sample-weighted epoch accuracy with in-memory CPU batches."""

from collections import defaultdict
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from engines.classification import ClassificationEngine


class LogitModel(nn.Linear):
    """Use fixture logits directly, with an optional DeiT-style second head."""

    def __init__(self, dual_head=False):
        super().__init__(2, 2, bias=False)
        self.dual_head = dual_head
        with torch.no_grad():
            self.weight.copy_(torch.eye(2))

    def forward(self, x):
        logits = super().forward(x)
        return (logits, logits) if self.dual_head else logits


class ClassificationAccuracyTests(unittest.TestCase):
    def make_engine(self, logits, labels, batch_size, path="regular"):
        use_distillation = path != "regular"
        model = LogitModel(dual_head=path == "deit")
        # Keep predictions constant across batches while exercising real optimizer steps.
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max")
        criterion = nn.CrossEntropyLoss()

        if use_distillation:
            def loss(student_logits, *teacher_and_labels):
                return criterion(student_logits, teacher_and_labels[-2])
            dataset = TensorDataset(logits, logits, labels)
        else:
            loss = criterion
            dataset = TensorDataset(logits, labels)

        engine = ClassificationEngine(
            model=model, model_teacher=LogitModel() if use_distillation else None,
            use_distillation=use_distillation, optimizer=optimizer, loss_fn=loss,
            scheduler=scheduler, device="cpu", log_verbose=False,
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        engine.dataloaders = {"train": loader, "test": loader}
        engine._switch_dataloaders = lambda _epoch: loader
        engine._progress_bar = lambda **kwargs: enumerate(kwargs["dataloader"])
        engine.apply_validation = True
        engine.accumulation_steps = 2
        engine.amp = False
        engine.debug_mode = False
        engine.enable_clipping = False
        engine.num_classes = 2
        engine.recall_threshold = 0.9
        engine.recall_threshold_pauc = 0.9
        engine.results = defaultdict(list)
        return engine

    def test_uneven_and_even_batches_weight_each_example_equally(self):
        # Three correct predictions, then one wrong prediction. When batched
        # 3+1, the two batch accuracies are 100% and 0%, but epoch accuracy is 75%.
        logits = torch.tensor([[2., 0.], [0., 2.], [2., 0.], [2., 0.]])
        labels = torch.tensor([0, 1, 0, 1])
        for path in ("regular", "distillation", "deit"):
            for batch_size in (2, 3):
                with self.subTest(path=path, batch_size=batch_size):
                    engine = self.make_engine(logits, labels, batch_size, path)
                    engine._train_step()
                    engine._test_step()
                    self.assertEqual(engine.results["train_acc"], [0.75])
                    self.assertEqual(engine.results["test_acc"], [0.75])
                    self.assertEqual(engine.scheduler.best, 0.75)

    def test_skipped_batches_do_not_count_as_wrong_predictions(self):
        logits = torch.tensor([[2., 0.], [0., 2.], [2., 0.], [float("nan"), 0.]])
        labels = torch.tensor([0, 1, 0, 1])
        engine = self.make_engine(logits, labels, batch_size=3)
        engine._train_step()
        engine._test_step()
        self.assertEqual(engine.results["train_acc"], [1.0])
        self.assertEqual(engine.results["test_acc"], [1.0])

    def test_validation_with_no_usable_examples_fails_explicitly(self):
        engine = self.make_engine(torch.full((2, 2), float("nan")),
                                  torch.tensor([0, 1]), batch_size=2)
        with self.assertRaisesRegex(RuntimeError, "No usable classification validation examples"):
            engine._test_step()
        self.assertNotIn("test_acc", engine.results)


if __name__ == "__main__":
    unittest.main()
