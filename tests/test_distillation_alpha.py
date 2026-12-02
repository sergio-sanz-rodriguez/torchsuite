"""CPU regressions for the ordinary distillation loss's alpha schedule."""

import unittest

import torch
import torch.nn.functional as F

from engines.loss_functions import DistillationLoss


class DistillationAlphaTests(unittest.TestCase):
    def setUp(self):
        self.student = torch.tensor([[2.0, -0.5], [-0.2, 1.1]], requires_grad=True)
        self.teacher = torch.tensor([[-0.4, 1.5], [1.2, 0.1]], requires_grad=True)
        self.labels = torch.tensor([0, 1])
        self.temperature = 2.0
        self.smoothing = 0.1
        self.hard = F.cross_entropy(self.student, self.labels, label_smoothing=self.smoothing)
        self.soft = F.kl_div(
            F.log_softmax(self.student / self.temperature, dim=1),
            F.softmax(self.teacher.detach() / self.temperature, dim=1),
            reduction="batchmean",
        ) * self.temperature ** 2

    def make_loss(self, alpha):
        return DistillationLoss(alpha, self.temperature, self.smoothing)

    def test_schedules_use_current_epoch_and_hold_the_last_value(self):
        for schedule in ([0.0, 0.25, 1.0], (0.0, 0.25, 1.0)):
            loss_fn = self.make_loss(schedule)
            for epoch, alpha in ((0, 0.0), (1, 0.25), (2, 1.0), (5, 1.0)):
                with self.subTest(schedule=type(schedule).__name__, epoch=epoch):
                    actual = loss_fn(self.student, self.teacher, self.labels, epoch)
                    torch.testing.assert_close(actual, alpha * self.hard + (1 - alpha) * self.soft)

    def test_scalar_weight_preserves_values_and_student_gradients(self):
        loss_fn = self.make_loss(0.35)
        expected = 0.35 * self.hard + 0.65 * self.soft
        for epoch in (0, 8):
            with self.subTest(epoch=epoch):
                actual = loss_fn(self.student, self.teacher, self.labels, epoch)
                torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(self.student.grad).all())
        self.assertGreater(self.student.grad.abs().sum().item(), 0)
        self.assertIsNone(self.teacher.grad)

    def test_resolved_alpha_clamping_is_applied_to_the_loss(self):
        for alpha, expected in ((-0.5, self.soft), (1.5, self.hard)):
            with self.subTest(alpha=alpha):
                actual = self.make_loss(alpha)(self.student, self.teacher, self.labels, 0)
                torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
