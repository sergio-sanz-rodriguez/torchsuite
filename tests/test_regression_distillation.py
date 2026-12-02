"""Keep regression teachers outside autograd without changing student updates."""

from collections import defaultdict
from contextlib import nullcontext
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from engines import regression


class RegressionDistillationTests(unittest.TestCase):
    def test_train_step_updates_student_without_tracking_teacher(self):
        for amp in (False, True):
            with self.subTest(amp=amp):
                student = torch.nn.Linear(1, 1, bias=False)
                teacher = torch.nn.Linear(1, 1, bias=False)
                with torch.no_grad():
                    student.weight.fill_(0.2)
                    teacher.weight.fill_(0.7)

                # This loss will backpropagate into its teacher input unless the
                # engine treats that prediction as a fixed target.
                def distillation_loss(student_pred, teacher_pred, _label):
                    return torch.nn.functional.mse_loss(student_pred, teacher_pred)

                optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
                engine = regression.RegressionEngine(
                    student, teacher, use_distillation=True, optimizer=optimizer,
                    loss_fn=distillation_loss, log_verbose=False, device="cpu",
                )
                engine.amp = amp
                engine.accumulation_steps = 2
                engine.enable_clipping = False
                engine.debug_mode = False
                engine.results = defaultdict(list)
                x = torch.tensor([[1.0], [2.0]])
                loader = DataLoader(
                    TensorDataset(x, x, torch.tensor([0.2, 0.1])), batch_size=1
                )
                engine._switch_dataloaders = lambda _epoch: loader
                engine._progress_bar = lambda **kwargs: enumerate(kwargs["dataloader"])

                forward_modes = []
                teacher.register_forward_pre_hook(
                    lambda module, _inputs: forward_modes.append(
                        (module.training, torch.is_grad_enabled())
                    )
                )
                student_grads = []
                student.weight.register_hook(
                    lambda grad: student_grads.append(grad.detach().clone())
                )
                steps = []
                optimizer.register_step_post_hook(lambda *_: steps.append(True))

                # Exercise the AMP branch with a real CPU GradScaler. This
                # verifies gradient ownership, not GPU mixed-precision numerics.
                with patch.object(
                    regression, "GradScaler", lambda: torch.amp.GradScaler("cpu", init_scale=32)
                ), patch.object(regression, "autocast", lambda **_kwargs: nullcontext()):
                    engine._train_step()

                self.assertEqual(forward_modes, [(False, False), (False, False)])
                self.assertTrue(teacher.weight.requires_grad)
                self.assertIsNone(teacher.weight.grad)
                self.assertAlmostEqual(teacher.weight.item(), 0.7, places=6)
                self.assertEqual(len(student_grads), 2)
                self.assertTrue(all(grad.abs().item() > 0 for grad in student_grads))
                self.assertEqual(len(steps), 1)
                self.assertAlmostEqual(student.weight.item(), 0.45, places=6)


if __name__ == "__main__":
    unittest.main()
