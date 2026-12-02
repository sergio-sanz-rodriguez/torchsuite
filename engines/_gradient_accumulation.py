"""Shared, private mini-batch accumulation for the supervised training engines."""

from contextlib import nullcontext

import torch


class GradientAccumulator:
    """Step on usable mini-batches and flush the final partial window."""

    def __init__(self, engine, scaler):
        self.engine = engine
        self.optimizer = engine.optimizer
        self.scaler = scaler
        self.window_size = engine.accumulation_steps
        self.parameters = [
            param for group in self.optimizer.param_groups for param in group["params"]
        ]
        self.pending = 0
        self.batches = 0
        self.optimizer.zero_grad()

    def valid_predictions(self, batch, *predictions):
        """Reject invalid outputs before a criterion can update its own state."""
        if any(p is not None and not torch.isfinite(p).all() for p in predictions):
            self.engine.warning(f"Non-finite prediction at batch {batch}. Skipping batch...")
            return False
        return True

    def backward(self, loss, batch):
        """Return False if the computed loss must not affect gradients or metrics."""
        if not torch.isfinite(loss).all():
            self.engine.warning(f"Non-finite loss at batch {batch}. Skipping batch...")
            return False

        scaled_loss = loss / self.window_size
        if self.scaler is not None:
            scaled_loss = self.scaler.scale(scaled_loss)
        with torch.autograd.detect_anomaly() if self.engine.debug_mode else nullcontext():
            scaled_loss.backward()
        self.pending += 1
        self.batches += 1
        if self.pending == self.window_size:
            self._step()
        return True

    def _step(self):
        """Normalize and clip once, immediately before the optimizer update."""
        if self.pending < self.window_size:
            # Backward used the nominal window size. Correct the tail before
            # unscaling so GradScaler can detect overflow from the correction.
            factor = self.window_size / self.pending
            for param in self.parameters:
                if param.grad is not None:
                    param.grad.mul_(factor)

        if self.scaler is not None and (self.engine.enable_clipping or self.engine.debug_mode):
            self.scaler.unscale_(self.optimizer)
        if self.engine.debug_mode:
            for name, param in self.engine.model.named_parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    self.engine.warning(f"Non-finite gradient detected in {name}")
                    break
        if self.engine.enable_clipping:
            torch.nn.utils.clip_grad_norm_(self.parameters, 1.0)

        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad()
        self.pending = 0

    def finish(self):
        """Flush a usable tail and refuse to report an entirely skipped epoch."""
        if not self.batches:
            raise RuntimeError("No usable training batches in this epoch.")
        if self.pending:
            self._step()
        return self.batches
