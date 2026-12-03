"""Internal helpers for compressed training checkpoints."""

import gzip
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def save_checkpoint_atomic(checkpoint, checkpoint_path):
    """Write a complete gzip checkpoint before replacing the previous file."""
    destination = Path(checkpoint_path)

    # A unique sibling stays on the same filesystem as the destination.
    temporary = NamedTemporaryFile(
        mode="wb", prefix=f".{destination.name}.", suffix=".tmp",
        dir=destination.parent, delete=False,
    )
    try:
        with temporary:
            with gzip.GzipFile(filename="", fileobj=temporary, mode="wb") as stream:
                torch.save(checkpoint, stream)
            temporary.flush()
            os.fsync(temporary.fileno())
        # One replace leaves the previous checkpoint accessible if it fails.
        os.replace(temporary.name, destination)
    except BaseException:
        # Cleanup is best effort: a second filesystem error must not hide the
        # original write/replace failure. Successful replacement already moved
        # the temporary file, so no cleanup is needed on the success path.
        try:
            Path(temporary.name).unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_resume_checkpoint(checkpoint_path, device, *, allow_losses, allow_regression_arrays=False):
    """Read known legacy training payloads without falling back to unrestricted pickle."""
    # The checkpoint historically stored complete criteria. Keep the compatibility
    # list static and scoped to this read, never to classes named by the file.
    from torch import nn
    from . import loss_functions

    supported = [set, Path, type(Path())]
    if allow_losses:
        supported += [
            nn.CrossEntropyLoss, nn.NLLLoss, nn.BCELoss, nn.BCEWithLogitsLoss,
            nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss, nn.KLDivLoss,
            loss_functions.CrossEntropyPAUCLoss, loss_functions.CrossEntropyFPRLoss,
            loss_functions.DistillationLoss, loss_functions.DistillationLossForDeiT,
            loss_functions.DiceLoss, loss_functions.DiceCrossEntropyLoss,
            loss_functions.FocalLoss,
        ]
    if allow_regression_arrays:
        # Legacy regression checkpoints include numeric prediction/target arrays
        # and NumPy scalar correlations, not just model and optimizer tensors.
        import numpy as np
        from numpy._core import multiarray

        supported += [np.ndarray, np.dtype, multiarray._reconstruct, multiarray.scalar]
        supported += [type(np.dtype(kind)) for kind in ("float32", "float64", "int32", "int64")]
    with torch.serialization.safe_globals(supported):
        with gzip.open(checkpoint_path, "rb") as stream:
            # All TorchSuite writers use torch.save's ZIP format, even inside
            # gzip. Do not send older tar/raw pickle formats to torch.load.
            if stream.peek(4)[:4] != b"PK\x03\x04":
                raise ValueError("not a ZIP-format TorchSuite training checkpoint")
            return torch.load(stream, map_location=device, weights_only=True)


def restore_training_checkpoint(engine, requested_model_name):
    """Resume one selected file and retain any failure as an exception cause."""
    if not engine.resume:
        return 0, ""

    path = Path(engine.checkpoint_path)
    try:
        # Prefer the requested/default destination, even when outside cwd.
        # Preserve unnamed legacy discovery, but never try a second candidate
        # after a load may already have modified model or optimizer state.
        if not path.exists():
            if requested_model_name is not None:
                return 0, ""
            candidates = Path(".").rglob(f"{engine.checkpoint_path_prefix}*.gz")
            path = max(candidates, key=lambda p: (p.stat().st_mtime_ns, str(p)), default=None)
            if path is None:
                return 0, ""

        engine.checkpoint_path = str(path)
        engine.info(f"Loading checkpoint: {path}")
        epoch, message, matched = engine._load_checkpoint()
        if not matched:
            raise ValueError("the file is missing, is not a regular file, or has a different saved model name")
        return epoch, message
    except Exception as exc:
        raise ValueError(f"Could not resume checkpoint '{path}': {type(exc).__name__}: {exc}") from exc
