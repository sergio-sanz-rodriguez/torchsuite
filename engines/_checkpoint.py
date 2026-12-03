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


def restore_training_checkpoint(engine):
    """Load exactly the requested file or start a new run at an unused path."""
    if getattr(engine, "_failed_checkpoint_restore", False):
        raise ValueError("A previous checkpoint restoration failed; create a fresh engine before retrying.")
    if not engine.resume:
        return 0, ""

    path = Path(engine.checkpoint_path)
    try:
        # lstat detects a broken symlink rather than starting a fresh run.
        try:
            path.lstat()
        except FileNotFoundError:
            return 0, ""
        engine.info(f"Loading checkpoint: {path}")
        epoch, message, matched = engine._load_checkpoint()
        if not matched:
            raise ValueError("the checkpoint is missing or is not a regular file")
        return epoch, message
    except Exception as exc:
        # A custom load_state_dict hook can fail after modifying model state.
        # Reject reuse of the engine rather than train with mixed state.
        engine._failed_checkpoint_restore = True
        raise ValueError(f"Could not resume checkpoint '{path}': {type(exc).__name__}: {exc}") from exc


def _type_identity(value):
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _scheduler_identity(scheduler):
    if scheduler is None:
        return None
    return {
        "type": _type_identity(scheduler),
        "children": [_scheduler_identity(child) for child in getattr(scheduler, "_schedulers", ())],
    }


def checkpoint_resume_metadata(engine, engine_kind):
    """Record identities as strings, not instructions to import objects."""
    names = {id(parameter): f"model.{name}" for name, parameter in engine.model.named_parameters()}
    teacher = getattr(engine, "model_teacher", None)
    if teacher is not None:
        for name, parameter in teacher.named_parameters():
            names.setdefault(id(parameter), f"teacher.{name}")
    groups = [[names.get(id(parameter)) for parameter in group["params"]]
              for group in engine.optimizer.param_groups]
    return {
        "version": 1,
        "engine": engine_kind,
        "optimizer": _type_identity(engine.optimizer),
        "optimizer_parameters": groups,
        "scheduler": _scheduler_identity(engine.scheduler),
        "validation": engine.apply_validation,
    }


def _validate_model_shape(label, model, state):
    from collections.abc import Mapping

    expected = model.state_dict()
    if not isinstance(state, Mapping) or expected.keys() != state.keys():
        raise ValueError(f"{label} state keys do not match the current model")
    for key, tensor in expected.items():
        saved = state[key]
        if isinstance(tensor, torch.Tensor) and not torch.nn.parameter.is_lazy(tensor) and (
            not isinstance(saved, torch.Tensor) or saved.shape != tensor.shape
        ):
            raise ValueError(f"{label} state shape mismatch for {key!r}")


def _validate_scheduler_state(expected, saved):
    if not isinstance(saved, dict) or set(expected) != set(saved):
        raise ValueError("saved scheduler state does not match the current scheduler")
    if "_schedulers" in expected:
        children = saved["_schedulers"]
        if not isinstance(children, (list, tuple)) or len(children) != len(expected["_schedulers"]):
            raise ValueError("saved scheduler children do not match the current scheduler")
        for current, previous in zip(expected["_schedulers"], children):
            _validate_scheduler_state(current, previous)


def validate_resume_payload(engine, checkpoint, engine_kind):
    """Reject detectable incompatible state before loading into live objects."""
    from pathlib import PureWindowsPath

    if not isinstance(checkpoint, dict):
        raise ValueError("expected a training checkpoint mapping")
    saved_path = checkpoint.get("checkpoint_path")
    # PureWindowsPath understands both separators, including migrated files.
    if not isinstance(saved_path, str) or PureWindowsPath(saved_path).name != Path(engine.checkpoint_path).name:
        raise ValueError("saved checkpoint filename does not match the requested run")
    state = checkpoint.get("engine_state")
    if not isinstance(state, dict) or state.get("model_name") != engine.model_name:
        raise ValueError("saved model name does not match the requested run")
    epoch, total = checkpoint.get("next_epoch"), state.get("num_epochs")
    if type(epoch) is not int or type(total) is not int or not 1 <= epoch <= total:
        raise ValueError("saved next_epoch is outside the saved training schedule")
    history = state.get("results")
    epochs = history.get("epoch") if isinstance(history, dict) else None
    if (not isinstance(epochs, list) or len(epochs) != epoch
            or any(type(value) is not int or value != i for i, value in enumerate(epochs, 1))):
        raise ValueError("saved epoch history does not agree with next_epoch")
    for key in ("lr", "train_total_loss" if engine_kind == "obj_detection" else "train_loss"):
        if not isinstance(history.get(key), list) or len(history[key]) != epoch:
            raise ValueError(f"saved metric history has an invalid {key!r} series")

    metadata = checkpoint.get("resume_metadata")
    if "resume_metadata" in checkpoint:
        if not isinstance(metadata, dict) or metadata.get("version") != 1:
            raise ValueError("unsupported training checkpoint metadata version")
        expected = checkpoint_resume_metadata(engine, engine_kind)
        for key in ("engine", "optimizer", "optimizer_parameters", "scheduler", "validation"):
            if metadata.get(key) != expected[key]:
                raise ValueError(f"saved {key} does not match the current training configuration")

    _validate_model_shape("model", engine.model, checkpoint.get("model_state"))
    if engine_kind in {"classification", "regression"}:
        if type(checkpoint.get("use_distillation")) is not bool or checkpoint["use_distillation"] != engine.use_distillation:
            raise ValueError("saved distillation mode does not match the current engine")
        if engine.use_distillation:
            if engine.model_teacher is None:
                raise ValueError("the checkpoint requires a teacher model")
            _validate_model_shape("teacher", engine.model_teacher, checkpoint.get("model_tch_state"))

    saved_optimizer = checkpoint.get("optimizer_state")
    if not isinstance(saved_optimizer, dict) or not isinstance(saved_optimizer.get("state"), dict):
        raise ValueError("saved optimizer state is invalid")
    groups = saved_optimizer.get("param_groups")
    live_groups = engine.optimizer.state_dict()["param_groups"]
    if not isinstance(groups, list) or len(groups) != len(live_groups):
        raise ValueError("saved optimizer parameter group count does not match")
    for current, saved in zip(live_groups, groups):
        if (not isinstance(saved, dict) or not isinstance(saved.get("params"), list)
                or len(current["params"]) != len(saved["params"])):
            raise ValueError("saved optimizer parameter group size does not match")
    scheduler_state = checkpoint.get("scheduler_state")
    if engine.scheduler is None:
        if scheduler_state is not None:
            raise ValueError("the checkpoint requires a scheduler")
    else:
        _validate_scheduler_state(engine.scheduler.state_dict(), scheduler_state)
