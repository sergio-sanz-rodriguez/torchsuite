"""Preserve criterion winners and their model artifacts across a resume."""

import copy
import hashlib
import math
import os
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def _artifact_name(engine, epoch, mode=None):
    """Match the historical, one-based filename convention."""
    name = engine.model_name
    if mode is not None:
        name = name.replace(".", f"_{mode}.")
    return name.replace(".", f"_epoch{epoch}.")


def _artifact_path(engine, name):
    """Only track model files directly inside this run's target directory."""
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError(f"Expected a model filename in the target directory, got {name!r}.")
    return Path(engine.target_dir) / name


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _finite_metric(value):
    """Missing and nonfinite scores never count as a best."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"Invalid best-model metric: {value!r}.")
    return float(value) if math.isfinite(value) else None


def _improved(value, previous, minimize):
    # Strict improvement keeps the first artifact on ties.
    return previous is None or (value < previous if minimize else value > previous)


def _history_best(engine, mode, metric_key, minimize, split):
    epochs = engine.results.get("epoch", [])
    values = engine.results.get(f"{split}_{metric_key}", [])
    if (
        len(epochs) != len(values)
        or not epochs
        or any(isinstance(epoch, bool) or not isinstance(epoch, Integral) or epoch < 1
               for epoch in epochs)
        or any(first >= second for first, second in zip(epochs, epochs[1:]))
        or epochs[-1] != engine.start_epoch
    ):
        raise ValueError(f"Cannot restore best {mode!r}: inconsistent {split} metric/epoch history.")

    best = None
    for epoch, raw in zip(epochs, values):
        value = _finite_metric(raw)
        if value is not None and _improved(value, None if best is None else best["value"], minimize):
            best = {
                "value": value,
                "epoch": int(epoch),
                "artifact": _artifact_name(engine, epoch, mode),
            }
    return best


def _verify_record(engine, mode, expected, saved):
    path = _artifact_path(engine, expected["artifact"])
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Cannot restore best {mode!r}: expected model artifact is missing or unsafe: {path}.")

    if saved is not None and (
        not isinstance(saved, Mapping)
        or any(saved.get(key) != value for key, value in expected.items())
        or not isinstance(saved.get("sha256"), str)
    ):
        raise ValueError(f"Cannot restore best {mode!r}: checkpoint metadata disagrees with metric history.")

    try:
        # Hash exact saved bytes; old checkpoints can only be verified by
        # their metric/epoch, expected filename and compatible weight layout.
        actual_digest = _digest(path)
        if saved is not None and saved["sha256"] != actual_digest:
            raise ValueError("model artifact digest mismatch")
        if saved is None or engine.keep_best_models_in_memory:
            with path.open("rb") as stream:
                weights = torch.load(stream, map_location="cpu", weights_only=True)
            reference = engine.model.state_dict()
            if not isinstance(weights, Mapping) or weights.keys() != reference.keys() or any(
                not isinstance(weights[key], torch.Tensor) or weights[key].shape != tensor.shape
                for key, tensor in reference.items() if isinstance(tensor, torch.Tensor)
            ):
                raise ValueError("incompatible model state")
            if engine.keep_best_models_in_memory:
                model = copy.deepcopy(engine.model)
                model.load_state_dict(weights)
                setattr(engine, f"model_{mode}", model)
    except Exception as exc:
        raise ValueError(f"Cannot restore best {mode!r} from {path}: {exc}") from exc
    return {**expected, "sha256": actual_digest}


def initialize_best_models(engine, criteria):
    """Recover selected winners after checkpoint loading and before training."""
    engine._best_records = {}
    engine._replaced_models = set()
    engine._previous_last_model = None
    selected = set(engine.mode if not isinstance(engine.mode, str) else [engine.mode])
    split = "test" if engine.apply_validation else "train"
    engine._best_metric_split = split
    resume = engine.start_epoch > 0
    saved = getattr(engine, "_checkpoint_bests", None) if resume else None
    if saved is not None and selected.intersection(criteria):
        if (not isinstance(saved, Mapping) or saved.get("version") != 1
                or saved.get("split") != split or not isinstance(saved.get("records"), Mapping)):
            raise ValueError("Cannot restore historical bests: checkpoint metric source or metadata is inconsistent.")
    if resume and "last" in selected:
        candidate = _artifact_path(engine, _artifact_name(engine, engine.start_epoch))
        if candidate.is_file() and not candidate.is_symlink():
            engine._previous_last_model = candidate

    for mode, (metric_key, minimize) in criteria.items():
        attr = f"best_test_{mode}"
        setattr(engine, f"model_{mode}", None)
        setattr(engine, f"model_name_{mode}", engine.model_name.replace(".", f"_{mode}."))
        previous = _history_best(engine, mode, metric_key, minimize, split) if resume and mode in selected else None
        if not resume or mode not in selected or previous is None:
            setattr(engine, attr, float("inf") if minimize else float("-inf"))
        if not resume or mode not in selected:
            continue
        if saved is not None and (mode in saved["records"]) != (previous is not None):
            raise ValueError(f"Cannot restore best {mode!r}: checkpoint metadata disagrees with metric history.")
        if previous is not None:
            saved_record = None if saved is None else saved["records"][mode]
            if saved is not None and not isinstance(saved_record, Mapping):
                raise ValueError(f"Cannot restore best {mode!r}: invalid checkpoint metadata.")
            record = _verify_record(engine, mode, previous, saved_record)
            engine._best_records[mode] = record
            setattr(engine, attr, record["value"])
        else:
            engine.warning(f"No finite historical value for best {mode!r}; waiting for the first valid result.")


def checkpoint_best_models(engine):
    """Persist metadata, not copies of potentially large model weights."""
    if not hasattr(engine, "_best_records"):
        return None
    return {"version": 1, "split": engine._best_metric_split, "records": engine._best_records}


def _publish_model(engine, epoch, mode=None):
    name = _artifact_name(engine, epoch, mode)
    destination = _artifact_path(engine, name)
    # Write on the same filesystem, then publish the complete artifact.
    with TemporaryDirectory(prefix=".model-", dir=destination.parent) as folder:
        temporary = Path(folder) / name
        engine.save(model=engine.model, target_dir=folder, model_name=name)
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        digest = _digest(temporary) if mode is not None else None
        os.replace(temporary, destination)
    return destination, digest


def cleanup_replaced_models(engine):
    """Retire only known old artifacts, after the new checkpoint commits."""
    pending = getattr(engine, "_replaced_models", ())
    for path in list(pending):
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            engine.warning(f"Could not remove superseded model {path}: {exc}")
        else:
            pending.remove(path)


def update_best_models(engine, criteria):
    """Save selected models without replacing a better result with a worse one."""
    modes = engine.mode if not isinstance(engine.mode, str) else [engine.mode]
    epoch = engine.results["epoch"][-1]
    split = engine._best_metric_split
    for mode in dict.fromkeys(modes):
        if mode not in criteria:
            continue
        metric_key, minimize = criteria[mode]
        raw = engine.results[f"{split}_{metric_key}"][-1]
        value = _finite_metric(raw)
        if value is None:
            engine.warning(f"Not saving best {mode!r}: this epoch has no finite {split} metric.")
            continue
        previous = engine._best_records.get(mode)
        if not _improved(value, None if previous is None else previous["value"], minimize):
            continue

        # Do not mutate the winning score/weights or remove the old file
        # until the replacement has been fully written and published.
        model = None
        if engine.keep_best_models_in_memory:
            model = copy.deepcopy(engine.model)
        destination, digest = _publish_model(engine, epoch, mode)
        engine._best_records[mode] = {
            "value": value, "epoch": int(epoch), "artifact": destination.name, "sha256": digest,
        }
        setattr(engine, f"best_test_{mode}", value)
        if model is not None:
            setattr(engine, f"model_{mode}", model)
        if previous is not None and previous["artifact"] != destination.name:
            engine._replaced_models.add(_artifact_path(engine, previous["artifact"]))

    if "last" in modes or "all" in modes:
        destination, _ = _publish_model(engine, epoch)
        if "all" in modes:
            if engine.keep_best_models_in_memory:
                if isinstance(engine.model_epoch, list) and epoch < len(engine.model_epoch):
                    engine.model_epoch[epoch].load_state_dict(engine.model.state_dict())
        elif engine._previous_last_model is not None and engine._previous_last_model != destination:
            engine._replaced_models.add(engine._previous_last_model)
        engine._previous_last_model = destination

    if not engine.resume:
        cleanup_replaced_models(engine)
