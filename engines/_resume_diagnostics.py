"""Opt-in first-batch timing for resumed training, shared by the engines.

Set TORCHSUITE_RESUME_DIAGNOSTICS=1 in the Python process before calling
train(). The last "starting" line identifies a stage that did not return.
No extra iterator or batch is created, and loader settings are not changed.
"""
import os
from time import perf_counter


def _report(message):
    # Flush before blocking calls so the stage is visible even if it stalls.
    print(f"[TorchSuite resume] {message}", flush=True)


def _observe_first_batch(batches):
    _report("first batch: starting")
    started = perf_counter()
    try:
        first = next(batches)
    except StopIteration:
        _report(f"first batch: loader exhausted ({perf_counter() - started:.3f}s)")
        return
    _report(f"first batch: received on host ({perf_counter() - started:.3f}s)")
    yield first
    del first
    yield from batches


def training_progress(engine, progress_factory, dataloader, total, color, desc, stage, epoch):
    """Build the usual progress bar and optionally trace the first resumed epoch."""
    trace = (
        stage == "train"
        and os.environ.get("TORCHSUITE_RESUME_DIAGNOSTICS") == "1"
        and getattr(engine, "resume", False)
        and epoch == getattr(engine, "start_epoch", 0) > 0
    )

    if not trace:
        progress = progress_factory(enumerate(dataloader), total=total, colour=color)
        progress.set_description(desc)
        return progress

    # Use identity rather than resolving the strategy a second time (random
    # augmentation could otherwise consume another draw and select a different loader).
    keys = [name for name, loader in engine.dataloaders.items() if loader is dataloader]
    key = "/".join(keys) or "(unregistered loader)"
    settings = ", ".join(
        f"{name}={getattr(dataloader, name, None)}"
        for name in ("num_workers", "persistent_workers", "pin_memory", "prefetch_factor", "timeout")
    )
    _report(f"{type(engine).__name__} epoch={epoch + 1}, loader={key}, batches={total}, {settings}")

    # enumerate() creates the DataLoader iterator immediately, as before.
    _report("DataLoader iterator: starting")
    started = perf_counter()
    batches = enumerate(dataloader)
    _report(f"DataLoader iterator: ready ({perf_counter() - started:.3f}s)")

    # Leave batch acquisition under tqdm, after progress setup, as before.
    _report("progress bar: starting")
    started = perf_counter()
    progress = progress_factory(_observe_first_batch(batches), total=total, colour=color)
    progress.set_description(desc)
    _report(f"progress bar: ready ({perf_counter() - started:.3f}s)")
    return progress
