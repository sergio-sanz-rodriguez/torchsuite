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
