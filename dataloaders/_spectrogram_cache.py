"""Private, process-local storage for deterministic spectrograms."""

from collections import OrderedDict
import os


class SpectrogramCache:
    """Bound the retained tensor storage, not transient collate buffers."""

    def __init__(self, max_bytes):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("Spectrogram cache size must be a positive integer in bytes")
        self.max_bytes = max_bytes
        self._reset()

    def _reset(self):
        self._pid = os.getpid()
        self._retained_bytes = 0
        self._entries = OrderedDict()

    def __getstate__(self):
        # A spawned worker starts with an empty cache. Never transport cached
        # tensors or let a worker inherit mutable cached state from its parent.
        return {"max_bytes": self.max_bytes}

    def __setstate__(self, state):
        self.max_bytes = state["max_bytes"]
        self._reset()

    def _ensure_process(self):
        if self._pid != os.getpid():
            self._reset()

    @property
    def retained_bytes(self):
        self._ensure_process()
        return self._retained_bytes

    def get(self, key):
        self._ensure_process()
        if key not in self._entries:
            return None
        self._entries.move_to_end(key)
        # Keep the retained copy private, including after an in-place transform
        # or normalization by a caller consuming the returned tensor.
        return self._entries[key][0].clone()

    def put(self, key, value):
        self._ensure_process()
        size = value.numel() * value.element_size()
        if size > self.max_bytes:
            return
        if key in self._entries:
            _, old_size = self._entries.pop(key)
            self._retained_bytes -= old_size
        while self._entries and self._retained_bytes + size > self.max_bytes:
            _, (_, removed_size) = self._entries.popitem(last=False)
            self._retained_bytes -= removed_size
        snapshot = value.detach().clone()
        self._entries[key] = (snapshot, size)
        self._retained_bytes += size


def source_identity(path):
    """Fingerprint a local WAV without reading its contents on cache hits."""
    stat = os.stat(path)
    return (
        os.path.abspath(path), stat.st_dev, stat.st_ino, stat.st_size,
        stat.st_mtime_ns, stat.st_ctime_ns,
    )
