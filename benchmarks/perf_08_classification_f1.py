"""Measure the native CPU F1 call, not model or GPU throughput.

Run this same file against each checkout, alternating revisions in fresh
processes: python perf_08_classification_f1.py --repo /path/to/checkout.
"""

import argparse
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

try:
    import resource
except ImportError:
    resource = None


CASES = (
    (32, 2, 32),
    (4096, 8, 16),
    (50_000, 2, 8),
    (50_000, 4, 8),
    (50_000, 64, 2),
    (20_000, 256, 1),
)
AVERAGES = ("macro", "weighted", "micro")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("repeats and threads must be positive")
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))

    import numpy as np
    import torch

    from engines.common import Common

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    generator = torch.Generator().manual_seed(850)
    engine = Common(log_verbose=False)
    measurements = []
    for samples, classes, calls in CASES:
        labels = torch.randint(classes, (samples,), generator=generator)
        predictions = torch.randint(classes, (samples,), generator=generator)
        labels[1::4] = 0  # Common class plus a tail of less common classes.
        predictions[::3] = labels[::3]
        for average in AVERAGES:
            expected = engine.calculate_f1_score(labels, predictions, classes, average)
            elapsed = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                for _ in range(calls):
                    result = engine.calculate_f1_score(labels, predictions, classes, average)
                elapsed.append((time.perf_counter() - start) / calls)
                if result != expected:
                    raise RuntimeError("The fixed fixture must produce the same score on every trial.")
            measurements.append({
                "samples": samples, "classes": classes, "average": average, "calls_per_trial": calls,
                "result_hex": float(expected).hex(), "per_call_seconds": elapsed,
                "median_call_seconds": statistics.median(elapsed),
            })

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource and sys.platform == "linux" else None
    print(json.dumps({
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
        "platform": platform.platform(), "threads": args.threads, "repeats": args.repeats,
        "peak_process_rss_kib": peak_rss, "measurements": measurements,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
