"""Measure standalone annotation lookup and full 2D/2.5D generation.

Run this script from the candidate checkout with a separate main checkout:
    python benchmarks/benchmark_segmentation_annotations.py --baseline /path/to/main

Fixtures are synthetic and use temporary local storage. Timings are warm/file-
cache-uncontrolled; the benchmark does not flush the OS cache or touch user data.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def load_preparer(repo):
    """Import the production generator from the specific revision under test."""
    path = repo / "dataloaders" / "prepare_data_segmentation.py"
    spec = importlib.util.spec_from_file_location("prepare_data_segmentation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_fixture(root, slices, size):
    """Create eight scans; every anchor has three ordered annotation rows."""
    rng = np.random.default_rng(42)
    with (root / "train.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "class", "segmentation"])
        for patient in range(1, 9):
            case = f"case{patient}_day0"
            scan = root / "images" / f"case{patient}" / case / "scans"
            scan.mkdir(parents=True)
            for i in range(1, slices + 1):
                name = f"slice_{i:04}"
                pixels = rng.integers(0, 4096, (size, size), dtype=np.uint16)
                if not cv2.imwrite(str(scan / f"{name}_{size}_{size}_1.00_1.00.png"), pixels):
                    raise OSError("Could not write synthetic scan")
                for cls, rle in zip(("large_bowel", "small_bowel", "stomach"), ("1 20", "12 30", "40 20")):
                    writer.writerow([f"{case}_{name}", cls, rle])


def peak_rss_mb():
    """Report Linux worker high-water memory, not just Python allocations."""
    if sys.platform != "linux":
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def digest_outputs(directory):
    """Check all decoded output arrays and filenames across revisions."""
    digest = hashlib.sha256()
    paths = sorted(directory.rglob("*.png"))
    for path in paths:
        pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if pixels is None:
            raise OSError(f"Could not decode {path}")
        digest.update(str(path.relative_to(directory)).encode())
        digest.update(str((pixels.shape, pixels.dtype.str)).encode())
        digest.update(pixels.tobytes())
    return len(paths), digest.hexdigest()


def worker(repo, root, workload):
    """One new process per sample so its peak RSS is independent."""
    cv2.setNumThreads(1)
    prepare = load_preparer(repo)
    csv_path = root / "train.csv"
    if workload == "lookup":
        table = pd.read_csv(csv_path)
        ids = table["id"].unique()
        results = []
        before = time.perf_counter()
        if hasattr(prepare, "_index_annotation_rows"):
            index = prepare._index_annotation_rows(table)
            for key in ids:
                results.extend(prepare._rows_for_image(table, key, index).index)
            position_bytes = int(sum(rows.nbytes for rows in index.values()))
        else:
            for key in ids:
                results.extend(table[table["id"] == key].index)
            position_bytes = 0
        elapsed = time.perf_counter() - before
        return dict(seconds=elapsed, peak_rss_mib=peak_rss_mb(), count=len(ids),
                    index_position_bytes=position_bytes,
                    sha256=hashlib.sha256(np.asarray(results, dtype="<i8").tobytes()).hexdigest())

    with tempfile.TemporaryDirectory(prefix="generated-", dir=root) as run:
        # Keep terminal output out of measurements, including buffered tqdm.
        with open(os.devnull, "w") as quiet, contextlib.redirect_stderr(quiet), \
                contextlib.redirect_stdout(io.StringIO()):
            before = time.perf_counter()
            prepare.main(workload, 1, str(csv_path), str(root / "images"), run, ["2"], False, True)
            elapsed = time.perf_counter() - before
        rss = peak_rss_mb()
        count, digest = digest_outputs(Path(run))
        return dict(seconds=elapsed, peak_rss_mib=rss, count=count, sha256=digest)


def run_trials(args, root):
    """Alternate baseline/candidate order and report every sample for review."""
    revisions = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    report = {
        "environment": dict(platform=platform.platform(), python=sys.version.split()[0],
                            cv2=cv2.__version__, pandas=pd.__version__, numpy=np.__version__,
                            worker_threads=1, scratch_parent=str(root.parent)),
        "revisions": {name: subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                                    text=True).strip() for name, repo in revisions.items()},
        "slices_per_scan": args.slices, "scan_count": 8, "width_height": args.size,
        "workloads": {},
    }
    for workload in ("lookup", "2d", "2.5d"):
        samples = {name: [] for name in revisions}
        for rep in range(args.repeats + 1):
            order = list(revisions) if rep % 2 == 0 else list(reversed(revisions))
            for name in order:
                command = [sys.executable, __file__, "--worker", str(revisions[name]), str(root), workload]
                result = json.loads(subprocess.check_output(command, text=True, env=env))
                if rep:
                    samples[name].append(result)  # First pair warms the fixture, not reported.
        expected = args.slices * 8 * (1 if workload == "lookup" else 3)
        assert all(r["count"] == expected for batch in samples.values() for r in batch)
        assert len({r["sha256"] for batch in samples.values() for r in batch}) == 1
        medians = {n: statistics.median(r["seconds"] for r in values) for n, values in samples.items()}
        speedup = medians["baseline"] / medians["candidate"]
        report["workloads"][workload] = dict(samples=samples, median_seconds=medians,
                                             speedup=speedup, throughput_change_percent=100 * (speedup - 1))
    return report


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        print(json.dumps(worker(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--baseline", type=Path, required=True)
        parser.add_argument("--candidate", type=Path, default=Path(__file__).resolve().parents[1])
        parser.add_argument("--slices", type=int, default=250, help="PNG slices in each of eight scans")
        parser.add_argument("--size", type=int, default=64, help="Square fixture image width/height")
        parser.add_argument("--repeats", type=int, default=5)
        args = parser.parse_args()
        if not (1 <= args.slices <= 9999 and 8 <= args.size <= 999 and args.repeats > 0):
            parser.error("Expected 1..9999 slices, size 8..999, and positive repeats")
        cv2.setNumThreads(1)
        with tempfile.TemporaryDirectory(prefix="torchsuite-annotations-") as temp:
            root = Path(temp)
            create_fixture(root, args.slices, args.size)
            print(json.dumps(run_trials(args, root), indent=2))
