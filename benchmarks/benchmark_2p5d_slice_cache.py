"""Compare the actual 2.5D generation entry point on two checkouts (CPU only).

From the candidate checkout:
    python benchmarks/benchmark_2p5d_slice_cache.py --base /path/to/main --candidate .

Requires the same dependencies as prepare_data_segmentation.py. All inputs are
synthetic; no existing data or OS cache settings are altered.
"""
import argparse
import contextlib
import csv
import hashlib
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
from unittest.mock import patch

import cv2
import numpy as np


def build_fixture(root, slices, scenario):
    """Make four scans, seen in both train and validation paths."""
    rng = np.random.default_rng(42)
    rows = []
    yy, xx = np.mgrid[:320, :384]
    for patient in (11, 12):
        for day in (0, 1):
            case_day = f"case{patient}_day{day}"
            folder = root / "input" / f"case{patient}" / case_day / "scans"
            folder.mkdir(parents=True)
            for i in range(1, slices + 1):
                # Structured intensity plus noise, including repeated flat slices.
                data = np.uint16(700 + (xx + yy) * 3 + rng.integers(0, 220, size=xx.shape))
                if i % 17 == 0:
                    data.fill(i * 5)
                name = f"slice_{i:04d}_384_320_1.00_1.00.png"
                if not cv2.imwrite(str(folder / name), data):
                    raise RuntimeError(f"unable to write fixture {name}")
                if scenario == "dense" or i % 7 == 1:
                    sample_id = f"{case_day}_slice_{i:04d}"
                    rows.append((sample_id, "large_bowel", "1 4 1202 80"))
                    rows.append((sample_id, "small_bowel", "62001 216"))
    with (root / "labels.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("id", "class", "segmentation"))
        writer.writerows(rows)


def outputs(root):
    """Hash relative names and decoded arrays, not PNG encoder metadata."""
    hasher = hashlib.sha256()
    count = 0
    for p in sorted(root.rglob("*.png")):
        arr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise RuntimeError(f"could not decode generated {p}")
        hasher.update(p.relative_to(root).as_posix().encode() + b"\0")
        hasher.update(str((arr.dtype.str, arr.shape)).encode() + b"\0")
        hasher.update(arr.tobytes())
        count += 1
    return hasher.hexdigest(), count


def peak_rss_bytes():
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def run_trial(checkout, root, stride, instrumented):
    sys.path.insert(0, str(checkout))
    from dataloaders import prepare_data_segmentation as prepare

    cv2.setNumThreads(1)
    # Warm source file pages equally; the revision is imported before timing.
    for source in (root / "input").rglob("*.png"):
        source.read_bytes()

    tallies = {"decode_s": 0.0, "write_s": 0.0, "stack_s": 0.0, "reads": 0, "writes": 0}
    seen = set()

    def timed(fn, key, counter=None, paths=None):
        def measured(*args, **kwargs):
            if counter:
                tallies[counter] += 1
            if paths is not None:
                paths.add(args[0])
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            tallies[key] += time.perf_counter() - start
            return result
        return measured

    with tempfile.TemporaryDirectory(prefix="2p5d-trial-", dir=root) as temp:
        destination = Path(temp)
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            if instrumented:
                stack.enter_context(patch.object(cv2, "imread", timed(cv2.imread, "decode_s", "reads", seen)))
                stack.enter_context(patch.object(cv2, "imwrite", timed(cv2.imwrite, "write_s", "writes")))
                name = "_stack_2p5d" if hasattr(prepare, "_stack_2p5d") else "load_img_2p5d"
                stack.enter_context(patch.object(prepare, name, timed(getattr(prepare, name), "stack_s")))
            start = time.perf_counter()
            prepare.main("2.5d", stride, str(root / "labels.csv"), str(root / "input"),
                         str(destination), ["11"], False, True)
            duration = time.perf_counter() - start
            peak = peak_rss_bytes()
        digest, count = outputs(destination)
    result = {"seconds": duration, "peak_rss_bytes": peak,
              "decoded_sha256": digest, "output_pngs": count}
    if instrumented:
        tallies["normalize_stack_cache_s"] = tallies["stack_s"] - tallies["decode_s"]
        tallies["unique_paths"] = len(seen)
        result["stages"] = tallies
    print(json.dumps(result))


def compare(args):
    trial_env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    refs = {tag: str(pl.resolve()) for tag, pl in (("base", args.base), ("candidate", args.candidate))}
    revisions = {k: subprocess.check_output(["git", "-C", p, "rev-parse", "HEAD"], text=True).strip()
                 for k, p in refs.items()}
    for scenario in args.scenario or ["dense", "sparse"]:
        data_parent = None if args.temp_dir is None else str(args.temp_dir)
        with tempfile.TemporaryDirectory(prefix=f"2p5d-{scenario}-", dir=data_parent) as temp:
            root = Path(temp).resolve()
            cv2.setNumThreads(1)
            build_fixture(root, args.slices, scenario)
            stride = 1 if scenario == "dense" else 3
            results = {"base": [], "candidate": []}
            stages = {}
            for trial in range(args.repeats + 1):
                instrumented = trial == args.repeats
                order = ("base", "candidate") if trial % 2 == 0 else ("candidate", "base")
                for tag in order:
                    command = [sys.executable, __file__, "--trial", refs[tag], str(root),
                               str(stride), str(int(instrumented))]
                    stdout = subprocess.check_output(command, env=trial_env, text=True)
                    result = json.loads(stdout)
                    if instrumented:
                        stages[tag] = result
                    else:
                        results[tag].append(result)
            identities = {(r["decoded_sha256"], r["output_pngs"])
                          for r in results["base"] + results["candidate"] + list(stages.values())}
            if len(identities) != 1 or next(iter(identities))[1] == 0:
                raise RuntimeError(f"decoded PNGs do not match: {identities}")
            medians = {k: statistics.median(x["seconds"] for x in v) for k, v in results.items()}
            print(json.dumps({
                "scenario": scenario, "stride": stride, "source_slices": args.slices * 4,
                "shape": [320, 384], "cv2": cv2.__version__, "numpy": np.__version__,
                "python": platform.python_version(), "platform": platform.platform(),
                "cache": "input page cache warmed; per-scan decoded cache starts empty",
                "storage": str(root.parent), "revisions": revisions,
                "end_to_end_uninstrumented": results, "median_seconds": medians,
                "throughput_ratio": medians["base"] / medians["candidate"],
                "instrumented_one_trial_per_revision": stages,
            }, sort_keys=True))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--trial":
        run_trial(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), bool(int(sys.argv[5])))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--base", type=Path, required=True)
        parser.add_argument("--candidate", type=Path, required=True)
        parser.add_argument("--scenario", choices=("dense", "sparse"), action="append")
        parser.add_argument("--slices", type=int, default=32, help="PNG slices per scan")
        parser.add_argument("--repeats", type=int, default=5)
        parser.add_argument("--temp-dir", type=Path, help="Existing directory on the intended filesystem")
        options = parser.parse_args()
        if options.slices < 3 or options.repeats < 1:
            parser.error("at least 3 slices and 1 repetition are required")
        compare(options)
