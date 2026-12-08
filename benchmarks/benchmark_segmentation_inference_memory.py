"""Measure SegmentationEngine.predict in separate CPU processes per arm.

Example (run from candidate checkout):
  python benchmarks/benchmark_segmentation_inference_memory.py --baseline ../baseline
Both checkouts must use the same Python environment.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time


def run_child(args):
    sys.path.insert(0, str(Path(args.checkout).resolve()))
    import torch
    from torch.utils.data import DataLoader, Dataset
    from engines.segmentation import SegmentationEngine

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    size = args.size
    pattern = torch.arange(size * size, dtype=torch.int32).reshape(size, size) % 4
    channels = torch.arange(4).view(4, 1, 1)

    class Samples(Dataset):
        def __len__(self):
            return args.samples

        def __getitem__(self, index):
            return ((channels == (pattern + index) % 4).float(),)

    model = torch.nn.Identity()
    engine = SegmentationEngine(model=model, device="cpu", log_verbose=False)
    loader = DataLoader(Samples(), batch_size=4, shuffle=False, num_workers=0)
    # Warm model/transform/import paths without retaining a result.
    engine.predict(DataLoader(torch.utils.data.Subset(Samples(), range(4)), batch_size=4), num_classes=4)
    start_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = time.perf_counter()
    if args.child == "compact":
        batches = engine.predict(loader, num_classes=4, output_dtype=torch.bool)
    elif args.child == "stream":
        batches = engine.predict_iter(loader, num_classes=4)
    else:
        batches = engine.predict(loader, num_classes=4)
    materialized_seconds = time.perf_counter() - start
    digest_seconds = 0.0
    digest = hashlib.sha256()
    shape = None
    dtype = None
    samples_seen = 0
    nbytes = 0
    for batch in batches:
        shape = tuple(batch.shape)
        dtype = str(batch.dtype)
        samples_seen += len(batch)
        nbytes += batch.numel() * batch.element_size()
        # Canonicalize bounded mask batches for value parity across float32 and bool.
        digest_start = time.perf_counter()
        digest.update(batch.to(torch.uint8).contiguous().numpy().tobytes())
        digest_seconds += time.perf_counter() - digest_start
    if args.child == "stream":
        seconds = time.perf_counter() - start - digest_seconds
        # The streaming API intentionally yields a short, unpadded last batch.
        digest.update(bytes(((-args.samples) % 4) * 4 * size * size))
    else:
        seconds = materialized_seconds
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(torch=torch.__version__, batch_shape=shape, dtype=dtype,
        slots=samples_seen, output_mib=round(nbytes / 2**20, 2),
        peak_rss_mib=round(peak / 1024, 2), peak_above_warmup_mib=round((peak-start_peak)/1024, 2),
        seconds=round(seconds, 4), samples_per_second=round(args.samples/seconds, 1),
        digest=digest.hexdigest())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline")
    parser.add_argument("--candidate", default=".")
    parser.add_argument("--samples", type=int, default=97)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--child", choices=("baseline", "default", "compact", "stream"))
    parser.add_argument("--checkout")
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or args.samples < 4 or args.size < 1 or args.repeat < 1:
        parser.error("Use Linux with at least four samples, positive size and positive repeat count.")
    if args.child:
        run_child(args)
        return
    if not args.baseline:
        parser.error("--baseline is required")
    modes = dict(baseline=args.baseline, default=args.candidate, compact=args.candidate, stream=args.candidate)
    results = {mode: [] for mode in modes}
    for repeat in range(args.repeat):
        order = list(modes)[repeat % len(modes):] + list(modes)[:repeat % len(modes)]
        for mode in order:
            command = [sys.executable, __file__, "--child", mode, "--checkout", modes[mode],
                       "--samples", str(args.samples), "--size", str(args.size)]
            out = subprocess.check_output(command, text=True, env={**os.environ,
                "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "MPLBACKEND": "Agg"})
            results[mode].append(json.loads(out.splitlines()[-1]))
    checksums = {row["digest"] for rows in results.values() for row in rows}
    if len(checksums) != 1:
        raise RuntimeError("Mask value parity failed across inference modes")
    print(json.dumps({"runs": results, "medians": {mode: {
        field: statistics.median(row[field] for row in rows)
        for field in ("peak_rss_mib", "peak_above_warmup_mib", "seconds", "samples_per_second")
    } for mode, rows in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
