"""Compare two TorchSuite checkouts on synthetic CPU audio collation.

Run from the candidate repo:
python benchmarks/perf_05b_audio_collate.py --baseline /path/to/clean-main
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torch.utils.data import DataLoader


def load_implementation(repo_dir, name):
    """Load each checkout's collate and dataset on the same Python environment."""
    spec = importlib.util.spec_from_file_location(name, repo_dir / "dataloaders/audio_dataloaders.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate_wavs(root, frames, count=256):
    """Write deterministic mono PCM with varying lengths and two labels."""
    rng = np.random.default_rng(42)
    for index in range(count):
        folder = root / str(index % 2)
        folder.mkdir(exist_ok=True, parents=True)
        samples = rng.integers(-30000, 30000, size=frames - (index % 7) * (frames // 32), dtype=np.int16)
        with wave.open(str(folder / f"{index:04d}.wav"), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(samples.astype("<i2", copy=False).tobytes())


def digest_outputs(outputs):
    """Hash decoded data, labels and shapes without adding hash cost to timings."""
    digest = hashlib.sha256()
    for inputs, labels in outputs:
        for tensor in (inputs, labels):
            digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
            digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def measure(functions, count, repeats):
    """Time the same unit of useful work, alternating order after warmup."""
    samples = [[], []]
    for function in functions:
        function()
        function()
    for trial in range(repeats):
        for i in (0, 1) if trial % 2 == 0 else (1, 0):
            start = time.perf_counter()
            functions[i]()
            samples[i].append(time.perf_counter() - start)
    medians = [statistics.median(values) for values in samples]
    return {
        "seconds": samples,
        "medians_seconds": medians,
        "units_per_second": [count / value for value in medians],
        "throughput_change_pct": 100 * (medians[0] / medians[1] - 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    roots = [args.baseline.resolve(), args.candidate.resolve()]
    sys.path.insert(0, str(roots[0]))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    modules = [load_implementation(root, f"audio_variant_{i}") for i, root in enumerate(roots)]
    # Ignore the legacy copy-construction warning for a conservative comparison.
    warnings.filterwarnings("ignore", message="To copy construct from a tensor")

    report = {
        "commits": [subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
                    for root in roots],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "torch_threads": torch.get_num_threads(),
        "decoder_backends": torchaudio.list_audio_backends(),
        "loader_workers": 0,
        "storage": "temporary directory (warm filesystem cache)",
        "repeats": args.repeats,
        "workloads": [],
    }
    rng = torch.Generator().manual_seed(19)
    for num_frames in (16000, 80000):
        batch = [(torch.rand((1, num_frames - i * (num_frames // 128)), generator=rng), i % 2)
                 for i in range(32)]
        hashes = [digest_outputs([module.pad_collate_fn(batch)]) for module in modules]
        assert hashes[0] == hashes[1]

        def collate_repeatedly(module):
            for _ in range(64):
                module.pad_collate_fn(batch)

        # Profile one call separately, never during the throughput timings.
        attributed_allocations = []
        for module in modules:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                        profile_memory=True) as profiler:
                module.pad_collate_fn(batch)
            attributed_allocations.append(sum(max(event.self_cpu_memory_usage, 0)
                                              for event in profiler.events()))
        report["workloads"].append({
            "name": f"isolated collate, {num_frames} maximum frames",
            "decoded_hash": hashes[0],
            "positive_self_cpu_allocation_bytes_one_batch": attributed_allocations,
            **measure([lambda module=module: collate_repeatedly(module) for module in modules],
                      32 * 64, args.repeats),
        })

    with tempfile.TemporaryDirectory(prefix="torchsuite-wav-benchmark-") as directory:
        for num_frames in (16000, 80000):
            fixture = Path(directory) / str(num_frames)
            generate_wavs(fixture, num_frames)
            loaders = [
                DataLoader(module.AudioDataset(fixture), batch_size=32, shuffle=False,
                           num_workers=0, collate_fn=module.pad_collate_fn)
                for module in modules
            ]
            hashes = [digest_outputs(loader) for loader in loaders]
            assert hashes[0] == hashes[1]

            def read_epoch(loader):
                for _ in loader:
                    pass

            report["workloads"].append({
                "name": f"full synthetic WAV load and collate epoch, {num_frames} maximum frames",
                "decoded_hash": hashes[0],
                **measure([lambda loader=loader: read_epoch(loader) for loader in loaders],
                          256, args.repeats),
            })

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
