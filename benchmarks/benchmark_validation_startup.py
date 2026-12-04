"""Measure full CPU classification validation epochs, including the input pipeline.

Run this script with PYTHONPATH set to the repository being measured. A fixed
synthetic PNG corpus avoids downloads; reads use a warmed temporary filesystem.
Do not compare absolute timings from different machines or thread counts.
Pass --reference-repo to alternate the exact reference and candidate validation
methods on one engine. The helper code imported by both must be unchanged.
"""

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import platform
import resource
import statistics
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from engines.classification import ClassificationEngine


class PNGDataset(Dataset):
    """Count input reads while doing real PNG decode and image preparation."""

    def __init__(self, paths):
        self.paths = paths
        self.reads = 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        self.reads += 1
        with Image.open(self.paths[index]) as image:
            pixels = np.array(image.resize((128, 128), Image.Resampling.BILINEAR))
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0)
        return tensor, index % 4


class TracedCNN(nn.Sequential):
    """Use the same model and weights on main and the candidate."""

    def __init__(self, width):
        super().__init__(
            nn.Conv2d(3, width, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width * 2, 4),
        )
        self.forwards = 0

    def forward(self, inputs):
        self.forwards += 1
        return super().forward(inputs)


def reference_step(directory):
    """Load the other checkout's validation method, using unchanged helpers."""
    filename = Path(directory) / "engines" / "classification.py"
    spec = importlib.util.spec_from_file_location("engines._validation_reference", filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ClassificationEngine._test_step


def measure(size, width, repetitions, directory, batch_size, reference=None):
    rng = np.random.default_rng(42)
    paths = []
    for index in range(size):
        path = Path(directory) / f"{index:05}.png"
        pixels = rng.integers(0, 256, (176, 176, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(path)
        paths.append(path)

    torch.manual_seed(42)
    model = TracedCNN(width)
    engine = ClassificationEngine(
        model=model, loss_fn=nn.CrossEntropyLoss(), device="cpu", log_verbose=False
    )
    engine.apply_validation = True
    engine.num_classes = 4
    engine.enable_clipping = False
    engine.amp = False
    engine.recall_threshold = engine.recall_threshold_pauc = 0.9
    dataset = PNGDataset(paths)
    engine.dataloaders = {
        "test": DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0),
    }
    # Keep terminal rendering out of the measured validation step.
    engine._progress_bar = lambda **kwargs: enumerate(kwargs["dataloader"])
    steps = {"candidate": ClassificationEngine._test_step}
    if reference is not None:
        steps["reference"] = reference_step(reference)

    timings = {name: [] for name in steps}
    reads = {name: [] for name in steps}
    forwards = {name: [] for name in steps}
    metrics = None
    warmup = 2 if reference is not None else 1
    for index in range(repetitions + warmup):
        # Alternate order to distribute cache and scheduling effects.
        order = list(steps) if index % 2 == 0 else list(reversed(steps))
        for name in order:
            engine.results = defaultdict(list)
            dataset.reads = model.forwards = 0
            start = perf_counter()
            steps[name](engine)
            elapsed = perf_counter() - start
            observed = {
                key: values[-1]
                for key, values in engine.results.items()
                if key != "test_time [s]"
            }
            if metrics is not None and observed != metrics:
                raise RuntimeError(f"Validation metric mismatch in {name}: {observed}")
            metrics = observed
            if index >= warmup:
                timings[name].append(elapsed)
                reads[name].append(dataset.reads)
                forwards[name].append(model.forwards)

    def report(name):
        midpoint = statistics.median(timings[name])
        return {
            "examples": size,
            "batch_size": batch_size,
            "cnn_width": width,
            "elapsed_seconds": timings[name],
            "median_seconds": midpoint,
            "examples_per_second": size / midpoint,
            "dataset_reads": reads[name],
            "model_forwards": forwards[name],
            "metrics": metrics,
        }

    if reference is None:
        return report("candidate")
    return {name: report(name) for name in steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--scenario", choices=("short", "larger"), default="short")
    parser.add_argument("--temp-root", default=None, help="Parent for the temporary PNG fixture")
    parser.add_argument("--reference-repo", help="Alternate with the method from this checkout")
    args = parser.parse_args()
    if args.repetitions < 1 or args.threads < 1:
        parser.error("--repetitions and --threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    size, width, batch_size = (17, 8, 4) if args.scenario == "short" else (129, 32, 8)
    with tempfile.TemporaryDirectory(dir=args.temp_root) as directory:
        report = measure(
            size, width, args.repetitions, directory, batch_size, args.reference_repo
        )
    report.update(
        platform=platform.platform(),
        torch=torch.__version__,
        cpu_threads=args.threads,
        linux_peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
