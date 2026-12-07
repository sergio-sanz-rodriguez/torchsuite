"""Measure validation DataLoader variance, cold-cache cost and warm reuse.

From the candidate checkout:
python benchmarks/perf_10_validation_spectrogram_cache.py --baseline /path/to/clean-main
A functioning TorchAudio WAV backend is required.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np
import torch
import torchaudio


def load_implementation(repo_dir, name):
    """Load each checkout's validation factory using matching dependencies."""
    spec = importlib.util.spec_from_file_location(name, repo_dir / "dataloaders/audio_dataloaders.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate_wavs(root, count):
    """Write short, deterministic PCM waveforms across two fixture classes."""
    rng = np.random.default_rng(42)
    for index in range(count):
        folder = root / str(index % 2)
        folder.mkdir(exist_ok=True, parents=True)
        frames = 16000 - (index % 7) * 300
        samples = rng.integers(-30000, 30000, size=frames, dtype=np.int16)
        with wave.open(str(folder / f"{index:04d}.wav"), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(samples.astype("<i2", copy=False).tobytes())


def digest_outputs(loader):
    """Prove exact outputs without hashing during timing."""
    digest = hashlib.sha256()
    for inputs, labels in loader:
        for tensor in (inputs, labels):
            digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
            digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def measure_epoch(loader):
    start = time.perf_counter()
    for _ in loader:
        pass
    return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--fft-method", choices=("single", "time_freq"), default="time_freq")
    args = parser.parse_args()
    roots = [args.baseline.resolve(), args.candidate.resolve()]
    sys.path.insert(0, str(roots[1]))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if not torchaudio.list_audio_backends():
        parser.error("a TorchAudio WAV backend is required (e.g. SoundFile)")
    baseline, candidate = [load_implementation(root, f"audio_variant_{i}") for i, root in enumerate(roots)]
    settings = dict(
        fft_analysis_method=args.fft_method, sample_rate=16000, new_sample_rate=8000,
        target_length=8000, n_fft=1024, n_mels=192, img_size=(384, 384),
    )
    cache_limit = args.count * 3 * 384 * 384 * 4

    with tempfile.TemporaryDirectory(prefix="torchsuite-spectrogram-benchmark-") as directory:
        root = Path(directory)
        generate_wavs(root / "train", 4)
        generate_wavs(root / "test", args.count)
        common = dict(train_dir=root / "train", test_dir=root / "test", batch_size=8, num_workers=0)

        def uncached_loader():
            return baseline.create_dataloaders_spectrogram(
                **common, test_transform=baseline.AudioSpectrogramTransforms(augmentation=False, **settings)
            )[1]

        def cached_loader():
            return candidate.create_dataloaders_spectrogram(
                **common, test_spectrogram_cache_bytes=cache_limit, test_spectrogram_options=settings,
            )[1]

        uncached = uncached_loader()
        warm = cached_loader()
        # Warm the filesystem and operators by hashing both outputs first.
        expected = digest_outputs(uncached)
        assert expected == digest_outputs(warm) == digest_outputs(warm)

        samples = [[], [], []]
        for trial in range(args.repeats):
            runs = [uncached, cached_loader(), warm]
            for i in (0, 1, 2) if trial % 2 == 0 else (2, 1, 0):
                samples[i].append(measure_epoch(runs[i]))
        medians = [statistics.median(values) for values in samples]
        saving = medians[0] - medians[2]
        extra = medians[1] - medians[0]
        report = {
            "commits": [subprocess.check_output(
                ["git", "-C", root, "rev-parse", "HEAD"], text=True
            ).strip() for root in roots],
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
            "decoder_backends": torchaudio.list_audio_backends(),
            "torch_threads": torch.get_num_threads(),
            "loader_workers": 0,
            "storage": "temporary directory (warm filesystem cache)",
            "waveforms": args.count,
            "batch_size": 8,
            "settings": settings,
            "seconds_base_cold_warm": samples,
            "medians_seconds_base_cold_warm": medians,
            "samples_per_second_base_cold_warm": [args.count / value for value in medians],
            "decoded_hash": expected,
            "retained_tensor_bytes": warm.dataset.cached_bytes,
            "retained_tensor_limit_bytes": cache_limit,
            "additional_cache_build_seconds": extra,
            "warm_seconds_saved_per_epoch": saving,
            "break_even_extra_epochs_after_cold": max(0, extra) / saving if saving > 0 else None,
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
