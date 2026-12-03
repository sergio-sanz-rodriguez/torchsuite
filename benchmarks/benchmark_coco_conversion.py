"""CPU benchmark for annotation-first COCO image/mask conversion.

Run this script with --repo pointing at either the baseline or candidate checkout.
Synthetic JPEG generation, imports and decoded-output verification are not timed.
Each repetition uses a fresh output directory and a warmed input cache.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import platform
import resource
import statistics
import sys
import tempfile
import time

import numpy as np
from PIL import Image, __version__ as pillow_version


def make_fixture(root, count, size, selected_every):
    source = root / "jpeg"
    source.mkdir()
    random = np.random.default_rng(42)
    width, height = size
    images, annotations = [], []
    for index in range(count):
        filename = f"{index:05}.jpg"
        # Landscape-sized, distinct JPEGs with texture and some correlation.
        low_res = random.integers(0, 256, (height // 4, width // 4, 3), dtype=np.uint8)
        Image.fromarray(low_res).resize(size, Image.Resampling.BILINEAR).save(
            source / filename, quality=85,
        )
        images.append({"id": index + 1, "file_name": filename, "width": width, "height": height})
        category = 1 if index % selected_every == 0 else 2
        polygons = [[10, 10, 40, 10, 40, 60, 10, 60], [50, 50, 70, 50, 70, 70, 50, 70]]
        annotations.append({
            "id": index + 1, "image_id": index + 1, "category_id": category,
            "segmentation": polygons, "iscrowd": 0, "area": 1900, "bbox": [10, 10, 60, 60],
        })
    label_path = root / "annotations.json"
    label_path.write_text(json.dumps({
        "images": list(reversed(images)),
        "categories": [{"id": 2, "name": "other"}, {"id": 1, "name": "person"}],
        "annotations": annotations,
    }), encoding="utf-8")
    return source, label_path


def decoded_signature(output):
    digest = hashlib.sha256()
    image_names = sorted(path.name for path in (output / "images").iterdir())
    mask_names = sorted(path.name for path in (output / "masks").iterdir())
    if image_names != mask_names:
        raise ValueError("unpaired output")
    for folder in ("images", "masks"):
        for name in image_names:
            with Image.open(output / folder / name) as image:
                digest.update(repr((folder, name, image.size, image.mode)).encode())
                digest.update(image.tobytes())
    return len(image_names), digest.hexdigest()


def measure(converters, root, source, annotations, converter, reps):
    rows = []
    opened = 0
    open_image = Image.open

    def count_opens(path, *args, **kwargs):
        nonlocal opened
        if Path(path).parent == source:
            opened += 1
        return open_image(path, *args, **kwargs)

    # Repetition zero is warmup. Input opens are counted within the converter;
    # decoded output is verified after each timing sample.
    for index in range(reps + 1):
        output = root / f"out{index}"
        opened = 0
        Image.open = count_opens
        try:
            with redirect_stdout(io.StringIO()):
                start = time.perf_counter()
                if converter == "semantic":
                    mapping = converters.COCO_2_ImgMsk(
                        source, annotations, output / "images", output / "masks",
                        class_dictionary={8: "person"},
                    )
                    assert mapping == {1: 8}
                else:
                    converters.COCO_2_PennFudanPed(
                        source, annotations, output / "images", output / "masks",
                    )
                seconds = time.perf_counter() - start
        finally:
            Image.open = open_image
        pair_count, signature = decoded_signature(output)
        if index:
            rows.append((seconds, opened, pair_count, signature))
        # Erase only the synthetic output; cleanup is not included in timing.
        for folder in ("images", "masks"):
            for path in (output / folder).iterdir():
                path.unlink()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--images", type=int, default=120)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--selected-every", type=int, choices=(1, 20), required=True)
    parser.add_argument("--converter", choices=("semantic", "pennfudan"), default="semantic")
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    if args.images < 1 or args.reps < 1 or min(args.width, args.height) < 80:
        parser.error("need at least one image and repetition, with width and height >= 80")

    sys.path.insert(0, str(args.repo.resolve()))
    import torch
    import torchvision
    from utils import coco_dataset_utils

    with tempfile.TemporaryDirectory(prefix="torchsuite-coco-cpu-") as directory:
        root = Path(directory)
        source, labels = make_fixture(root, args.images, (args.width, args.height), args.selected_every)
        rows = measure(coco_dataset_utils, root, source, labels, args.converter, args.reps)

    times, counts, pairs, signatures = zip(*rows)
    if len(set(counts)) != 1 or len(set(pairs)) != 1 or len(set(signatures)) != 1:
        raise ValueError("non-deterministic conversion")
    if pairs[0] != (args.images + args.selected_every - 1) // args.selected_every:
        raise ValueError("wrong number of selected outputs")
    median = statistics.median(times)
    print(json.dumps({
        "python": platform.python_version(), "system": platform.platform(),
        "torch": torch.__version__, "torchvision": torchvision.__version__, "pillow": pillow_version,
        "converter": args.converter, "images": args.images, "dimensions": [args.width, args.height],
        "selected_every": args.selected_every, "cpu_threads": torch.get_num_threads(),
        "seconds": [round(value, 6) for value in times], "median_seconds": round(median, 6),
        "decoded_input_images": counts[0], "pairs": pairs[0], "pairs_per_second": round(pairs[0] / median, 3),
        "decoded_output_sha256": signatures[0], "peak_rss_native": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_rss_unit": "bytes" if sys.platform == "darwin" else "KiB",
    }))


if __name__ == "__main__":
    main()
