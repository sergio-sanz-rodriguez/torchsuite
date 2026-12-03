"""CPU-only Dice/IoU and segmentation epoch timings; no downloads or timing assertions.

Use this same script for both commits. For example, from each checkout:
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" \
      python /path/to/this/script --repo . --workload metrics
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" \
      python /path/to/this/script --repo . --workload epoch --size 256

Repeat as independent processes in alternating commit order. Compare parity_key
for identical settings; compare wall times and Linux process peak RSS separately.
"""

import argparse
from collections import defaultdict
import hashlib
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
    resource = None  # Not available on Windows.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('.'))
    parser.add_argument('--workload', choices=('metrics', 'epoch'), required=True)
    parser.add_argument('--size', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--batches', type=int, default=6)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if min(args.size, args.batch_size, args.batches, args.repeats, args.threads) < 1:
        parser.error('size, batch size, batches, repeats and threads must be positive')
    if args.workload == 'epoch' and args.size < 2:
        parser.error('epoch images must be at least 2 × 2')
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))

    import torch
    import torchvision
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, TensorDataset

    from engines.common import Common

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    generator = torch.Generator().manual_seed(807)
    classes, size = 4, args.size
    samples = args.batch_size * args.batches
    images = (torch.randn(samples, 3, size, size, generator=generator)
              if args.workload == 'epoch' else None)
    class_index = torch.randint(classes, (samples, size, size), generator=generator)
    masks = F.one_hot(class_index, classes).permute(0, 3, 1, 2).float()

    def measure_metrics():
        helper = Common(log_verbose=False)
        helper.num_classes = classes
        predictions = torch.randn(samples, classes, size, size, generator=generator)
        methods = getattr(helper, '_mask_similarity_pair', None)
        outputs = []
        start = time.perf_counter()
        for y, pred in zip(masks.split(args.batch_size), predictions.split(args.batch_size)):
            if methods is None:
                outputs.append(tuple(
                    helper.calculate_mask_similarity(y, pred, metric=kind, num_classes=classes)
                    for kind in ('dice', 'iou')
                ))
            else:
                outputs.append(methods(y, pred, num_classes=classes))
        return (time.perf_counter() - start,), outputs

    class TinyUNet(nn.Module):
        """One down/up level for a reproducible CPU epoch, not a capacity proxy."""

        def __init__(self):
            super().__init__()
            self.skip = nn.Conv2d(3, 8, 3, padding=1)
            self.low = nn.Conv2d(8, 12, 3, padding=1)
            self.out = nn.Conv2d(20, classes, 1)

        def forward(self, inputs):
            skip = self.skip(inputs).relu()
            low = self.low(F.avg_pool2d(skip, 2)).relu()
            up = F.interpolate(low, size=skip.shape[-2:])
            return self.out(torch.cat((skip, up), dim=1))

    def measure_epoch():
        from engines.segmentation import SegmentationEngine

        torch.manual_seed(29)
        model = TinyUNet()
        optimizer = torch.optim.SGD(model.parameters(), lr=.015, momentum=.8)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max')
        engine = SegmentationEngine(
            model=model, optimizer=optimizer, loss_fn=nn.CrossEntropyLoss(),
            scheduler=scheduler, device='cpu', log_verbose=False,
        )
        engine.num_classes = classes
        engine.amp = engine.debug_mode = engine.enable_clipping = False
        engine.apply_validation = True
        engine.accumulation_steps = 2
        engine.results = defaultdict(list)
        engine._progress_bar = lambda **kwargs: enumerate(kwargs['dataloader'])
        loader = DataLoader(TensorDataset(images, masks), batch_size=args.batch_size, shuffle=False)
        engine.dataloaders = {'test': loader}
        engine._switch_dataloaders = lambda epoch: loader

        start = time.perf_counter()
        engine._train_step()
        after_train = time.perf_counter()
        engine._test_step()
        end = time.perf_counter()
        metric_outputs = {k: v for k, v in engine.results.items() if not k.endswith('[s]')}
        weights = hashlib.sha256()
        for tensor in model.state_dict().values():
            weights.update(tensor.detach().numpy().tobytes())
        return (after_train - start, end - after_train, end - start), {
            'metrics': metric_outputs, 'weights_sha256': weights.hexdigest(), 'scheduler': scheduler.state_dict(),
        }

    # Use the same metric inputs across trials and both revisions.
    def run():
        if args.workload == 'metrics':
            generator.manual_seed(11)
            return measure_metrics()
        return measure_epoch()

    run()  # Discard one warm-up.
    measurements, parity = [], None
    for _ in range(args.repeats):
        elapsed, output = run()
        measurements.append(elapsed)
        if parity is not None and parity != output:
            raise RuntimeError('Workload outputs changed between identical trials')
        parity = output
    labels = ('metrics',) if args.workload == 'metrics' else ('train', 'validation', 'combined')
    # Linux reports KiB; leave memory unknown rather than mixing units on other OSes.
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource and sys.platform == 'linux' else None
    print(json.dumps({
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
        'torch': torch.__version__, 'torchvision': torchvision.__version__,
        'platform': platform.platform(), 'python': platform.python_version(),
        'settings': {k: v for k, v in vars(args).items() if k != 'repo'},
        'elapsed_seconds': {k: [trial[i] for trial in measurements] for i, k in enumerate(labels)},
        'median_seconds': {k: statistics.median(trial[i] for trial in measurements) for i, k in enumerate(labels)},
        'peak_process_rss_kib': peak_rss,
        'parity_key': hashlib.sha256(json.dumps(parity, sort_keys=True).encode()).hexdigest(),
    }, sort_keys=True))


if __name__ == '__main__':
    main()
