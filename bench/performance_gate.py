"""Check paired file / batch timings and memory, or sample RSS during metric reuse."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROUNDS = 6
FILE_TASKS = ('bbox', 'segm', 'keypoints', 'boundary', 'lvis-official-bbox', 'lvis-official-segm',
              'lvis-coco-bbox', 'lvis-coco-segm')


def digest(value):
    """Include keys, dtype, shape and bytes of nested metric results and inputs."""
    import numpy as np

    h = hashlib.sha256()

    def visit(item):
        if isinstance(item, dict):
            for key in sorted(item):
                h.update(key.encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            array = np.asarray(item)
            h.update(repr((array.dtype.str, array.shape)).encode())
            h.update(array.tobytes())

    visit(value)
    return h.hexdigest()


def soak():
    import psutil
    from batch_metrics import _batches
    from ultrafast_pycocotools.metrics import DetectionMetrics

    preds, targets = _batches()['detector/16img']
    for item in preds + targets:
        for array in item.values():
            array.setflags(write=False)
    before = digest([preds, targets])
    metric = DetectionMetrics(box_format='xywh', iou_thrs=[.5, .75], score_thr='best_f1')
    process = psutil.Process()
    samples = []
    expected = None
    for cycle in range(1, 22_001):
        metric.reset()
        for _ in range(3):
            metric.update(preds, targets)
        result = metric.compute()
        if cycle % 2000 == 0:
            actual = digest(result)
            if expected is not None and actual != expected:
                raise ValueError(f'Metric results changed after {cycle} resets')
            expected = actual
            gc.collect()
            samples.append(process.memory_info().rss)
    if before != digest([preds, targets]):
        raise ValueError('Updating the metric changed its inputs')
    return dict(rss_bytes=samples, result=expected, inputs=before)


def paired_check(name, pairs, fraction, floor=0):
    """Require excess above both allowances in at least 5 of 6 paired rounds."""
    if len(pairs) != ROUNDS or any(not math.isfinite(x) or x <= 0 for pair in pairs for x in pair):
        raise ValueError(f'{name}: incomplete or invalid samples')
    excess = sum(new - base > max(floor, base * fraction) for base, new in pairs)
    if excess >= ROUNDS - 1:
        ratio = statistics.median(new / base for base, new in pairs)
        return f'{name}: {excess}/{ROUNDS} rounds over budget, median paired change {(ratio-1):+.1%}'
    return None


def soak_checks(base, new):
    if base['result'] != new['result'] or base['inputs'] != new['inputs']:
        return ['Repeated batch inputs or outputs differ between builds']
    samples = new['rss_bytes']
    if len(samples) != 11 or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError('Incomplete RSS trace')
    growth = statistics.median(samples[-3:]) - statistics.median(samples[:3])
    if growth > 8 * 1024**2:
        return [f'RSS grew by {growth/1024**2:.1f} MiB after warmup (budget 8 MiB)']
    return []


def check(directory, threads):
    def read(name):
        return json.loads((directory / name).read_text())

    files = defaultdict(dict)
    for row in read('files/rows.json'):
        group = files[row['task'], row['threads'], row['build']]
        index = row['round']
        if index in group:
            raise ValueError('Duplicate file timing round')
        group[index] = row
    failures = []
    batches = read('batches.json')['runs']
    for count in threads:
        for task in FILE_TASKS:
            base, new = (files[task, count, arm] for arm in ('base', 'new'))
            if set(base) != set(range(ROUNDS)) or set(new) != set(range(ROUNDS)):
                raise ValueError(f'{task}: incomplete file timing rounds')
            for field, ratio, floor in [('wall', .10, 0), ('rss', .05, 4)]:
                pairs = [(base[i][field], new[i][field]) for i in range(ROUNDS)]
                failures.append(paired_check(f'{task}/{count}t/{field}', pairs, ratio, floor))

        updates = [f'update/{batch}/{config}' for batch in ('coco/16img', 'coco/93img', 'detector/16img', 'detector/64img')
                   for config in ('fixed', '10_iou', 'agnostic_10_iou', 'best_f1')]
        sweeps = [f'sweep/750000det/{shape}/{opt}{suffix}' for shape in ('80cat/10iou', '1203cat/1iou')
                  for opt in ('macro', 'micro') for suffix in ('', '/continuous', '/equal')]
        for task in updates + sweeps:
            base, new = (batches[f'{arm}/{count}t/{task}'] for arm in ('base', 'new'))
            if len(base) != ROUNDS or len(new) != ROUNDS:
                raise ValueError(f'{task}: incomplete batch timing rounds')
            if len({sample['digest'] for sample in base + new}) != 1:
                failures.append(f'{task}/{count}t: batch output changed')
            fields = ('wall_ms', 'p90_ms') if task in updates else ('wall_ms',)
            for field in fields:
                pairs = [(a[field], b[field]) for a, b in zip(base, new)]
                failures.append(paired_check(f'{task}/{count}t/{field}', pairs, .10))
    failures.extend(soak_checks(read('soak-base.json'), read('soak-new.json')))
    return [message for message in failures if message]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('soak').add_argument('output', type=Path)
    gate = sub.add_parser('check')
    gate.add_argument('directory', type=Path)
    gate.add_argument('--threads', nargs='+', required=True, type=int)
    args = parser.parse_args()
    if args.command == 'soak':
        args.output.write_text(json.dumps(soak(), indent=2) + '\n')
    else:
        errors = check(args.directory, args.threads)
        if errors:
            raise SystemExit('\n'.join(errors))
        print('Paired speed, peak RSS and repeated-batch checks passed.')
