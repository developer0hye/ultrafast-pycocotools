"""Compare public encoders on real COCO masks and synthetic edge cases.

Run the driver with pycocotools 2.0.11. Each child checks the full RLE bytes
before timing, without importing the reference extension. The
single-image measurements cover native extraction and matching only.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time


def prepare(instances, path):
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools import mask as ref

    values, expected = {}, {}

    def planes(name, arrays):
        expected[name] = []
        for i, a in enumerate(arrays):
            values[f'{name}_{i}'] = a
            rle = ref.encode(np.asfortranarray(a))
            expected[name].append(rle)

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(instances))
    ids = np.random.default_rng(9).choice(sorted(gt.anns), 256, replace=False)
    real = [gt.annToMask(gt.anns[i]) for i in ids]
    planes('coco', real)
    y, x = np.ogrid[:640, :640]
    blob = ((y - 311) ** 2 / 140**2 + (x - 327) ** 2 / 180**2 < 1).astype(np.uint8)
    planes('ellipse', [blob])
    planes('stack_c', [np.ascontiguousarray(np.stack(
        [np.roll(blob, i * 13, axis=0) for i in range(8)], axis=2))])
    rng = np.random.default_rng(9)
    for p in [0.1, 0.5]:
        planes(f'noise_{p}_f', [np.asfortranarray(rng.random((512, 512)) < p,
                                                  dtype=np.uint8)])
    planes('alternating_f', [np.asfortranarray(np.broadcast_to(
        (np.arange(512) % 2)[:, None], (512, 512)), dtype=np.uint8)])

    np.savez(path, **values)
    path.with_suffix('.json').write_text(json.dumps(expected, default=lambda b: b.decode('ascii')))


def measure(path):
    free_threaded = sysconfig.get_config_var('Py_GIL_DISABLED')
    if free_threaded:
        assert not sys._is_gil_enabled()
    import numpy as np
    from ultrafast_pycocotools import mask
    from ultrafast_pycocotools._ufcoco import Evaluator
    if free_threaded:
        assert not sys._is_gil_enabled()

    results = {}

    def timed(label, call, reps, count):
        call()
        cpu = time.process_time_ns()
        start = time.perf_counter_ns()
        for _ in range(reps):
            call()
        wall = time.perf_counter_ns() - start
        cpu = time.process_time_ns() - cpu
        results[label] = dict(wall_us=wall / 1000 / reps / count,
                              cpu_us=cpu / 1000 / reps / count)

    def decode(obj):
        if 'counts' in obj:
            obj['counts'] = obj['counts'].encode('ascii')
        return obj

    refs = json.loads(path.with_suffix('.json').read_text(), object_hook=decode)
    with np.load(path) as archive:
        def planes(name, source, order, reps):
            convert = np.ascontiguousarray if order == 'C' else np.asfortranarray
            arrays = [convert(archive[f'{source}_{i}']) for i in range(len(refs[source]))]
            for a, expected in zip(arrays, refs[source]):
                assert mask.encode(a) == expected, name

            def run():
                for a in arrays:
                    mask.encode(a)

            timed(name, run, reps, len(arrays))

        for order in ('C', 'F'):
            planes('coco_' + order.lower(), 'coco', order, 6)
            planes('ellipse_' + order.lower(), 'ellipse', order, 120)
        planes('stack_c', 'stack_c', 'C', 20)
        for name in ('noise_0.1_f', 'noise_0.5_f', 'alternating_f'):
            planes(name, name, 'F', 100)

    # Include both runs so a construction speedup cannot be confused with
    # a change to the matching algorithm or a whole COCOeval.run() speedup.
    ann = dict(image_id=1, id=1, category_id=1, area=4., bbox=[0., 0., 2., 2.],
               keypoints=[1., 1., 2.] * 17, num_keypoints=17,
               segmentation=[[0., 0., 2., 0., 2., 2., 0., 2.]])
    for kind in ('bbox', 'segm', 'keypoints'):
        args = ([ann], [dict(ann, score=.8)], {1: (4, 4)}, [1], [1], [.5],
                [0., 1.], [20], [[0., 1e10]], True, kind, [.1] * 17)
        timed(kind + '_construct', lambda: Evaluator(*args), 500, 1)
        timed(kind + '_native', lambda: Evaluator(*args).run(False, False), 500, 1)
    if free_threaded:
        assert not sys._is_gil_enabled()
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('instances', type=Path)
    p.add_argument('--base')
    p.add_argument('--new')
    p.add_argument('--rounds', type=int, default=6)
    p.add_argument('--out', type=Path)
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.child:
        print(json.dumps(measure(args.instances)))
        return
    if not args.base or not args.new or not args.out or args.rounds <= 0:
        p.error('supply --base, --new, --out and a positive round count')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'masks.npz'
        prepare(args.instances, path)
        compare(args, path)


def compare(args, path):
    rows = []
    for threads in (1, 2):
        env = dict(os.environ, RAYON_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS='1')
        for i in range(args.rounds):
            for arm in (('base', 'new') if i % 2 == 0 else ('new', 'base')):
                result = subprocess.check_output(
                    [getattr(args, arm), '-I', '-Werror::RuntimeWarning', __file__, str(path), '--child'], env=env)
                rows.append(dict(threads=threads, arm=arm, round=i, samples=json.loads(result)))
        for k in rows[-1]['samples']:
            def med(arm, key):
                return statistics.median(r['samples'][k][key] for r in rows
                                         if r['arm'] == arm and r['threads'] == threads)
            a, b = med('base', 'wall_us'), med('new', 'wall_us')
            print(f"{threads} {k:22} {a:8.2f} {b:8.2f} {a/b:.2f}x "
                  f"CPU {med('base', 'cpu_us'):.2f} {med('new', 'cpu_us'):.2f}")
    args.out.write_text(json.dumps(dict(
        inputs_sha256=hashlib.sha256(args.instances.read_bytes()).hexdigest(),
        rows=rows), indent=1) + '\n')


if __name__ == '__main__':
    main()
