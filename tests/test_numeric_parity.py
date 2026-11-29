"""Differential checks on generated COCO geometry and evaluation inputs."""
import contextlib
import io
import json
import math
import os
import platform
import random
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
from pycocotools import mask as reference_mask

from parity_inputs import boundary, evaluation, polygon
from test_eval_parity import ParityDifference, assert_bit_identical, run_ours, run_reference
from ultrafast_pycocotools import mask

CORPUS = Path(__file__).parent / 'data' / 'parity_regressions'
KINDS = ('polygon', 'boundary', 'bbox', 'segm', 'keypoints')


def compare(case, tmp):
    kind = case['kind']
    if kind == 'polygon':
        args = ([case['xy']], case['height'], case['width'])
        if mask.frPyObjects(*args) != reference_mask.frPyObjects(*args):
            raise ParityDifference('polygon RLE', 'Polygon RLE differs from pycocotools')
    elif kind == 'boundary':
        pixels = np.asfortranarray([[int(v) for v in row] for row in case['rows']], dtype=np.uint8)
        h, w = pixels.shape
        radius = case['ratio'] * math.sqrt(h * h + w * w)
        lo = math.floor(radius)
        steps = max(1, lo + int(radius - lo >= 0.5))
        eroded = pixels.copy()
        for _ in range(steps):
            padded = np.pad(eroded, 1)
            eroded = np.minimum.reduce([padded[y:y+h, x:x+w] for y in range(3) for x in range(3)])
        expected = reference_mask.encode(np.asfortranarray(pixels - eroded))
        actual = mask.toBoundary(reference_mask.encode(pixels), case['ratio'])
        if actual != expected:
            raise ParityDifference('boundary RLE', 'Boundary RLE differs from zero-padded erosion')
    else:
        assert kind in ('bbox', 'segm', 'keypoints')
        gt_path, dt_path = tmp / 'gt.json', tmp / 'dt.json'
        gt_path.write_text(json.dumps(case['gt']))
        dt_path.write_text(json.dumps(case['dt']))

        def configure(params):
            params.maxDets = case['max_dets'].copy()
            params.useCats = int(case['use_cats'])

        with contextlib.redirect_stdout(io.StringIO()):
            expected = run_reference(gt_path, dt_path, kind, configure)
            actual = run_ours(gt_path, dt_path, kind, configure)
        assert_bit_identical(expected, actual, kind)


def deletions(items, minimum):
    # Remove large contiguous chunks first, then single elements.
    size = len(items) - minimum
    while size:
        for start in range(0, len(items) - size + 1, size):
            yield items[:start] + items[start + size:]
        size //= 2


def smaller_inputs(case):
    kind = case['kind']
    if kind == 'polygon':
        for name in ('height', 'width'):
            for value in sorted({1, case[name] // 2, case[name] - 1}):
                if 0 < value < case[name]:
                    yield dict(case, **{name: value})
        for i, v in enumerate(case['xy']):
            for simple in (0, math.trunc(v)):
                if abs(simple) < abs(v):
                    xy = case['xy'].copy()
                    xy[i] = simple
                    x1, y1, x2, y2, x3, y3 = xy
                    if (x2 - x1) * (y3 - y1) != (x3 - x1) * (y2 - y1):
                        yield dict(case, xy=xy)
    elif kind == 'boundary':
        rows = case['rows']
        for shorter in deletions(rows, 1):
            yield dict(case, rows=shorter)
        for columns in deletions(list(range(len(rows[0]))), 1):
            yield dict(case, rows=[''.join(row[i] for i in columns) for row in rows])
    else:
        for dt in deletions(case['dt'], 1):  # pycocotools loadRes requires at least one result.
            yield dict(case, dt=dt)
        for anns in deletions(case['gt']['annotations'], 0):
            yield dict(case, gt=dict(case['gt'], annotations=anns))


def check_generated(case, tmp, out, seed, index):
    def save(path, original, reduced, error):
        metadata = dict(seed=seed, index=index, platform=platform.platform(), machine=platform.machine(),
                        python=platform.python_version(), numpy=np.__version__, pycocotools=version('pycocotools'),
                        candidate=version('ultrafast-pycocotools'), revision=os.environ.get('GITHUB_SHA'),
                        reason=str(error))
        pending = path.with_suffix('.tmp')
        pending.write_text(json.dumps(dict(metadata=metadata, original=original, case=reduced), indent=2) + '\n')
        pending.replace(path)

    try:
        compare(case, tmp)
    except Exception as error:
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{case['kind']}-{seed}-{index}.json"
        save(path, case, case, error)  # Keep the original even if reduction is interrupted.
        if not isinstance(error, ParityDifference):
            raise
        difference = error
    else:
        return

    small = case
    while True:
        for trial in smaller_inputs(small):
            try:
                compare(trial, tmp)
            except ParityDifference as mismatch:
                if mismatch.field == difference.field:
                    small = trial
                    break
        else:
            break
    save(path, case, small, difference)
    pytest.fail(f'{difference}\nReproducer: {path} (seed {seed}, case {index})', pytrace=False)


@pytest.mark.parametrize('kind', KINDS)
def test_generated_numeric_parity(kind, tmp_path):
    seed = int(os.environ.get('COCO_PARITY_SEED', '26101'))
    rng = random.Random(seed + KINDS.index(kind))
    profile = os.environ.get('COCO_PARITY_PROFILE', 'quick')
    budgets = {'quick': (128, 18, 4), 'extended': (4096, 180, 80)}
    polygons, boundaries, evaluations = budgets[profile]
    count = {'polygon': polygons, 'boundary': boundaries}.get(kind, evaluations)
    out = Path(os.environ.get('COCO_PARITY_OUT', tmp_path / 'failures'))
    for i in range(count):
        if kind == 'polygon':
            case = polygon(rng, i)
        elif kind == 'boundary':
            case = boundary(rng, i)
        else:
            case = evaluation(rng, i, kind)
        check_generated(case, tmp_path, out, seed, i)


def regression_files():
    path = os.environ.get('COCO_PARITY_REPLAY')
    if path:
        return [Path(path)]
    files = sorted(CORPUS.glob('*.json'))
    assert files, 'Missing numeric parity regression corpus'
    return files


@pytest.mark.parametrize('path', regression_files(), ids=lambda path: path.stem)
def test_replay_numeric_case(path, tmp_path):
    compare(json.loads(path.read_text())['case'], tmp_path)


def test_boundary_failure_artifact_is_replayable(monkeypatch, tmp_path):
    case = dict(kind='boundary', rows=['111111'] * 5, ratio=0.02)
    with monkeypatch.context() as patch:
        # Force a numerical difference on masks whose interior survives erosion.
        patch.setattr(mask, 'toBoundary', lambda encoded, ratio: encoded)
        with pytest.raises(pytest.fail.Exception, match='Boundary RLE'):
            check_generated(case, tmp_path, tmp_path, 17, 3)
        record = json.loads((tmp_path / 'boundary-17-3.json').read_text())
        assert record['metadata']['seed'] == 17 and record['original'] == case
        assert record['case']['rows'] == ['111'] * 3
        with pytest.raises(ParityDifference, match='Boundary RLE'):
            compare(record['case'], tmp_path)
    compare(record['case'], tmp_path)
