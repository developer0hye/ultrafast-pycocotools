"""Fused LVIS summary selection retains NumPy's exact reduction input."""
import numpy as np
import pytest

from ultrafast_pycocotools._lvis import valid_values


@pytest.mark.parametrize('precision', [True, False])
@pytest.mark.parametrize('strided', [False, True])
@pytest.mark.parametrize('categories', [[0, 1, 2, 3, 4], [4, 1, 1], []])
def test_summary_gather_preserves_logical_order_and_current_values(precision, strided, categories):
    shape = (4, 11, 5, 3, 2) if precision else (4, 5, 3, 2)
    array = np.random.default_rng(12).random(shape)
    array.ravel()[::7] = -1
    array.ravel()[::13] = np.nan
    array.ravel()[::19] = -0.0
    if strided:
        array = array[::-1, ..., ::-1]
    thresholds = [3, 0, 0]
    for replacement in (None, .125):
        if replacement is not None:
            array[...] = replacement
        if precision:
            selected = array[thresholds][:, :, categories, 1, 0]
        else:
            selected = array[thresholds][:, categories, 1, 0]
        expected = selected[selected > -1]
        actual = valid_values(array, thresholds, categories, 1, 0)
        assert actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
        if expected.size:
            assert np.mean(actual).tobytes() == np.mean(expected).tobytes()


def test_summary_leaves_non_float64_and_subclass_indexing_to_numpy():
    assert valid_values(np.zeros((2, 3, 4, 1), np.float32), [0], [0], 0, 0) is None
    class Array(np.ndarray):
        pass
    assert valid_values(np.zeros((2, 3, 4, 1)).view(Array), [0], [0], 0, 0) is None


def test_unaligned_summary_arrays_keep_numpy_indexing():
    from ultrafast_pycocotools import _ufcoco
    array = np.ndarray((2, 3, 4, 1), dtype=np.float64, buffer=bytearray(193), offset=1)
    assert not array.flags.aligned
    assert valid_values(array, [0], [0], 0, 0) is None
    with pytest.raises(ValueError, match='aligned'):
        _ufcoco.summary_values(array, [0], [0], 0, 0)


@pytest.mark.parametrize('protocol', ['official', 'coco'])
@pytest.mark.parametrize('task', ['bbox', 'segm'])
@pytest.mark.parametrize('empty', [False, True])
def test_sparse_lvis_summary_full_curves_and_reuse(protocol, task, empty):
    from ultrafast_pycocotools import COCO, COCOeval
    from test_lvis import dataset

    gt_data, dets = dataset()
    gt_data['categories'].extend(dict(id=i, name=str(i), frequency='r') for i in range(5, 14))
    if empty:
        gt_data['annotations'] = []
    gt = COCO(gt_data, verbose=False)
    dt = gt.loadRes(dets)

    def evaluate(diagnostics):
        ev = COCOeval(gt, dt, task, lvis_style=True, lvis_protocol=protocol,
                      store_eval_imgs=diagnostics, print_function=lambda *_: None)
        ev.params.catIds = [13, 1, 12, 3, 6, 5, 9, 8, 7]
        ev.run()
        return ev

    reference = evaluate(True)
    ev = evaluate(False)
    assert ev._pending_curves.packed is not None
    assert ev.stats.tobytes() == reference.stats.tobytes()
    assert ev.stats_as_dict == reference.stats_as_dict
    public = ev.eval
    assert type(public) is dict and public['params'] is ev.params
    assert public['counts'] == reference.eval['counts']
    for key in ('precision', 'recall', 'scores'):
        values = public[key]
        assert values.flags.c_contiguous and values.flags.writeable
        assert values.shape == reference.eval[key].shape
        assert values.tobytes() == reference.eval[key].tobytes()
    for run in [ev, reference]:
        run.eval['precision'][:, :, -1] = .125
        run.accumulate()
        run.summarize()
    assert ev.eval['precision'] is public['precision']
    assert ev.stats_as_dict == reference.stats_as_dict
    ev.params.catIds = [1]
    ev.run()
    assert ev.eval['counts'][2] == 1 and public['counts'][2] == 9
    assert np.all(public['precision'][:, :, -1] == .125)


def test_expand_packed_categories_matches_dense_scatter():
    import os
    from ultrafast_pycocotools import _ufcoco

    rng = np.random.default_rng(int(os.environ.get('COCO_PARITY_SEED', '26101')))
    for case in range(128):
        count = int(rng.integers(0, 42))
        slots = np.flatnonzero(rng.integers(0, 2, count)).tolist()
        shape = [int(i) for i in rng.integers(0, 7, size=4 + case % 2)]
        shape[-3] = count
        packed_shape = shape.copy()
        packed_shape[-3] = len(slots)
        source = rng.standard_normal(packed_shape)
        expected = np.full(shape, -1.0)
        expected[..., slots, :, :] = source
        actual = np.zeros(shape)
        actual.ravel()[:source.size] = source.ravel()
        _ufcoco.expand_categories(actual, slots)
        assert actual.tobytes() == expected.tobytes(), (case, shape, slots)


def test_parallel_sparse_reads_and_summary_publish_one_full_result():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from ultrafast_pycocotools import COCO, COCOeval
    from test_lvis import dataset

    data, dets = dataset()
    data['categories'].extend(dict(id=i, name=str(i), frequency='f') for i in range(5, 30))
    gt = COCO(data, verbose=False)
    ev = COCOeval(gt, gt.loadRes(dets), 'bbox', lvis_style=True, print_function=lambda *_: None)
    ev.run()
    expected = ev.stats.tobytes()
    barrier = Barrier(4)

    def read(i):
        barrier.wait()
        if i % 2:
            ev.summarize()
            return ev.stats.tobytes()
        return ev.eval['precision']

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(read, range(4)))
    assert results[1] == results[3] == expected
    assert results[0] is results[2] is ev.eval['precision']
    assert (results[0][:, :, -1] == -1).all()
