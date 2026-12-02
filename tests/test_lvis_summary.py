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


@pytest.mark.parametrize('protocol', ['official', 'coco'])
@pytest.mark.parametrize('task', ['bbox', 'segm'])
def test_native_compact_lvis_matches_dict_path_and_stays_compact(tmp_path, protocol, task):
    import copy
    import json
    from ultrafast_pycocotools import COCO, COCOeval
    from test_lvis import dataset

    gt_data, dets = dataset()
    # Exercise GT `ignore` (official) vs `iscrowd` (coco), tied scores, and > maxDets truncation.
    gt_data['annotations'][0]['ignore'] = 1
    gt_data['annotations'][-1]['iscrowd'] = 1
    extra_dets = list(dets)
    for i in range(6):
        extra_dets.append({
            'image_id': gt_data['images'][0]['id'],
            'category_id': 1,
            'bbox': [10.0 + i, 10.0, 12.0, 12.0],
            'score': 0.5,
            'segmentation': [[10.0 + i, 10.0, 22.0 + i, 10.0, 22.0 + i, 22.0, 10.0 + i, 22.0]],
        })
    gp = tmp_path / 'lvis_gt.json'
    dp = tmp_path / 'lvis_dt.json'
    gp.write_text(json.dumps(gt_data))
    dp.write_text(json.dumps(extra_dets))

    dict_gt = COCO(copy.deepcopy(gt_data), verbose=False)
    dict_dt = dict_gt.loadRes(copy.deepcopy(extra_dets))
    ref = COCOeval(dict_gt, dict_dt, task, lvis_style=True, lvis_protocol=protocol,
                   store_eval_imgs=True, print_function=lambda *_: None)
    if protocol == 'official':
        ref.params.maxDets = [4]
    ref.run()

    # 1. Both compact (file inputs): must never materialize `_anns` and must match bit-for-bit.
    c_gt = COCO(gp, verbose=False)
    c_dt = c_gt.loadRes(dp)
    assert c_gt._compact is not None and c_dt._compact is not None
    ev = COCOeval(c_gt, c_dt, task, lvis_style=True, lvis_protocol=protocol,
                  store_eval_imgs=True, print_function=lambda *_: None)
    if protocol == 'official':
        ev.params.maxDets = [4]
    ev.run()
    assert c_gt._compact is not None and c_dt._compact is not None
    assert ev.stats.tobytes() == ref.stats.tobytes()
    for key in ('precision', 'recall', 'scores'):
        assert ev.eval[key].tobytes() == ref.eval[key].tobytes()
    for actual_ei, ref_ei in zip(ev.evalImgs, ref.evalImgs):
        assert (actual_ei is None) == (ref_ei is None)
        if actual_ei is not None:
            for key in ('dtIds', 'gtIds', 'dtMatches', 'gtMatches', 'dtIgnore', 'gtIgnore'):
                np.testing.assert_array_equal(actual_ei[key], ref_ei[key])

    # 2. Mixed compact GT + dict DT, dict GT + compact DT, and subclass overriding `_collect`.
    class CustomCollect(COCOeval):
        def _collect(self):
            return super()._collect()

    for g_handle, d_handle, cls in [
        (COCO(gp, verbose=False), dict_dt, COCOeval),
        (dict_gt, dict_gt.loadRes(dp), COCOeval),
        (COCO(gp, verbose=False), COCO(gp, verbose=False).loadRes(dp), CustomCollect),
    ]:
        m_ev = cls(g_handle, d_handle, task, lvis_style=True, lvis_protocol=protocol,
                   print_function=lambda *_: None)
        if protocol == 'official':
            m_ev.params.maxDets = [4]
        m_ev.run()
        assert m_ev.stats.tobytes() == ref.stats.tobytes()
        for key in ('precision', 'recall', 'scores'):
            assert m_ev.eval[key].tobytes() == ref.eval[key].tobytes()


def test_lvis_compact_accepts_set_neg_category_ids_and_nonscalar_ignore(tmp_path):
    """Dict GT with set/frozenset neg_category_ids and JSON non-scalar ignore flags."""
    import copy
    import json
    from ultrafast_pycocotools import COCO, COCOeval
    from test_lvis import dataset

    gt_data, dets = dataset()
    dp = tmp_path / 'lvis_dt.json'
    dp.write_text(json.dumps(dets))

    dict_gt_ref = COCO(copy.deepcopy(gt_data), verbose=False)
    ref = COCOeval(dict_gt_ref, dict_gt_ref.loadRes(copy.deepcopy(dets)), 'bbox',
                   lvis_style=True, print_function=lambda *_: None)
    ref.run()

    for container in (set, frozenset):
        gt_set = copy.deepcopy(gt_data)
        for img in gt_set['images']:
            img['neg_category_ids'] = container(img['neg_category_ids'])
        g_handle = COCO(gt_set, verbose=False)
        d_handle = g_handle.loadRes(dp)
        assert d_handle._compact is not None
        ev = COCOeval(g_handle, d_handle, 'bbox', lvis_style=True, print_function=lambda *_: None)
        ev.run()
        assert ev.stats.tobytes() == ref.stats.tobytes()

    # Non-scalar `ignore` values must stay on the compact path with Python bool() semantics.
    gt_ig = copy.deepcopy(gt_data)
    flags = [[], [0], {}, {'k': 0}]
    for i, ann in enumerate(gt_ig['annotations']):
        ann['ignore'] = flags[i % len(flags)]
    gp_ig = tmp_path / 'lvis_gt_ignore.json'
    gp_ig.write_text(json.dumps(gt_ig))

    c_gt = COCO(gp_ig, verbose=False)
    assert c_gt._compact is not None
    c_ev = COCOeval(c_gt, c_gt.loadRes(dp), 'bbox', lvis_style=True, print_function=lambda *_: None)
    c_ev.run()

    d_gt = COCO(copy.deepcopy(gt_ig), verbose=False)
    d_ev = COCOeval(d_gt, d_gt.loadRes(copy.deepcopy(dets)), 'bbox', lvis_style=True, print_function=lambda *_: None)
    d_ev.run()
    assert c_ev.stats.tobytes() == d_ev.stats.tobytes()
    for key in ('precision', 'recall', 'scores'):
        assert c_ev.eval[key].tobytes() == d_ev.eval[key].tobytes()
