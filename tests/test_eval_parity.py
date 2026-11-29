"""Evaluation must agree with ``pycocotools`` bit for bit.

The comparison is on the whole ``precision`` / ``recall`` / ``scores`` arrays
(``T x R x K x A x M``, so roughly 800k doubles for COCO), not on the twelve
summary numbers. Summaries average away disagreements: a curve can be wrong in
a hundred places and still round to the same 0.065. Comparing raw bytes is the
only version of "no difference in AP" that means anything.

Each implementation gets its own ``COCO`` objects because pycocotools rewrites
``ann['segmentation']`` and ``ann['ignore']`` in place during ``_prepare``;
sharing handles would let the first run change the second one's input.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import subset_dt, subset_gt

import ultrafast_pycocotools as ufc

REAL_SUBSET_IMAGES = 400


def run_reference(gt_path, dt_path, iou_type, tweak=None):
    from pycocotools.coco import COCO as RefCOCO
    from pycocotools.cocoeval import COCOeval as RefEval

    gt = RefCOCO(str(gt_path))
    dt = gt.loadRes(str(dt_path))
    ev = RefEval(gt, dt, iou_type)
    if tweak:
        tweak(ev.params)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return ev


def run_ours(gt_path, dt_path, iou_type, tweak=None, **kwargs):
    gt = ufc.COCO(str(gt_path), verbose=False)
    dt = gt.loadRes(str(dt_path))
    ev = ufc.COCOeval(gt, dt, iou_type, print_function=lambda *_: None, **kwargs)
    if tweak:
        tweak(ev.params)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return ev


class ParityDifference(AssertionError):
    def __init__(self, field, detail):
        super().__init__(detail)
        self.field = field


def assert_bit_identical(ref_ev, our_ev, label: str) -> None:
    for key in ("precision", "recall", "scores", "stats"):
        ref = ref_ev.stats if key == "stats" else ref_ev.eval[key]
        ours = our_ev.stats if key == "stats" else our_ev.eval[key]
        a = np.ascontiguousarray(ref, dtype=np.float64)
        b = np.ascontiguousarray(ours, dtype=np.float64)
        if a.shape != b.shape:
            raise ParityDifference(key, f"{label}: {key} shape {a.shape} vs {b.shape}")
        if a.tobytes() != b.tobytes():
            # Signed zeros and distinct NaN payloads can differ only in bits.
            first = int(np.flatnonzero(a.view(np.uint64).ravel() != b.view(np.uint64).ravel())[0])
            raise ParityDifference(key, f"{label}: {key} differs at flat index {first}: "
                                        f"{a.ravel()[first]!r} vs {b.ravel()[first]!r}")


@pytest.mark.parametrize("iou_type", ["bbox", "segm"])
def test_synthetic(synthetic, iou_type):
    gt_path, dt_path = synthetic
    assert_bit_identical(
        run_reference(gt_path, dt_path, iou_type),
        run_ours(gt_path, dt_path, iou_type),
        f"synthetic/{iou_type}",
    )


@pytest.mark.parametrize("iou_type", ["bbox", "segm"])
def test_real_coco(real_coco, iou_type):
    """Real annotations, committed so this runs everywhere.

    Real polygons have dozens of vertices across several rings and real crowd
    regions are uncompressed RLE; the synthetic generator can only approximate
    both. This is the test that would notice a `rleFrPoly` divergence on shapes
    nobody thought to construct.
    """
    gt_path, dt_path = real_coco
    assert_bit_identical(
        run_reference(gt_path, dt_path, iou_type),
        run_ours(gt_path, dt_path, iou_type),
        f"real-coco/{iou_type}",
    )


@pytest.mark.parametrize("iou_type", ["bbox", "segm"])
def test_real_coco_subset(real_pair, tmp_path, iou_type):
    """The same, at 400 images, when the full annotation file is present."""
    gt_full, dt_full = real_pair
    gt_path = subset_gt(gt_full, REAL_SUBSET_IMAGES, tmp_path)
    dt_path = subset_dt(dt_full, gt_path, tmp_path)
    assert_bit_identical(
        run_reference(gt_path, dt_path, iou_type),
        run_ours(gt_path, dt_path, iou_type),
        f"coco/{iou_type}",
    )


def test_keypoints(synthetic_kp):
    gt_path, dt_path = synthetic_kp
    assert_bit_identical(
        run_reference(gt_path, dt_path, "keypoints"),
        run_ours(gt_path, dt_path, "keypoints"),
        "synthetic/keypoints",
    )


def test_use_cats_off(synthetic):
    """Class-agnostic (proposal) scoring merges every category per image.

    The merge is category-major, not annotation order, and getting that wrong
    reorders ties in detection score.
    """
    gt_path, dt_path = synthetic

    def tweak(p):
        p.useCats = 0

    assert_bit_identical(
        run_reference(gt_path, dt_path, "bbox", tweak),
        run_ours(gt_path, dt_path, "bbox", tweak),
        "useCats=0",
    )


def test_custom_area_ranges(synthetic):
    def tweak(p):
        p.areaRng = [[0, 1e10], [0, 500], [500, 5000], [5000, 1e10], [100, 1000]]
        p.areaRngLbl = ["all", "tiny", "mid", "big", "overlapping"]

    assert_bit_identical(
        run_reference(synthetic[0], synthetic[1], "bbox", tweak),
        run_ours(synthetic[0], synthetic[1], "bbox", tweak),
        "custom areaRng",
    )


def test_custom_max_dets(synthetic):
    def tweak(p):
        p.maxDets = [3, 25, 300]

    assert_bit_identical(
        run_reference(synthetic[0], synthetic[1], "bbox", tweak),
        run_ours(synthetic[0], synthetic[1], "bbox", tweak),
        "custom maxDets",
    )


def test_custom_iou_thresholds(synthetic):
    def tweak(p):
        p.iouThrs = np.linspace(0.3, 0.9, 7, endpoint=True)

    assert_bit_identical(
        run_reference(synthetic[0], synthetic[1], "bbox", tweak),
        run_ours(synthetic[0], synthetic[1], "bbox", tweak),
        "custom iouThrs",
    )


def test_image_subset(synthetic):
    def tweak(p):
        p.imgIds = sorted(p.imgIds)[:40]

    assert_bit_identical(
        run_reference(synthetic[0], synthetic[1], "bbox", tweak),
        run_ours(synthetic[0], synthetic[1], "bbox", tweak),
        "image subset",
    )


def test_category_subset(synthetic):
    def tweak(p):
        p.catIds = sorted(p.catIds)[:3]

    assert_bit_identical(
        run_reference(synthetic[0], synthetic[1], "bbox", tweak),
        run_ours(synthetic[0], synthetic[1], "bbox", tweak),
        "category subset",
    )


def test_no_detections(synthetic, tmp_path):
    """Every category present in ground truth but nothing predicted.

    Recall must be 0 and precision 0 — not the -1 "category absent" sentinel,
    which would silently drop those categories out of the mAP average.
    """
    gt_path, _ = synthetic
    empty = tmp_path / "empty_dt.json"
    empty.write_text(json.dumps([]))
    gt = ufc.COCO(str(gt_path), verbose=False)
    dt = gt.loadRes([])
    ev = ufc.COCOeval(gt, dt, "bbox", print_function=lambda *_: None)
    ev.run()
    assert float(ev.stats[0]) == 0.0
    assert float(ev.stats[8]) == 0.0


def test_all_scores_tied(synthetic, tmp_path):
    """Every detection at the same score.

    This is the worst case for tie-breaking: the entire ordering is decided by
    the stability of the sort, so any instability shows up immediately.
    """
    gt_path, dt_path = synthetic
    dets = json.loads(dt_path.read_text())
    for d in dets:
        d["score"] = 0.5
    tied = tmp_path / "tied_dt.json"
    tied.write_text(json.dumps(dets))
    assert_bit_identical(
        run_reference(gt_path, tied, "bbox"),
        run_ours(gt_path, tied, "bbox"),
        "all scores tied",
    )


@pytest.mark.parametrize("iou_type", ["bbox", "segm"])
def test_default_result_loading_preserves_bbox_and_segmentation_metrics(synthetic, iou_type):
    """Default loading must save allocations without changing metrics.

    The default skips storing the four-corner polygon that
    pycocotools materialises for box-only results; the evaluator rasterises the
    box itself instead. If that rasterisation is not the same mask, segm AP
    moves — so this compares against pycocotools with the polygon present, not
    merely against ourselves without it.
    """
    gt_path, dt_path = synthetic
    ref = run_reference(gt_path, dt_path, iou_type)

    gt = ufc.COCO(str(gt_path), verbose=False)
    dt = gt.loadRes(str(dt_path))
    assert "segmentation" not in next(iter(dt.anns.values()))
    ev = ufc.COCOeval(gt, dt, iou_type, print_function=lambda *_: None)
    ev.run()
    assert_bit_identical(ref, ev, f"default result loading/{iou_type}")


def test_detection_only_category_keeps_diagnostics(tmp_path):
    gt = {"images": [{"id": 1}], "categories": [{"id": 1}, {"id": 2}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "area": 9,
                           "bbox": [0, 0, 3, 3], "iscrowd": 0}], "info": {}}
    dt = [{"image_id": 1, "category_id": 2, "score": score, "bbox": [0, 0, 3, 3]}
          for score in (0.4, 0.9, 0.9)]
    gt_path, dt_path = tmp_path / "gt.json", tmp_path / "dt.json"
    gt_path.write_text(json.dumps(gt))
    dt_path.write_text(json.dumps(dt))
    reference = run_reference(gt_path, dt_path, "bbox")
    for store in (False, True):
        actual = run_ours(gt_path, dt_path, "bbox", store_eval_imgs=store)
        assert_bit_identical(reference, actual, "one-sided categories")
        if store:
            for a, b in zip(reference.evalImgs, actual.evalImgs):
                for field in ("dtIds", "dtScores", "dtIgnore", "dtMatches", "gtIgnore"):
                    np.testing.assert_array_equal(a[field], b[field])


def test_eval_imgs_shape_matches_reference(synthetic):
    """``evalImgs`` is opt-in, but when asked for it must match upstream."""
    gt_path, dt_path = synthetic
    ref_ev = run_reference(gt_path, dt_path, "bbox")
    our_ev = run_ours(gt_path, dt_path, "bbox", store_eval_imgs=True)
    assert len(ref_ev.evalImgs) == len(our_ev.evalImgs)
    for i, (a, b) in enumerate(zip(ref_ev.evalImgs, our_ev.evalImgs)):
        if a is None or b is None:
            assert a is None and b is None, f"evalImgs[{i}] presence differs"
            continue
        assert list(a["dtIds"]) == list(b["dtIds"]), i
        assert list(a["gtIds"]) == list(b["gtIds"]), i
        np.testing.assert_array_equal(a["dtMatches"], b["dtMatches"], err_msg=str(i))
        np.testing.assert_array_equal(a["gtMatches"], b["gtMatches"], err_msg=str(i))
        np.testing.assert_array_equal(a["dtIgnore"], b["dtIgnore"], err_msg=str(i))
        np.testing.assert_array_equal(a["gtIgnore"], b["gtIgnore"], err_msg=str(i))
