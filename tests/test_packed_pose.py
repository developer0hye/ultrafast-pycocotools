"""Streaming keypoint snapshots must have the same semantics as ordinary JSON."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from pycocotools.coco import COCO as ReferenceCOCO
from pycocotools.cocoeval import COCOeval as ReferenceEval
from ultrafast_pycocotools import COCO, COCOeval, _ufcoco


@pytest.fixture(scope="module")
def pose_json():
    # Vary all tail lengths of the 32-byte codec. Include f64-only values,
    # integer and float tokens, negative zero, exponents and JSON whitespace.
    x = 12.000000000000002
    gt = dict(
        images=[dict(id=i, height=64, width=64) for i in (1, 2)],
        categories=[dict(id=7)],
        annotations=[dict(id=1, image_id=1, category_id=7, bbox=[0, 0, 48, 48],
                          area=2304, iscrowd=0, num_keypoints=17,
                          keypoints=[x, 0.1, 2] * 17)],
    )
    records = []
    for i in range(64):
        points = [x if i % 3 else 37.0, 0.1, 2] * 17
        # Exercise every code in the packed alphabet at all byte alignments.
        points[2] = -0.123456789
        points[5] = 1.23456789e+24
        points[-6:] = [-0.0, -1.5e-10, 2, x, 0.1, 3.5e+32]
        record = dict(image_id=1 if i < 48 else 2, file_name="long-name-0000000001.jpg",
                      category_id=7, bbox=[0, 0, 48, 48], score=0.5 if i % 5 else 0.6,
                      keypoints=points, marker=i)
        text = json.dumps(record).replace("e+32", "E+32")
        text = text.replace('"keypoints": [', '"keypoints": [\t\n\r' + ' ' * (i % 32))
        records.append(text.encode())
    # Several read windows, with rows split at non-record boundaries.
    payload = b" \n[" + b", \n".join(records * 128) + b"]\t"
    assert len(payload) > 4 << 20
    return gt, payload


def test_snapshot_and_capped_evaluation(tmp_path, pose_json):
    gt, payload = pose_json
    gp, dp = tmp_path / "gt.json", tmp_path / "dt.json"
    gp.write_text(json.dumps(gt))
    dp.write_bytes(payload)
    source = COCO(gp, verbose=False)
    result = source.loadRes(dp)
    handle = result._compact
    assert handle.snapshot_bytes < len(payload) * 0.65
    dp.unlink()
    expected = json.loads(payload)
    ref = ReferenceCOCO(str(gp))
    reference = ReferenceEval(ref, ref.loadRes(json.loads(payload)), "keypoints")

    def evaluate(cap):
        ev = COCOeval(source, result, "keypoints", print_function=lambda *_: None)
        ev.params.maxDets = [cap]
        ev.evaluate()
        ev.accumulate()
        return tuple(ev.eval[key].tobytes() for key in ("precision", "recall", "scores"))

    answers = {}
    for cap in [1, 20, 37]:
        reference.params.maxDets = [cap]
        reference.evaluate()
        reference.accumulate()
        answers[cap] = tuple(reference.eval[key].tobytes() for key in ("precision", "recall", "scores"))
    caps = [1, 20, 37, 1]
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(evaluate, caps)) == [answers[cap] for cap in caps]
    assert result._compact is handle
    subset = handle.lvis_annotations([2, 1], {7}, {1: {7}, 2: {7}}, 2)
    for row in subset:
        assert row["keypoints"] == expected[row["id"] - 1]["keypoints"]
    assert [row["id"] for row in subset] == [51, 56, 1, 6]

    # Full public reads also recover rows dropped by the maxDets cap.
    actual = result.dataset["annotations"]
    assert len(actual) == len(expected)
    for i, (record, original) in enumerate(zip(actual, expected), 1):
        assert record["id"] == i
        assert {key: record[key] for key in original} == original
    restored = actual[0]["keypoints"]
    assert type(restored[-1]) is float and type(restored[-4]) is int
    assert np.signbit(restored[-6])


def test_late_fallback_and_malformed_input(tmp_path, pose_json):
    _, payload = pose_json
    path = tmp_path / "dt.json"
    # A late nested unknown field needs the ordinary serde loader.
    extra = dict(image_id=1, category_id=7, bbox=[0, 0, 48, 48], score=1.0,
                 keypoints=[1, 2, 3], extra={"keep": True})
    mixed = payload[:-2] + b"," + json.dumps(extra).encode() + b"]"
    path.write_bytes(mixed)
    _, handle = _ufcoco.load_compact_bbox(str(path), results=True)
    assert handle.snapshot_bytes == len(mixed)
    assert handle.annotations()[-1]["extra"] == extra["extra"]
    for invalid in (payload[:-2], payload + b"x", payload[:-2] + b",]",
                    payload[:-2] + b',{"keypoints":[00.1]}]'):
        path.write_bytes(invalid)
        with pytest.raises(ValueError):
            _ufcoco.load_compact_bbox(str(path), results=True)


def test_validation_after_cap_and_window_boundary(tmp_path, pose_json):
    gt, payload = pose_json
    path = tmp_path / "dt.json"
    # A verified numeric array can still have the wrong number of joints.
    # The very last row falls outside the cap and must still fail evaluation.
    bad = dict(image_id=1, category_id=7, bbox=[0, 0, 48, 48], score=-1,
               keypoints=[1, 2, 3])
    path.write_bytes(payload[:-2] + b"," + json.dumps(bad).encode() + b"]")
    source = COCO(gt, verbose=False)
    result = source.loadRes(path)
    assert result._compact.snapshot_bytes < len(payload) * 0.65
    ev = COCOeval(source, result, "keypoints", print_function=lambda *_: None)
    ev.params.maxDets = [1]
    with pytest.raises(ValueError, match="keypoint|triplet|coordinate"):
        ev.evaluate()
