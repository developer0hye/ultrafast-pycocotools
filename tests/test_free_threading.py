"""Run native calls in a clean interpreter, isolated from the reference extension."""
import json
from pathlib import Path
import subprocess
import sys
import sysconfig


def test_parallel_calls(tmp_path, real_coco, synthetic_kp):
    import numpy as np
    from test_eval_parity import run_reference

    # Importing pycocotools._mask can enable the GIL. Only the parent loads it.
    cases = dict(bbox=real_coco, segm=real_coco, keypoints=synthetic_kp)
    for kind, paths in cases.items():
        ref = run_reference(*paths, kind)
        np.savez(tmp_path / f"{kind}.npz", stats=ref.stats,
                 **{k: ref.eval[k] for k in ("precision", "recall", "scores")})
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps(cases, default=str))
    subprocess.run(
        [sys.executable, "-I", "-Werror::RuntimeWarning", str(Path(__file__).resolve()),
         str(manifest)], check=True, timeout=120,
    )


def exercise(manifest):
    import gc
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    free_threaded = sysconfig.get_config_var("Py_GIL_DISABLED")
    if free_threaded:
        assert not sys._is_gil_enabled()
    import numpy as np
    from ultrafast_pycocotools import COCO, COCOeval, mask
    from ultrafast_pycocotools._ufcoco import Evaluator
    from ultrafast_pycocotools.metrics import detection_metrics
    if free_threaded:
        assert not sys._is_gil_enabled()

    cases = json.loads(manifest.read_text())
    oracles = {}
    for kind in cases:
        with np.load(manifest.with_name(f"{kind}.npz")) as arrays:
            oracles[kind] = dict(arrays)

    # Shared read-only inputs exercise concurrent Rust borrows. The reversed
    # byte view exceeds the threshold for Rayon to encode several planes.
    masks = np.random.default_rng(9).integers(0, 2, (160, 140, 4), dtype=np.uint8)[::-1]
    boxes = np.array([[1, 2, 5, 6]], dtype=np.float32)
    labels = np.array([7], dtype=np.int64)
    scores = np.array([0.9], dtype=np.float64)
    for array in (masks, boxes, scores, labels):
        array.setflags(write=False)
    layouts = (masks, np.asfortranarray(masks), np.ascontiguousarray(masks),
               np.broadcast_to(masks[:, :, :1], masks.shape))
    for view in layouts:
        view.setflags(write=False)
    expected_rle = mask.encode(layouts[1])
    repeated_rle = [expected_rle[0]] * masks.shape[2]

    # Fill the rasteriser queue, then raise in the reader after four complete
    # 4096-record chunks. All workers share these immutable input objects.
    ann = dict(id=1, image_id=1, category_id=1, area=4., iscrowd=0,
               bbox=[0., 0., 2., 2.], segmentation=[[0., 0., 2., 0., 2., 2., 0., 2.]])
    invalid = [ann] * (4 * 4096) + [dict(ann, segmentation={})]
    args = ([], {1: (4, 4)}, [1], [1], [.5], [0., 1.], [1, 10, 100],
            [[0., 1e10]], True, "segm", [])
    start = Barrier(4, timeout=30)

    def run(worker):
        start.wait()
        try:
            Evaluator(invalid, *args)
        except ValueError as exc:
            assert "missing 'counts'" in str(exc)
        else:
            raise AssertionError("invalid segmentation was accepted")
        # Force interpreter synchronization while peers may be draining
        # their queues. A new evaluator must still be usable after failure.
        gc.collect()
        Evaluator([ann], *args)
        start.wait()
        for i in range(len(layouts)):
            view = layouts[(i + worker) % len(layouts)]
            encoded = mask.encode(view)
            assert encoded == (repeated_rle if view is layouts[-1] else expected_rle)
            np.testing.assert_array_equal(mask.decode(encoded), view)
            if free_threaded:
                assert not sys._is_gil_enabled()
            result = detection_metrics([dict(boxes=boxes, scores=scores, labels=labels)],
                                       [dict(boxes=boxes, labels=labels)])
            assert result["micro"]["f1"] == 1.0
        for kind, (gt_file, dt_file) in cases.items():
            # Separate evaluators and inputs. Exercise the dictionary reader
            # and its rasteriser queue as well as the compact file path.
            gt = COCO(gt_file if worker % 2 else json.loads(Path(gt_file).read_text()), verbose=False)
            dt = gt.loadRes(dt_file if worker % 2 else json.loads(Path(dt_file).read_text()))
            ev = COCOeval(gt, dt, kind, print_function=lambda *_: None)
            ev.run()
            for key, expected in oracles[kind].items():
                actual = ev.stats if key == "stats" else ev.eval[key]
                assert actual.shape == expected.shape, (kind, key)
                assert actual.dtype == expected.dtype, (kind, key)
                assert actual.tobytes() == expected.tobytes(), (kind, key)
        if free_threaded:
            assert not sys._is_gil_enabled()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))


if __name__ == "__main__":
    exercise(Path(sys.argv[1]))
