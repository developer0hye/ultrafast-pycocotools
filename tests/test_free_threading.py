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
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    free_threaded = sysconfig.get_config_var("Py_GIL_DISABLED")
    if free_threaded:
        assert not sys._is_gil_enabled()
    import numpy as np
    from ultrafast_pycocotools import COCO, COCOeval, mask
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
    start = Barrier(4, timeout=30)

    def run(worker):
        start.wait()
        for _ in range(3):
            np.testing.assert_array_equal(mask.decode(mask.encode(masks)), masks)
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
