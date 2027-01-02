# ultrafast-pycocotools

[![CI](https://github.com/developer0hye/ultrafast-pycocotools/actions/workflows/ci.yml/badge.svg)](https://github.com/developer0hye/ultrafast-pycocotools/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ultrafast-pycocotools)](https://pypi.org/project/ultrafast-pycocotools/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/ultrafast-pycocotools)](https://anaconda.org/conda-forge/ultrafast-pycocotools)
[![Python](https://img.shields.io/pypi/pyversions/ultrafast-pycocotools)](https://pypi.org/project/ultrafast-pycocotools/)
[![License](https://img.shields.io/pypi/l/ultrafast-pycocotools)](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/LICENSE)

A drop-in replacement for `pycocotools` that computes COCO-style AP/AR for
object detection, instance segmentation and keypoint detection. Ground-truth
indexing, IoU/OKS matching and precision–recall accumulation run in a
multithreaded Rust core (Rayon), exposed to Python through PyO3.

- **New in [0.1.22](#improvements-in-0122).** Faster mask encoding and COCO
  evaluation for detection, segmentation and keypoints. On a sample of 256
  COCO objects, encoding a single C-contiguous mask was 10.77–11.09× faster
  than in 0.1.21. The full evaluation gains are smaller and shown below.
- **Metric parity.** On [COCO val2017](#benchmarks), `precision`, `recall`,
  `scores` and summary statistics matched pycocotools 2.0.11 byte for byte
  on all three tasks.
- **Performance on main.** The source build at [`bda55b6`](https://github.com/developer0hye/ultrafast-pycocotools/commit/bda55b6a3b176a437a77d8aa0151d53b0e03314d)
  ran **50.7–173.5× faster** and used **71.3–86.1% less peak memory** than
  pycocotools 2.0.11 on an Intel Core i5-10400.
- **Drop-in API.** Use `COCO`, `COCOeval` and `mask` with boxes, instance masks
  and keypoints. The evaluator also supports the LVIS federated protocol.
- **Free-threaded Python.** Since 0.1.21 we support [CPython 3.15t](#free-threaded-python)
  on PyPI and conda-forge.
- **[Per-batch precision, recall and F1](#per-batch-precision-recall-and-f1).**
  Score a batch or accumulate a validation run with the same matching rules as AP.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/developer0hye/ultrafast-pycocotools/main/docs/assets/readme-benchmark-dark.svg?v=bda55b6">
  <img alt="COCO val2017 evaluation time and peak memory for pycocotools, faster-coco-eval, hotcoco and ultrafast-pycocotools built from main at bda55b6" src="https://raw.githubusercontent.com/developer0hye/ultrafast-pycocotools/main/docs/assets/readme-benchmark-light.svg?v=bda55b6">
</picture>

The chart uses [the source build at `bda55b6`](#benchmarks), which includes the
[keypoint memory improvement](#keypoint-memory-after-0122) made after 0.1.22.

**Status:** alpha. Before replacing the reference evaluator in your pipeline,
check parity on your own evaluation parameters and `COCOeval` subclasses.

## Installation

### PyPI

```bash
python -m pip install ultrafast-pycocotools==0.1.22
```

[0.1.22](https://pypi.org/project/ultrafast-pycocotools/0.1.22/) ships wheels
for CPython 3.8–3.15 and 3.15t on Linux x86-64 and ARM64, Intel and Apple
Silicon macOS, and Windows x64. NumPy is the only runtime dependency.
Building from source requires a stable [Rust toolchain](https://rustup.rs/).

### conda-forge

[conda-forge](https://anaconda.org/conda-forge/ultrafast-pycocotools/files)
provides builds for Python 3.11–3.15 and 3.15t on `linux-64`, `osx-64`
and `win-64`. The channel updates separately from PyPI. These commands
select an available 0.1.x build with 3.15t support. For standard CPython
3.15, create a fresh environment with

```bash
conda create -n coco315 -c conda-forge python=3.15 "ultrafast-pycocotools>=0.1.21,<0.2"
conda activate coco315
```

### Free-threaded Python

With an existing CPython 3.15t interpreter, run
`python -m pip install ultrafast-pycocotools==0.1.22`. To create a
free-threaded environment with conda instead, run

```bash
conda create -n coco315t -c conda-forge python-freethreading=3.15 "ultrafast-pycocotools>=0.1.21,<0.2"
conda activate coco315t
```

In a fresh interpreter, check the GIL before and after import. Leave
`PYTHON_GIL` and `-X gil` unset so the check can detect a change.

```python
import sys
assert not sys._is_gil_enabled()
import ultrafast_pycocotools
assert not sys._is_gil_enabled()
```

Use separate `COCO`, `COCOeval` and `DetectionMetrics` instances per worker.
Keep arrays, their backing storage and shared annotations read-only during
calls. Register any process-wide import aliases before starting workers.
Other native modules, including some builds of the reference `pycocotools`,
can enable the GIL on import.

A single evaluation already uses Rayon and releases the GIL during native
matching on standard Python. In a [3.15 vs 3.15t comparison](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/benchmarks/free-threading.md)
on an i5-10400 with four Python workers and two Rayon threads, 256 independent
mask encodes took 67.8 ms on 3.15 and 17.2 ms on 3.15t. Independent bbox and
segmentation evaluations on a 93-image subset sped up by 1.07× and 1.03×.
Measure your own workload before combining Python threads with the shared
Rayon pool.

## Quick start

```python
from ultrafast_pycocotools import COCO, COCOeval

gt = COCO("instances_val2017.json")    # ground-truth annotations
dt = gt.loadRes("detections.json")     # detection results in COCO format
evaluator = COCOeval(gt, dt, "bbox")   # or "segm", "keypoints"
evaluator.run()                        # evaluate() + accumulate() + summarize()

print(evaluator.stats_as_dict)         # AP, AP50, AP75, APs, APm, APl, AR@1, ...
```

For LVIS, pass `lvis_style=True` to apply the federated annotation protocol
(negative and not-exhaustive category lists, 300 detections per image) and the
official metric names (`AP`, `APr`, `APc`, `APf`, `AR@300`, ...). See the
[LVIS guide](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/lvis.md).

### Encode an instance mask

For segmentation predictions, pass a two-dimensional `uint8` mask to
`mask.encode`. A stack shaped `(height, width, count)` returns one RLE
dictionary per plane. For JSON output, convert the compressed bytes to
an ASCII string.

```python
import numpy as np
from ultrafast_pycocotools import mask

plane = np.zeros((480, 640), dtype=np.uint8)
plane[30:80, 20:100] = 1
rle = mask.encode(plane)
np.testing.assert_array_equal(mask.decode(rle), plane)
segmentation = {**rle, "counts": rle["counts"].decode("ascii")}
```

### Use inside an existing framework

If a training or validation framework imports `pycocotools` internally,
register the replacement **before importing that framework**:

```python
from ultrafast_pycocotools import init_as_pycocotools

init_as_pycocotools()  # `import pycocotools` now resolves to ultrafast
```

This patches `sys.modules` for the whole Python process. Call it once before
starting worker threads.

## Benchmarks

### COCO val2017 on main

We built ultrafast from [`bda55b6`](https://github.com/developer0hye/ultrafast-pycocotools/commit/bda55b6a3b176a437a77d8aa0151d53b0e03314d)
and installed the other three evaluators from PyPI. All four read the same
YOLO26n, YOLO26n-seg and YOLO26n-pose predictions for 5,000 images. Wall
time covers loading both JSON files, indexing, matching, accumulation and
summary. Model inference is excluded.

| Task | pycocotools 2.0.11 | faster-coco-eval 1.8.1 | hotcoco 1.8.0 | ultrafast bda55b6 |
| --- | ---: | ---: | ---: | ---: |
| Bounding boxes | 47.752 s · 1,973 MB | 7.029 s · 1,824 MB | 0.560 s · 433 MB | **0.275 s · 274 MB** |
| Segmentation | 56.146 s · 2,245 MB | 17.831 s · 2,694 MB | 1.391 s · 611 MB | **0.869 s · 578 MB** |
| Keypoints | 10.524 s · 619 MB | 4.727 s · 618 MB | 0.380 s · 181 MB | **0.207 s · 178 MB** |
| Exact arrays and stats | Reference | 1 of 3 | 3 of 3 | 3 of 3 |

Each cell gives the median wall time and peak process memory (RSS) from
six fresh processes on Linux with an Intel Core i5-10400, CPython 3.12.14
and two threads per native pool. The reference pycocotools runs single-threaded.
The last row counts tasks with byte-identical arrays and summary statistics.
The largest difference for faster-coco-eval was 2.22 × 10⁻¹⁶ in `precision`.

[CPU time, ranges and method](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/benchmarks/i5-10400-bda55b6.md)
· [All samples](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/bench/results/readme-i5-bda55b6/summary.json)
· [0.1.21 wheel comparison](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/benchmarks/i5-10400-v0121.md)
· [Other reports](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/benchmarks/README.md)

### Keypoint memory after 0.1.22

Passing the prediction filename to `loadRes` lets the new loader stream
keypoints. In a separate experiment with matched two-thread source builds,
median peak RSS fell from **246.8 MB to 170.0 MB**. The chart uses the
four-library run above, where ultrafast used **177.6 MB** and hotcoco used
**180.7 MB**. The published 0.1.22 wheel predates this change.
[Keypoint measurements and supported inputs](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/benchmarks/keypoint-memory.md)

### Improvements in 0.1.22

[PR #49](https://github.com/developer0hye/ultrafast-pycocotools/pull/49)
is included in 0.1.22. The following measurements compare release-mode
source builds before and after that change on the same i5-10400. For complete evaluations
on CPython 3.15t with two Rayon threads, the median wall times were

| COCO val2017 task | 0.1.21 code | 0.1.22 code | Time saved |
| --- | ---: | ---: | ---: |
| Detection (`bbox`) | 288.1 ms | 252.8 ms | 12.3% |
| Segmentation (`segm`) | 942.4 ms | 838.4 ms | 11.0% |
| Keypoints | 207.8 ms | 198.4 ms | 4.5% |

**Mask encoding** converts a binary mask to COCO run-length encoding (RLE).
On 256 real objects, `mask.encode` ran **10.77–11.09×** faster on single
C-contiguous planes and 1.02–1.06× faster on Fortran-contiguous planes across
the tested Python and thread settings. This operation is useful when exporting
instance masks. Evaluation of predictions already stored as compressed RLE
skips this encoding step.
[Source builds, mask layouts and validation](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/benchmarks/evaluation-021.md)

## Used by

- [**RF-DETR**](https://github.com/roboflow/rf-detr): optional `ufcoco`
  backend for bbox and mask mAP during training and validation
  (`TrainConfig.eval_backend="ufcoco"`), merged in
  [roboflow/rf-detr#1449](https://github.com/roboflow/rf-detr/pull/1449) and
  released in RF-DETR 1.11.0.
  [Benchmark](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/rfdetr.md)
- [**SAHI**](https://github.com/obss/sahi): optional backend for
  `sahi coco evaluate` (`pip install "sahi[ultrafast]"`, then
  `--backend ultrafast`), merged in
  [obss/sahi#1452](https://github.com/obss/sahi/pull/1452) and released in
  SAHI 0.12.7.

Proposed integrations under review

[torchvision](https://github.com/pytorch/vision/pull/9666) ·
[TorchMetrics](https://github.com/Lightning-AI/torchmetrics/pull/3500) ·
[SAM 3](https://github.com/facebookresearch/sam3/pull/620) ·
[RT-DETR](https://github.com/lyuwenyu/RT-DETR/pull/689) ·
[DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2/pull/170)

## Compatibility

The public `COCO`, `COCOeval` and `mask` (RLE) APIs are tested against
pycocotools, covering annotation query order, `loadRes`, compressed and
uncompressed RLE, custom `Params` (IoU thresholds, area ranges, `maxDets`),
`iscrowd` handling, score ties and subclass overrides. A few internals
intentionally differ:

- Per-image matching records (`evalImgs`) are not stored by default; pass
  `store_eval_imgs=True` if your code reads them.
- Box-only detections omit the polygon `segmentation` derived from each box;
  pass `derive_segmentation=True` if you read that field.
- `COCO(annotation_dict)` borrows the dictionary instead of deep-copying it, and
  ground-truth annotations are not rewritten in place.

Bit-exactness claims cover the tested inputs and configurations. See the
[compatibility notes](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/implementation-notes.md#drop-in-compatibility).

## Extras

The same matching results provide per-category AP, precision–recall curves,
per-detection TP/FP matches, a confusion matrix, and precision, recall and F1
at a score threshold or at the best-F1 cut. Boundary IoU is available
as an additional evaluation mode (an extension, not a pycocotools metric):

```python
evaluator.per_category_stats()
evaluator.pr_curve(cat_id=1, iou_thr=0.5)
evaluator.matches(iou_thr=0.5)
evaluator.confusion_matrix()
evaluator.detection_metrics(iou_thr=0.5, score_thr="best_f1")
```

See the [implementation notes](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/implementation-notes.md#extensions).

## Per-batch precision, recall and F1

For training and validation loops, `DetectionMetrics` scores batches of
per-image arrays or tensors (or COCO data) with the same matching as AP:

```python
from ultrafast_pycocotools.metrics import DetectionMetrics

metric = DetectionMetrics(iou_thrs=0.5, score_thr="best_f1")  # box_format="xyxy"
for images, targets in loader:
    batch = metric.update(model(images), targets)  # [{"boxes", "scores", "labels"}, ...]
total = metric.compute()  # per_category / micro / macro, and the chosen score_thr
```

- `update()` returns the batch's metrics; `compute()` returns them over every
  batch, bit-identical to one evaluation over all images. Only a category id,
  a score and one byte per IoU threshold are kept per detection, never boxes
  or masks (`batch_results=False` skips the per-batch summary).
- Precision, recall and F1 per category, micro and macro, at any IoU
  thresholds, with every detection, a score threshold, or the score cut that
  maximizes F1 (`score_thr="best_f1"`). Zero denominators give 0.
- Boxes (`xyxy` or `xywh`) or masks, class-aware or class-agnostic. COCO's
  crowd regions are honored, and its area ranges and `maxDets` are optional.
- NumPy arrays, lists and PyTorch tensors; CPU tensors are read in place.
  `COCOeval.detection_metrics()` computes the same metrics after
  `evaluate()`, with that evaluation's parameters.

The 0.1.21 wheel scored NumPy batches of YOLO26n boxes at IoU 0.5 with
one Rayon thread on the same i5-10400. These timings start with arrays in
memory, use `batch_results=False` and include one final `compute()` call.

| Score handling | 16 images | 5,000 images in batches of 16 | Added peak RSS for 5,000 images |
| --- | ---: | ---: | ---: |
| All detections | 0.287 ms | 77.70 ms | 29.2 MiB |
| Best F1 | 0.452 ms | 116.92 ms | 39.7 MiB |

[Batch measurements and method](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/benchmarks/i5-10400-v0121.md#batch-metrics)
· [Historical comparison across libraries with different metric definitions](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/batch-metrics-comparison.md)
· [Design](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/detection-metrics-design.md)

## Development

```bash
git clone https://github.com/developer0hye/ultrafast-pycocotools.git
cd ultrafast-pycocotools
python -m pip install -e ".[test,lvis-test]"
python bench/fetch_lvis_fixture.py
python -m pytest -q
cargo test --locked --release -p ufcoco-core
```

`python bench/reproduce.py quick --out bench/out/quick --verify-published quick`
runs an end-to-end parity check on synthetic data, with no dataset download
or model weights. See the
[reproduction guide](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/reproducibility.md),
[CI](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/ci.md) and
[release process](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/docs/publishing.md).
Documentation, comments and examples are written in English.

## License and credits

[BSD-2-Clause](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/LICENSE).
The evaluation protocol and API follow
[pycocotools](https://github.com/cocodataset/cocoapi) by Piotr Dollár and
Tsung-Yi Lin (BSD-2-Clause). LVIS verification uses the official
[LVIS API](https://github.com/lvis-dataset/lvis-api). Design decisions are in
[DESIGN.md](https://github.com/developer0hye/ultrafast-pycocotools/blob/main/DESIGN.md).
