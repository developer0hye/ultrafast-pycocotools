# Benchmarks and validation reports

The [project README](../../README.md#benchmarks) compares the source build after
0.1.22 with three published wheels. Compare numbers within a single experiment. Different
hosts, interpreter builds, inputs and timing boundaries can change the results.

## Current headline

| Question | Report |
| --- | --- |
| How does the source build compare with pycocotools, faster-coco-eval and hotcoco? | [COCO val2017 on an Intel Core i5-10400, commit bda55b6](i5-10400-bda55b6.md) |
| Where are the 0.1.21 wheel results? | [Full COCO val2017](i5-10400-v0121.md) and [batch metrics](i5-10400-v0121.md#batch-metrics) |
| Can independent Python calls run with the GIL disabled? | [Standard 3.15 and free-threaded 3.15t](free-threading.md) |
| How much memory does keypoint evaluation use after 0.1.22? | [Streaming keypoint results and hotcoco comparison](keypoint-memory.md) |
| What changed in 0.1.22? | [Mask encoding, detection, segmentation and pose](evaluation-021.md) |

The earlier four-wheel comparisons for [0.1.12](i5-10400-v0112.md) and
[0.1.11](i5-10400-v0111.md) retain their measured versions and results.

## Evaluation in 0.1.22

[PR #49](https://github.com/developer0hye/ultrafast-pycocotools/pull/49)
compares paired source builds on CPython 3.12 and 3.15t with one and two
Rayon threads. The [individual mask operations](evaluation-021.md#individual-operations)
use 256 real object masks. The [complete evaluations](evaluation-021.md#complete-evaluation)
include file I/O over 5,000 images.

## 0.1.21 and free-threaded Python

- [CPython 3.15 and 3.15t](free-threading.md) compares independent evaluations,
  detector batches and mask encoding with one, two and four Python threads.

## 0.1.20 compared with 0.1.19

- [Boundary, keypoint, RLE, score-ordered matching and compact LVIS optimizations](v0120-optimizations.md) compares 0.1.20 against 0.1.19 across real COCO val2017, boundary and LVIS CI runs (`ubuntu-latest` x86-64 and `macos-latest` arm64) plus local Apple M2 release-wheel measurements (including full 5,000-image `boundary`).

## 0.1.19 compared with 0.1.18

- [Engine, compact loader, sweep and mask-encoding optimizations](v0119-optimizations.md) compares 0.1.19 against 0.1.18 across real COCO val2017, boundary and LVIS CI runs (`ubuntu-latest` and `macos-latest`) plus Apple M2 synthetic, `batch_metrics.py` and `mask_encode.py` measurements.

## 0.1.18 compared with 0.1.17

- [Sparse LVIS curves and COCO mask input](sparse-lvis-mask-input.md) measures both summary-only and full-curve consumers on Intel and Apple Silicon.

## 0.1.17 compared with 0.1.16

- [Paired i5-10400 and Apple M2 results](paired-i5-m2-20261129.md) covers all eight file workloads, NumPy batches and best-F1 sweeps against 0.1.16.

- [COCO and LVIS evaluation on Apple M2](../all-evaluation-tasks.md) compares the performance branch with 0.1.16 across eight evaluation configurations.

## Comparisons with other evaluators

- [hotcoco 1.0.0 comparison (0.1.10)](../benchmark-hotcoco.md): Apple M2 and
  i5-10400, file and list inputs, pool sizes 1 and 2, sampled-score differences.
- [Closing the hotcoco performance gap (0.1.11 source build)](../hotcoco-performance-goal.md)
- [faster-coco-eval comparison (0.1.0)](../faster-coco-eval.md): COCO / YOLO11m
  and Objects365 synthetic workloads.
- [Scaling with input size (0.1.0)](../scaling.md): nested Objects365 subsets up
  to 80,000 images.

## Framework integrations

- [RF-DETR](../rfdetr.md): metric replay with RF-DETR Nano predictions.
- [Ultralytics PR #26101 validation (0.1.7, closed proposal)](../ultralytics-pr26101-validation.md)
  · [Reviewer checklist](../ultralytics-review-checklist.md)
  · [Initial evaluator replacement (0.1.6)](../ultralytics.md)
- [D-FINE-seg](../dfine-seg.md) · [Validator benchmark (0.1.6)](../benchmark-dfine-seg.md)
- [YOLO26n real predictions (0.1.2)](../yolo26.md)
- [LVIS evaluation and integration](../lvis.md)

## Other hosts (synthetic workload)

- [Apple M2 desktop (0.1.6)](../benchmark-apple-m2.md)
- [i5-10400 / RTX 3070 server (0.1.6)](../benchmark-rtx3070.md)
- [Polygon rasterization scratch buffers](../raster-crossing-buffers.md)

## Per-release optimization notes (historical)

These notes measure each change against the previous version. Later releases
include them, so their absolute numbers are superseded by the headline above.

| Version | Report |
| --- | --- |
| 0.1.1 | [Result loading without redundant polygons](../efficiency.md) |
| 0.1.2 | [Native index and metadata loops](../efficiency-v012.md) |
| 0.1.3 | [Compact bbox file loading](../efficiency-v013.md) |
| 0.1.4 | [Rust ownership and buffer improvements](../efficiency-v014.md) |
| 0.1.7 | [Mask encoding optimization](../mask-encoding-optimization.md) |
| 0.1.8 | [Native segmentation/keypoint file evaluation](../nonbbox-optimization.md) · [Mask buffer allocation](../nonbbox-buffer-optimization.md) |
| 0.1.9 | [maxDets storage and LVIS optimization](../maxdets-lvis-optimization.md) |
| 0.1.10 | [Evaluation input boundary fixes](../evaluation-boundary-fixes.md) |
| 0.1.11 | [Pose input storage](../pose-input-optimization.md) · [Parallel pose loading](../pose-parallel-loading.md) |
| 0.1.12 | [Per-task bottleneck optimization](../task-bottleneck-optimization.md) · [NumPy result arrays](../numpy-results.md) |
| 0.1.14 | [Per-batch detection metrics](../batch-metrics-performance.md) · [Comparison with other libraries](../batch-metrics-comparison.md) |

## Reproducing

- [Reproduction guide](../reproducibility.md): synthetic check without
  downloads, Objects365 and public detector predictions, expected hashes.
- [Implementation notes](../implementation-notes.md): design decisions and
  older measurements with different recipes and timing scopes.
