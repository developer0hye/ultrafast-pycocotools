# Engine, compact loader, sweep and mask-encoding optimizations (0.1.19 vs 0.1.18)

Paired source-build comparisons between `v0.1.18` (`bf806da`) and the merged
PR #42 optimization commit (`fe9a0b2` / merge `97517c5`, before the version
bump):

1. **Real COCO val2017, boundary and LVIS paired CI runs** (GitHub Actions run
   [`46779006528`](https://github.com/developer0hye/ultrafast-pycocotools/actions/runs/46779006528),
   `ubuntu-26.04` x86-64 and `macos-26-arm64`, CPython 3.12, NumPy 2.4.4,
   `pip install --no-deps --no-build-isolation`, medians of 6 fresh processes
   per build).
2. **Local Apple M2 measurements** (macOS arm64, Darwin 27.2.0, CPython 3.12.13,
   NumPy 2.5.5, pycocotools 2.0.11, `maturin develop --release --locked` source
   builds) on COCO-scale synthetic files, `bench/batch_metrics.py` and
   `bench/mask_encode.py` (measured on PR #42 commit `d6bfc4f` prior to the
   boundary and parallel GT-load follow-up in `fe9a0b2`).

## Summary of changes

- **Compact file loading (`compact.rs`, `pose_numbers.rs`):** strict,
  allocation-free `parse_record_fast` with shared exact Clinger decimal parsing
  (`scan_clinger_at`, `<= 18` digits and `mantissa <= 2^53`, plus 17-digit float
  support), 8-byte SWAR RLE string scanning with 2-bit tagged `SegmSpan`
  offsets, single-pass direct parallel chunking for both GT and detection files
  `>= 4 MiB` (without pre-scanning `"annotations"`), lazy GT ID deduplication,
  unrolled `(x, y, v)` keypoint triplet decoding, and single-pass
  `decode_polygons_into` with per-thread scratch reuse in `span_masks`. Any
  non-standard record or syntax falls back to `serde_json`.
- **Evaluation engine (`group.rs`, `eval.rs`, `rle.rs`):** category-first
  `Grouping::build_by_category`, compact per-detection outcome tags
  (`DET_ALL_IGNORED` / `DET_ALL_FP` / `DET_ALL_TP` / mixed offset), `u64`
  bitmask matching when `g_n <= 64`, single-pass fused `accumulate_area` across
  all `maxDets` limits, integer-key `build_order`, dynamic unit splitting in
  `outcomes_on` for low-group (`useCats=False`) runs (`group_len >= 32`),
  per-thread `SEGM_ARENA` (capped at 1M runs) feeding fused
  `rle_iou_views_above` and incremental `bbox_and_area_slice`, 5-step /
  vertical-edge fast paths in `rle_fr_poly_into`, and active-column decode,
  erosion and `push_zeros` encoding in `rle_to_boundary`.
- **Best-F1 sweeps and batches (`metrics.rs`, `batch.rs`):** 16-byte
  `PackedEntry` representation for `t_n <= 16` without `-0.0`, branchless
  multi-threshold micro sweep with division-free pruning, `dirty`-batched macro
  sweep with online pruning, fused parallel `summarize` counting, and
  stack-allocated `Shape` + direct `(n, 4)` `f64`/`f32` box reading in
  `batch.rs`.
- **Mask encoding & Python indexing (`mask.rs`, `rle.rs`, `lib.rs`):**
  32-bit transition-bitmask mixed-block `RleEncoder` (`trailing_zeros` over
  transitions only), 1/2-byte delta fast paths in `encode_counts_to_string` and
  `decode_counts_into`, 16x8 L1-tiled C-order streaming (`encode_c_planes`),
  direct strided pointer streaming, Rayon parallelism for multi-mask stacks,
  `SlotMap` dense ID tables, and fast `PyDict`/`PyInt` paths in
  `prepare_bbox_results` / `index_annotations`.

## Real COCO val2017, boundary and LVIS paired CI (`fe9a0b2` vs `bf806da`)

All 16 configurations produced identical `precision`, `recall` and `scores`
digests (`digests equal: True`) on both runners.

### `ubuntu-latest` (`ubuntu-26.04` x86-64, median host CPU 17.0%)

| Task | Threads | Wall s, 0.1.18 → 0.1.19 | Change | CPU s, 0.1.18 → 0.1.19 | Peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bbox` | 2 | 0.504 → 0.360 | -28.5% | 0.766 → 0.527 | 274.0 → 271.4 (-0.9%) |
| `bbox` | 1 | 0.737 → 0.494 | -33.0% | 0.737 → 0.494 | 268.5 → 267.7 (-0.3%) |
| `segm` | 2 | 1.599 → 1.200 | -24.9% | 2.693 → 1.953 | 574.1 → 574.6 (+0.1%) |
| `segm` | 1 | 2.629 → 1.923 | -26.9% | 2.629 → 1.923 | 567.7 → 567.7 (-0.0%) |
| `keypoints` | 2 | 0.482 → 0.430 | -11.0% | 0.723 → 0.643 | 261.0 → 261.5 (+0.2%) |
| `keypoints` | 1 | 0.717 → 0.639 | -10.8% | 0.717 → 0.639 | 260.9 → 261.2 (+0.1%) |
| `boundary` | 2 | 0.104 → 0.077 | -25.6% | 0.172 → 0.132 | 68.9 → 69.0 (+0.1%) |
| `boundary` | 1 | 0.156 → 0.110 | -29.7% | 0.157 → 0.110 | 68.3 → 68.3 (+0.0%) |
| `lvis-official-bbox` | 2 | 0.072 → 0.070 | -2.7% | 0.082 → 0.079 | 77.1 → 77.4 (+0.4%) |
| `lvis-official-bbox` | 1 | 0.078 → 0.075 | -4.7% | 0.078 → 0.075 | 76.7 → 77.2 (+0.6%) |
| `lvis-official-segm` | 2 | 0.084 → 0.078 | -6.4% | 0.101 → 0.092 | 85.0 → 85.4 (+0.5%) |
| `lvis-official-segm` | 1 | 0.096 → 0.090 | -5.9% | 0.096 → 0.090 | 84.9 → 85.4 (+0.7%) |
| `lvis-coco-bbox` | 2 | 0.089 → 0.087 | -2.5% | 0.103 → 0.099 | 101.7 → 101.9 (+0.2%) |
| `lvis-coco-bbox` | 1 | 0.099 → 0.095 | -4.1% | 0.099 → 0.095 | 101.5 → 101.6 (+0.1%) |
| `lvis-coco-segm` | 2 | 0.098 → 0.094 | -4.3% | 0.119 → 0.112 | 110.3 → 110.5 (+0.2%) |
| `lvis-coco-segm` | 1 | 0.116 → 0.109 | -5.9% | 0.116 → 0.109 | 109.7 → 110.2 (+0.4%) |

Best-F1 sweeps on `ubuntu-latest` (`750,000 det / 80 cat / 10 IoU`, rounded
scores):

- `macro`: 1T `161.0 → 80.0 ms` (-50.3%, 2.01×), 2T `124.9 → 51.4 ms` (-58.9%, 2.43×)
- `micro`: 1T `97.4 → 44.6 ms` (-54.2%, 2.19×), 2T `88.2 → 31.5 ms` (-64.3%, 2.80×)

### `macos-latest` (`macos-26-arm64`, median host CPU 64.4%)

| Task | Threads | Wall s, 0.1.18 → 0.1.19 | Change | CPU s, 0.1.18 → 0.1.19 | Peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bbox` | 2 | 0.329 → 0.246 | -25.4% | 0.496 → 0.356 | 286.1 → 284.7 (-0.5%) |
| `bbox` | 1 | 0.508 → 0.368 | -27.6% | 0.481 → 0.362 | 270.7 → 268.8 (-0.7%) |
| `segm` | 2 | 1.080 → 0.799 | -26.0% | 1.780 → 1.356 | 591.5 → 590.4 (-0.2%) |
| `segm` | 1 | 1.732 → 1.399 | -19.2% | 1.715 → 1.366 | 579.5 → 575.3 (-0.7%) |
| `keypoints` | 2 | 0.285 → 0.260 | -8.9% | 0.459 → 0.417 | 260.4 → 259.7 (-0.3%) |
| `keypoints` | 1 | 0.528 → 0.473 | -10.3% | 0.478 → 0.445 | 259.0 → 257.2 (-0.7%) |
| `boundary` | 2 | 0.079 → 0.079 | -0.9% | 0.135 → 0.098 | 61.8 → 61.4 (-0.7%) |
| `boundary` | 1 | 0.157 → 0.100 | -36.1% | 0.139 → 0.098 | 62.0 → 61.6 (-0.6%) |

Short 50–80 ms LVIS runs on shared MacCloud runners have higher wall-time
jitter; on `macos-latest`, `lvis-*` tasks ranged from -14.7% to +19.5% wall
(CPU -8% to +4%) while passing the paired gate, and all eight LVIS
configurations improved (-2.5% to -6.4%) on the low-load `ubuntu-latest` runner.
Best-F1 sweeps on `macos-latest` (`750,000 det / 80 cat / 10 IoU`):

- `macro`: 1T `114.1 → 58.5 ms` (-48.8%, 1.95×), 2T `78.8 → 36.0 ms` (-54.3%, 2.19×)
- `micro`: 1T `82.7 → 28.4 ms` (-65.6%, 2.91×), 2T `64.9 → 18.0 ms` (-72.3%, 3.61×)

## End-to-end COCO-scale synthetic file evaluation (Apple M2, `d6bfc4f`)

Medians of 5 fresh processes per build (`bench/data/synth/`, generated at COCO
val2017 scale). Complete `precision`, `recall` and `scores` arrays matched
`v0.1.18` bit for bit on all three tasks:

- `bbox` digests: `precision=c87e3f2f09164b80`, `recall=4162284e1fb22297`, `scores=4c9a250b92166cfa`
- `segm` digests: `precision=c22d73426aea1099`, `recall=88e9d95002022087`, `scores=1e9c3bcd784df1cb`
- `keypoints` digests: `precision=270f8f5c35b4ec45`, `recall=2dfba633817046c7`, `scores=46ec636d05c8de4c`

| Task | Threads | Wall s, 0.1.18 → candidate | Change | CPU s, 0.1.18 → candidate | Peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| bbox | 1 | 0.2866 → 0.1932 | -32.6% (1.48×) | 0.2866 → 0.1926 | 177.3 → 179.6 |
| bbox | 2 | 0.1774 → 0.1194 | -32.7% (1.49×) | 0.2980 → 0.2008 | 194.4 → 197.6 |
| segm | 1 | 0.4615 → 0.3126 | -32.3% (1.48×) | 0.4616 → 0.3117 | 257.1 → 256.9 |
| segm | 2 | 0.2736 → 0.1903 | -30.4% (1.44×) | 0.4793 → 0.3256 | 265.6 → 267.4 |
| keypoints | 1 | 0.2360 → 0.1663 | -29.5% (1.42×) | 0.2361 → 0.1663 | 158.5 → 157.4 |
| keypoints | 2 | 0.1443 → 0.1092 | -24.3% (1.32×) | 0.2416 → 0.1730 | 158.4 → 157.3 |

Peak RSS changed by at most +3.2 MB (+1.6%) on bbox and stayed flat or slightly
lower on segm and keypoints.

## Batch metrics and best-F1 sweeps (`bench/batch_metrics.py`)

`bench/batch_metrics.py --rounds 3 --reps 100 --threads 1,2` (medians in ms):

| Workload | Threads | Wall ms, 0.1.18 → candidate | Change | CPU ms, 0.1.18 → candidate |
| --- | ---: | ---: | ---: | ---: |
| `update/coco/16img/fixed` | 1 | 0.037 → 0.029 | -21.6% | 0.037 → 0.029 |
| `update/detector/64img/fixed` | 1 | 0.331 → 0.293 | -11.5% | 0.331 → 0.293 |
| `update/detector/64img/fixed` | 2 | 0.284 → 0.247 | -13.0% | 0.391 → 0.354 |
| `update/detector/64img/best_f1` | 1 | 0.499 → 0.410 | -17.8% | 0.499 → 0.410 |
| `update/detector/64img/best_f1` | 2 | 0.458 → 0.366 | -20.1% | 0.570 → 0.473 |
| `update/detector/64img/agnostic_10_iou` | 1 | 0.770 → 0.701 | -9.0% | 0.770 → 0.701 |
| `update/detector/64img/agnostic_10_iou` | 2 | 0.770 → 0.508 | -34.0% | 0.770 → 0.795 |
| `sweep/750000det/80cat/10iou/macro` | 1 | 86.412 → 49.521 | -42.7% (1.74×) | 86.413 → 49.521 |
| `sweep/750000det/80cat/10iou/macro` | 2 | 67.133 → 29.610 | -55.9% (2.27×) | 89.530 → 55.224 |
| `sweep/750000det/80cat/10iou/micro` | 1 | 55.745 → 23.580 | -57.7% (2.36×) | 55.745 → 23.581 |
| `sweep/750000det/80cat/10iou/micro` | 2 | 49.516 → 14.068 | -71.6% (3.52×) | 56.730 → 25.593 |
| `sweep/750000det/1203cat/1iou/macro` | 1 | 20.438 → 13.301 | -34.9% (1.54×) | 20.438 → 13.288 |
| `sweep/750000det/1203cat/1iou/macro` | 2 | 20.293 → 11.142 | -45.1% (1.82×) | 20.293 → 15.937 |
| `sweep/750000det/1203cat/1iou/micro` | 1 | 17.347 → 9.720 | -44.0% (1.78×) | 17.351 → 9.720 |
| `sweep/750000det/1203cat/1iou/micro` | 2 | 17.268 → 7.612 | -55.9% (2.27×) | 17.272 → 12.309 |

Every one of the 40 cases in `bench/batch_metrics.py` improved. On 2-thread
`agnostic_10_iou`, CPU time rose slightly (`0.770 → 0.795 ms`) because the
single category now splits across both threads instead of running on one.

## Mask encoding (`bench/mask_encode.py`)

`bench/mask_encode.py --rounds 5 --iterations 10` (medians in ms):

| Case | 1T, 0.1.18 → candidate | 1T Change | 2T, 0.1.18 → candidate | 2T Change |
| --- | ---: | ---: | ---: | ---: |
| `blob_stack` (F-order) | 0.203 → 0.151 | -25.6% (1.34×) | 0.205 → 0.100 | -51.4% (2.06×) |
| `binary_noise` | 1.653 → 0.420 | -74.6% (3.94×) | 1.648 → 0.423 | -74.3% (3.90×) |
| `byte_noise` | 0.726 → 0.553 | -23.9% (1.31×) | 0.722 → 0.549 | -23.9% (1.31×) |
| `alternating` | 0.708 → 0.547 | -22.8% (1.29×) | 0.719 → 0.544 | -24.2% (1.32×) |
| `c_blob_stack` (C-order) | 4.139 → 1.066 | -74.2% (3.88×) | 4.141 → 0.692 | -83.3% (5.98×) |
| `strided_blob_stack` | 0.984 → 0.340 | -65.4% (2.89×) | 0.976 → 0.191 | -80.4% (5.10×) |

## Verification and inputs

- `cargo test -p ufcoco-core --release`: 95 passed (includes independent
  reference tests for RLE encode/decode/`rle_iou_views_above`/`rle_to_boundary`,
  `accumulate_area`, `> 64` GT matching, and packed-vs-fallback sweeps up to
  `n = 20,000`).
- `cargo test -p ufcoco-py --release --test pose_numbers`: 7 passed (including
  100,000+ seeded bit-exact decimal tests).
- `pytest -q`: 584 passed, 32 skipped locally (COCO val2017, LVIS fixture and
  upstream RF-DETR, SAHI and Ultralytics integration tests all passed in CI run
  `46779006528`).
- Synthetic input SHA-256 hashes (`bench/data/synth/`):
  - `instances_gt.json`: `f655b61da96ecaff7ffcd891f9958d3122828ffa54a205cbe3fb6df2c765d818`
  - `detect_dt.json`: `53ebd91c4c80befa09dd79ad058ffdeefa2f805000e3bb6c2906f143f3e246b2`
  - `segment_dt.json`: `0ba17fd93eb7fb0b59e9fc6870d993fd79e978ce08718b0f9e7bacc2861b2615`
  - `keypoints_gt.json`: `26f5a89b2886b0cc2e8ea943da4e06dbfec2b51a93c37d967f640cf8c9b5d369`
  - `pose_dt.json`: `ae0a3c05af259d4d56712a35ac5c8b02020f490773919c1b420b8877afd1f4d4`
- Note: These timings are from Apple M2 synthetic COCO-scale files and the
  in-repo microbenchmarks. Full COCO val2017 and Linux x86-64 CI performance
  gates are verified in the pull request's CI run.
