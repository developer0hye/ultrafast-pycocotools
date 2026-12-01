# Engine, compact loader, sweep and mask-encoding optimizations (0.1.19 vs 0.1.18)

Measured on Apple M2 (macOS arm64, Darwin 27.2.0, CPython 3.12.13, NumPy 2.5.5,
pycocotools 2.0.11). Both builds are local `maturin develop --release --locked`
source builds from `v0.1.18` (`bf806da`) and the `perf/v0119-optimizations`
candidate before the version bump.

## Summary of changes

- **Compact file loading (`compact.rs`, `pose_numbers.rs`):** strict,
  allocation-free `parse_record_fast` with shared exact Clinger decimal parsing
  (`scan_clinger_at`, `<= 18` digits and `mantissa <= 2^53`), 8-byte SWAR RLE
  string scanning with 2-bit tagged `SegmSpan` offsets, parallel chunking for
  both GT and detection files >= 4 MiB, lazy GT ID deduplication, unrolled
  `(x, y, v)` keypoint triplet decoding, and single-pass `decode_polygons_into`
  with per-thread scratch reuse in `span_masks`. Any non-standard record or
  syntax falls back to `serde_json`.
- **Evaluation engine (`group.rs`, `eval.rs`, `rle.rs`):** category-first
  `Grouping::build_by_category`, compact per-detection outcome tags
  (`DET_ALL_IGNORED` / `DET_ALL_FP` / `DET_ALL_TP` / mixed offset), `u64`
  bitmask matching when `g_n <= 64`, single-pass fused `accumulate_area` across
  all `maxDets` limits, integer-key `build_order`, dynamic unit splitting in
  `outcomes_on` for low-group (`useCats=False`) runs, per-thread `SEGM_ARENA`
  (capped at 1M runs) feeding fused `rle_iou_views_above` and incremental
  `bbox_and_area_slice`, and 5-step / vertical-edge fast paths in
  `rle_fr_poly_into`.
- **Best-F1 sweeps and batches (`metrics.rs`, `batch.rs`):** 16-byte
  `PackedEntry` representation for `t_n <= 16` without `-0.0`, branchless
  multi-threshold micro sweep with division-free pruning, `dirty`-batched macro
  sweep with online pruning, fused parallel `summarize` counting, and
  stack-allocated `Shape` + direct `(n, 4)` `f64`/`f32` box reading in
  `batch.rs`.
- **Mask encoding & Python indexing (`mask.rs`, `rle.rs`, `lib.rs`):**
  branchless mixed-block `RleEncoder`, 1/2-byte delta fast paths in
  `encode_counts_to_string` and `decode_counts_into`, 16x8 L1-tiled C-order
  streaming (`encode_c_planes`), direct strided pointer streaming, Rayon
  parallelism for multi-mask stacks, `SlotMap` dense ID tables, and fast
  `PyDict`/`PyInt` paths in `prepare_bbox_results` / `index_annotations`.

## End-to-end COCO-scale synthetic file evaluation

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

- `cargo test -p ufcoco-core --release`: 94 passed (includes independent
  reference tests for RLE encode/decode/`rle_iou_views_above`, `accumulate_area`,
  `> 64` GT matching, and packed-vs-fallback sweeps up to `n = 20,000`).
- `cargo test -p ufcoco-py --release --test pose_numbers`: 7 passed (including
  100,000+ seeded bit-exact decimal tests).
- `pytest -q`: 584 passed, 32 skipped (COCO val2017, LVIS fixture and upstream
  framework tests run in GitHub Actions CI).
- Synthetic input SHA-256 hashes (`bench/data/synth/`):
  - `instances_gt.json`: `f655b61da96ecaff7ffcd891f9958d3122828ffa54a205cbe3fb6df2c765d818`
  - `detect_dt.json`: `53ebd91c4c80befa09dd79ad058ffdeefa2f805000e3bb6c2906f143f3e246b2`
  - `segment_dt.json`: `0ba17fd93eb7fb0b59e9fc6870d993fd79e978ce08718b0f9e7bacc2861b2615`
  - `keypoints_gt.json`: `26f5a89b2886b0cc2e8ea943da4e06dbfec2b51a93c37d967f640cf8c9b5d369`
  - `pose_dt.json`: `ae0a3c05af259d4d56712a35ac5c8b02020f490773919c1b420b8877afd1f4d4`
- Note: These timings are from Apple M2 synthetic COCO-scale files and the
  in-repo microbenchmarks. Full COCO val2017 and Linux x86-64 CI performance
  gates are verified in the pull request's CI run.
