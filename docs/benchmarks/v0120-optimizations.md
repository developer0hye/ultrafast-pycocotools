# Boundary, keypoint, RLE, score-ordered matching and compact LVIS optimizations (0.1.20 vs 0.1.19)

Paired source-build comparisons between `v0.1.19` (`a480089`) and the merged
PR #44 optimization commit (`f833fb4` / merge `4d02084`, before the version
bump):

1. **Real COCO val2017, boundary and LVIS paired CI runs** (GitHub Actions run
   [`46920615319`](https://github.com/developer0hye/ultrafast-pycocotools/actions/runs/46920615319),
   `ubuntu-latest` x86-64 Python 3.12.16 and `macos-latest` arm64 Python 3.12.10,
   rustc 1.100.0, `pip install --no-deps --no-build-isolation`, medians of 6
   fresh processes per build).
2. **Local Apple M2 release-wheel measurements** (`arm64`, Darwin 27.2.0,
   CPython 3.12.13, NumPy 2.5.5, rustc 1.98.0, identical non-editable release
   wheels built with `maturin build --release --locked`, medians of 3
   interleaved fresh processes per build, including full 5,000-image `boundary`).

## Summary of changes

- **Keypoints loading & decoding (`pose_numbers.rs`, `compact.rs`, `eval.rs`):**
  - 64-byte/16-byte SIMD RFC 8259 validator (`scan_plain_number_array_simd`,
    ARM64 NEON and x86-64 SSE2) for flat non-negative plain decimal arrays
    (`"keypoints"` and GT polygon rings).
  - Rounded-up (`ceil(2^(127-e)/5^k)`) 128-bit `POW5_NEG` table and inline
    Eisel-Lemire converter (`eisel_lemire_neg10`) covering 16–19 digit fractional
    decimals and exact dyadic (`float32`-origin) pose coordinates without
    falling back to `str::parse::<f64>()`, while preserving `BboxNumber`'s strict
    `<= 2^53` integer rejection.
  - Verified-plain coordinate fast path (`decode_verified_plain`,
    `scan_verified_pose_f64`) that skips already-validated finite visibility
    tokens via unrolled SWAR comma search (and skips the final visibility token
    completely), plus `PoseRanges.verified_plain_count` to skip rescanning
    discarded pose rows and `opposing_groups` filtering to skip materializing
    keypoint coordinates for images without GT.
  - Parallel GT keypoint decoding (`parallel_pose_gt`, `decode_gt`) and
    lightweight `compute_oks` (stack-allocated `vars`, pre-compacted visible
    joints, exact IEEE-754 underflow skip for `e >= 746.0` preserving `NaN`).
- **RLE IoU, polygon rasterization & boundary masks (`rle.rs`, `eval.rs`):**
  - Incremental `y` tracking and saturated vertical-bounds exit in
    `bbox_area_total_slice`, peeled first 3 runs in `decode_counts_into`, and
    interval-pair `(zero, one)` intersection with inclusion-exclusion
    (`u = da + ga - i`) and exact `min_i` early abort in `rle_iou_views_above`
    (routing non-canonical inner-zero or mismatched-total RLEs to the exact
    `rle_pair_iou_fallback` loop).
  - Steep-edge `5k+2 <-> 5k+3` crossing jump and in-place delta-encode in
    `rle_fr_poly_into`.
  - Separable 1-bit/pixel 2D box erosion (van Herk horizontal AND + binary-doubling
    vertical shift-AND + direct `trailing_zeros`/`trailing_ones` RLE emission)
    inside `rle_to_boundary_view_into` (standalone `mask.toBoundary` on 5,000
    real COCO GT masks: `339.4 → 38.4 ms`, 8.84× faster).
  - `GeomStore::LazyBoundaries` defers boundary RLE extraction to only those
    non-crowd pairs whose mask IoU can reach the matching floor, cutting full
    COCO val2017 `boundary` peak RSS by ~1.0 GB.
- **Matching, accumulation & grouping (`eval.rs`, `group.rs`, `compact.rs`):**
  - Score-ordered flat matching and accumulation (`ScoreOrder`, linear
    `score_tags`, candidate-only `match_cells` skipping cells with
    `max_iou < floor` while keeping `NaN` sticky, `npig_by_area == 0` skip,
    precomputed `first_pos`).
  - Linear-time per-cell bucketed `detection_geometry_keep` using `desc_key` and
    `select_nth_unstable` instead of a global `O(N log N)` sort over overflowing
    detections.
  - Parallel category grouping in `Grouping::build_by_category`
    (`total >= 32_768 && threads > 1`), consecutive `image_id` lookup caching
    and parallel `CompactBbox::slots` / `instances_from_maps`.
- **Native compact LVIS filtering (`compact.rs`, `_lvis.py`, `cocoeval.py`):**
  - `GroundTruth.ignore` stored in existing struct padding (0 extra bytes),
    `CompactBbox::lvis_gt_info`, `CompactBbox::lvis_filter` (reusing immutable
    JSON bytes and mask spans with preserved 1-based `orig_ids`), and
    `_lvis.collect_compact` so file-backed LVIS evaluations avoid re-parsing JSON
    or materializing Python annotation dictionaries.

## Real COCO val2017, boundary and LVIS paired CI (`f833fb4` vs `a480089`)

All 32 configurations (16 on `ubuntu-latest` x86-64 and 16 on `macos-latest`
arm64) improved in wall and CPU time and produced identical `precision`,
`recall` and `scores` digests (`digests equal: True`).

### `ubuntu-latest` (x86-64, median host CPU 14.4%)

| Task | Threads | Wall s, 0.1.19 → 0.1.20 | Change | CPU s, 0.1.19 → 0.1.20 | Peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bbox` | 2 | 0.249 → 0.229 | -8.1% | 0.376 → 0.354 | 272.5 → 274.5 (+0.7%) |
| `bbox` | 1 | 0.344 → 0.319 | -7.1% | 0.344 → 0.319 | 268.7 → 270.4 (+0.6%) |
| `segm` | 2 | 0.848 → 0.719 | -15.1% | 1.432 → 1.195 | 575.8 → 580.0 (+0.7%) |
| `segm` | 1 | 1.389 → 1.149 | -17.2% | 1.389 → 1.149 | 568.8 → 570.3 (+0.3%) |
| `keypoints` | 2 | 0.282 → 0.165 | -41.3% (1.71×) | 0.430 → 0.217 | 262.5 → 255.3 (-2.7%) |
| `keypoints` | 1 | 0.411 → 0.202 | -50.7% (2.03×) | 0.411 → 0.202 | 262.2 → 255.9 (-2.4%) |
| `boundary` | 2 | 0.050 → 0.021 | -57.6% (2.36×) | 0.083 → 0.027 | 69.8 → 68.7 (-1.6%) |
| `boundary` | 1 | 0.070 → 0.024 | -65.6% (2.91×) | 0.070 → 0.024 | 69.4 → 68.1 (-1.9%) |
| `lvis-official-bbox` | 2 | 0.050 → 0.032 | -36.3% | 0.056 → 0.036 | 78.4 → 73.3 (-6.5%) |
| `lvis-official-bbox` | 1 | 0.052 → 0.033 | -36.1% | 0.052 → 0.033 | 78.2 → 72.9 (-6.8%) |
| `lvis-official-segm` | 2 | 0.059 → 0.035 | -40.7% | 0.070 → 0.042 | 86.4 → 76.0 (-12.0%) |
| `lvis-official-segm` | 1 | 0.066 → 0.039 | -40.5% | 0.067 → 0.040 | 86.4 → 75.6 (-12.5%) |
| `lvis-coco-bbox` | 2 | 0.063 → 0.046 | -27.3% | 0.070 → 0.052 | 102.9 → 98.2 (-4.6%) |
| `lvis-coco-bbox` | 1 | 0.067 → 0.049 | -28.1% | 0.068 → 0.049 | 102.7 → 98.0 (-4.6%) |
| `lvis-coco-segm` | 2 | 0.073 → 0.048 | -34.3% | 0.085 → 0.057 | 111.5 → 100.2 (-10.1%) |
| `lvis-coco-segm` | 1 | 0.080 → 0.053 | -33.4% | 0.081 → 0.054 | 111.3 → 100.0 (-10.2%) |

### `macos-latest` (Apple Silicon arm64, median host CPU 59.0%)

| Task | Threads | Wall s, 0.1.19 → 0.1.20 | Change | CPU s, 0.1.19 → 0.1.20 | Peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bbox` | 2 | 0.249 → 0.212 | -14.7% | 0.338 → 0.306 | 281.1 → 282.4 (+0.5%) |
| `bbox` | 1 | 0.356 → 0.292 | -17.9% | 0.344 → 0.290 | 266.3 → 268.1 (+0.7%) |
| `segm` | 2 | 0.730 → 0.618 | -15.4% | 1.299 → 0.981 | 595.3 → 595.2 (-0.0%) |
| `segm` | 1 | 1.365 → 0.979 | -28.3% | 1.333 → 0.960 | 575.2 → 577.4 (+0.4%) |
| `keypoints` | 2 | 0.243 → 0.108 | -55.6% (2.25×) | 0.401 → 0.163 | 259.9 → 250.2 (-3.7%) |
| `keypoints` | 1 | 0.422 → 0.170 | -59.8% (2.49×) | 0.420 → 0.162 | 257.5 → 249.2 (-3.2%) |
| `boundary` | 2 | 0.056 → 0.015 | -72.7% (3.67×) | 0.096 → 0.018 | 61.3 → 58.9 (-3.9%) |
| `boundary` | 1 | 0.117 → 0.033 | -71.8% (3.55×) | 0.101 → 0.020 | 61.3 → 58.5 (-4.6%) |
| `lvis-official-bbox` | 2 | 0.042 → 0.026 | -39.0% | 0.047 → 0.030 | 69.9 → 64.4 (-7.9%) |
| `lvis-official-bbox` | 1 | 0.049 → 0.030 | -38.7% | 0.049 → 0.030 | 68.7 → 62.9 (-8.4%) |
| `lvis-official-segm` | 2 | 0.052 → 0.027 | -47.8% | 0.056 → 0.032 | 79.6 → 65.7 (-17.5%) |
| `lvis-official-segm` | 1 | 0.075 → 0.032 | -57.6% | 0.057 → 0.032 | 80.1 → 65.6 (-18.1%) |
| `lvis-coco-bbox` | 2 | 0.051 → 0.032 | -36.6% | 0.059 → 0.039 | 95.6 → 90.5 (-5.3%) |
| `lvis-coco-bbox` | 1 | 0.059 → 0.039 | -34.0% | 0.058 → 0.038 | 96.1 → 89.4 (-7.0%) |
| `lvis-coco-segm` | 2 | 0.052 → 0.034 | -34.0% | 0.062 → 0.041 | 104.8 → 90.9 (-13.3%) |
| `lvis-coco-segm` | 1 | 0.086 → 0.046 | -46.5% | 0.068 → 0.039 | 106.0 → 91.2 (-14.0%) |

## Paired Apple M2 results (`a480089` vs `f833fb4`, release wheels)

All 16 configurations produced **100% bit-identical** `precision`, `recall` and
`scores` arrays against `v0.1.19`, and all 7 CI-tracked COCO/LVIS tasks matched
the saved `v0.1.19` macOS CI digests verbatim (`boundary` below is measured on
the full 5,000-image `segment-predictions.json`, whereas CI's `boundary` job
uses a smaller subset).

| Task | Threads | Wall ms, 0.1.19 → candidate | Change | Eval ms, 0.1.19 → candidate | CPU ms, 0.1.19 → candidate | Peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bbox` | 1 | 261.3 → 228.1 | -12.7% | 132.3 → 111.1 (-16.0%) | 261.4 → 228.1 | 266.4 → 268.4 (+0.8%) |
| `bbox` | 2 | 165.6 → 142.5 | -14.0% | 86.5 → 68.7 (-20.5%) | 280.9 → 248.7 | 289.6 → 292.3 (+0.9%) |
| `segm` | 1 | 1043.5 → 766.0 | -26.6% | 806.4 → 541.1 (-32.9%) | 1043.6 → 766.1 | 570.0 → 573.2 (+0.6%) |
| `segm` | 2 | 593.8 → 439.8 | -25.9% | 446.1 → 298.1 (-33.2%) | 1077.5 → 797.2 | 602.4 → 605.6 (+0.5%) |
| `keypoints` | 1 | 352.6 → 137.2 | -61.1% (2.57×) | 215.4 → 67.5 (-68.7%) | 352.7 → 137.2 | 253.5 → 245.2 (-3.3%) |
| `keypoints` | 2 | 208.9 → 91.3 | -56.3% (2.29×) | 125.2 → 42.8 (-65.8%) | 363.8 → 143.1 | 254.5 → 246.6 (-3.1%) |
| `boundary` | 1 | 19456.2 → 1417.2 | -92.7% (13.7×) | 19213.5 → 1186.3 (-93.8%) | 19823.0 → 1417.2 | 1563.5 → 573.4 (-63.3%) |
| `boundary` | 2 | 10181.5 → 772.0 | -92.4% (13.2×) | 10030.0 → 626.1 (-93.8%) | 20278.0 → 1459.2 | 1596.7 → 602.8 (-62.2%) |
| `lvis-official-bbox` | 1 | 39.3 → 22.7 | -42.1% | 25.0 → 11.2 (-55.3%) | 39.3 → 22.8 | 67.5 → 61.9 (-8.3%) |
| `lvis-official-bbox` | 2 | 35.4 → 20.5 | -42.1% | 24.5 → 11.2 (-54.1%) | 41.0 → 24.8 | 67.5 → 63.3 (-6.2%) |
| `lvis-official-segm` | 1 | 44.5 → 25.9 | -41.7% | 33.7 → 15.5 (-54.0%) | 44.6 → 26.0 | 78.8 → 64.0 (-18.8%) |
| `lvis-official-segm` | 2 | 38.2 → 21.5 | -43.5% | 29.0 → 12.7 (-56.3%) | 46.0 → 27.3 | 78.7 → 65.0 (-17.4%) |
| `lvis-coco-bbox` | 1 | 46.0 → 29.2 | -36.4% | 31.7 → 17.6 (-44.6%) | 46.0 → 29.3 | 92.2 → 86.0 (-6.7%) |
| `lvis-coco-bbox` | 2 | 39.7 → 24.7 | -37.9% | 28.8 → 15.3 (-46.9%) | 47.7 → 31.3 | 93.6 → 87.4 (-6.6%) |
| `lvis-coco-segm` | 1 | 50.2 → 32.0 | -36.3% | 39.5 → 21.5 (-45.4%) | 50.3 → 32.1 | 103.6 → 88.8 (-14.3%) |
| `lvis-coco-segm` | 2 | 42.7 → 26.1 | -39.0% | 33.5 → 17.2 (-48.7%) | 52.6 → 33.9 | 103.3 → 89.4 (-13.5%) |

### What got worse or did not move

- Peak RSS rose slightly on `bbox` (+2.0 to +2.7 MB, +0.9%) and `segm` (+3.2 MB,
  +0.6%) due to `ScoreOrder` flat arrays and `GroundTruth` / `PoseRanges`
  metadata; `keypoints`, `boundary` (-994 MB) and all four LVIS tasks lowered
  peak RSS.
- `batch_metrics.py` (best-F1 sweeps and per-batch updates) was not targeted by
  this change and stays unchanged.
- Non-canonical RLEs containing internal zero-length runs, unsorted `max_dets`,
  files `>= 4 GiB` without 32-bit `segm` spans, and non-plain JSON numbers
  (negatives, exponents, `> 255`-byte tokens) continue to use the existing
  fallback paths with identical results.

## Input hashes and verified array digests

Input SHA-256 checksums:

- `instances_val2017.json`: `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`
- `detect-predictions.json`: `950756817cbaf3442e766a787852729cbb5dd6781a242117c36d6a9dbac7c4be`
- `segment-predictions.json`: `5299053c37b1621e2c819ab23800ad43960983afd89e9a480a5ae46342c182de`
- `person_keypoints_val2017.json`: `788e2dae83c86bd547be7fab269d6399df5671063d29a61360cdb2cc370d2b14`
- `pose-predictions.json`: `15701515f2a27a5e3ca5db903ae0997360728c375739b12b1c198e460c83b885`
- `lvis_gt_100.json`: `f32e54e92c8d1f4fe8f788dc3fa31f3e7dc232962141035f5deabb163d2852a3`
- `lvis_dt_100.json`: `160308634f9026ec1ac7df52fb5a65a1bf08d74b0835b1645b2cd47aff4816e4`
- `lvis_yolo26n_seg_100.json`: `a13592867ed885b25e636b308780c54144370535379e7a1cd593d7e3cead5f5d`

Output SHA-256 prefixes (identical between `v0.1.19` and candidate at 1T and 2T):

- `bbox`: `precision=3301119865a9510a`, `recall=fbcb1dc9f009839e`, `scores=d7f0942b19ce28a3`
- `segm`: `precision=91fd10baa35f91af`, `recall=c6b629ae39352057`, `scores=c2101caf3eb9e2dd`
- `keypoints`: `precision=1de2eae8c54a8c87`, `recall=ecb41c9ed31cacee`, `scores=8bc12df8da30fb4b`
- `boundary` (full val2017): `precision=d4fd21d3a200b320`, `recall=9eaab2269005f2de`, `scores=cc9475d4281ed18b`
- `lvis-official-bbox`: `precision=768a150c9909a762`, `recall=bca66e40b6bff450`, `scores=ee6c2238dac3e5a8`
- `lvis-official-segm`: `precision=1265910cb7724541`, `recall=99ab05e4c5bfff04`, `scores=29dfd7e0b799f237`
- `lvis-coco-bbox`: `precision=c11c1e17e5dee515`, `recall=d38878eb55c10949`, `scores=63e25768267a466b`
- `lvis-coco-segm`: `precision=37ba603b2c255716`, `recall=8fdbc970f07c3958`, `scores=8d62ee6dd5c36327`
