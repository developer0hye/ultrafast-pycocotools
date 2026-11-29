# COCO and LVIS evaluation on Apple M2

The [follow-up measurements on i5-10400 and M2](benchmarks/paired-i5-m2-20261129.md) cover the later batch and matching changes in this performance branch.

Both source builds used rustc 1.98.0, maturin 1.14.1, CPython 3.15.0, NumPy 2.5.5 and
`maturin build --release --locked` on a 16 GB Apple M2 MacBook Air running
macOS 27.2.1. The baseline was release 0.1.16 (`b89b9cf`). The measured
candidate was `b05dab9`, including the polygon scratch buffer change in
`b909d8f`. The measurements cover file loading through summary on a warm
filesystem cache. Each cell is the median of six fresh processes. The two
builds and thread counts alternate order between rounds. Peak RSS covers the
process through summary, before hashing arrays.

| Task | Threads | Wall ms | Wall change | CPU ms | Peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| bbox | 1 | 548.4 → 491.7 | -10.3% | 512.4 → 480.3 | 268.2 → 266.9 |
| bbox | 2 | 296.8 → 284.0 | -4.3% | 487.7 → 466.7 | 291.4 → 288.4 |
| segm | 1 | 2020.5 → 1825.5 | -9.7% | 2012.3 → 1818.4 | 594.3 → 571.2 |
| segm | 2 | 1061.9 → 965.2 | -9.1% | 1917.4 → 1734.1 | 625.5 → 601.1 |
| keypoints | 1 | 508.0 → 474.2 | -6.7% | 504.4 → 473.1 | 256.7 → 255.6 |
| keypoints | 2 | 282.2 → 269.0 | -4.7% | 476.5 → 449.8 | 257.3 → 256.6 |
| boundary | 1 | 4348.1 → 478.9 | -89.0% | 4324.7 → 478.2 | 61.9 → 60.7 |
| boundary | 2 | 2047.0 → 234.2 | -88.6% | 4055.0 → 449.9 | 63.4 → 61.0 |
| lvis-official-bbox | 1 | 74.2 → 60.8 | -18.0% | 73.9 → 60.9 | 137.0 → 137.0 |
| lvis-official-bbox | 2 | 68.1 → 54.2 | -20.4% | 77.7 → 60.9 | 138.1 → 138.1 |
| lvis-official-segm | 1 | 84.3 → 69.7 | -17.3% | 82.8 → 69.3 | 147.5 → 147.2 |
| lvis-official-segm | 2 | 72.6 → 59.2 | -18.4% | 86.6 → 69.6 | 148.2 → 148.0 |
| lvis-coco-bbox | 1 | 119.0 → 95.4 | -19.8% | 118.7 → 95.0 | 297.3 → 297.3 |
| lvis-coco-bbox | 2 | 107.8 → 81.7 | -24.2% | 126.2 → 91.8 | 297.1 → 297.2 |
| lvis-coco-segm | 1 | 126.5 → 101.2 | -20.0% | 126.3 → 101.1 | 307.7 → 307.4 |
| lvis-coco-segm | 2 | 113.5 → 88.6 | -22.0% | 136.2 → 102.1 | 307.3 → 306.9 |

COCO bbox, segm and keypoints used all 5,000 val2017 images with 733,070
YOLO26n boxes, 724,953 masks and 134,663 poses. Boundary used the committed
93-image COCO fixture with 785 ground truths and 780 detections. LVIS used
the 100-image official example with 1,230 categories, its example detections
for bbox and mapped YOLO26n predictions for segm. Official LVIS uses a global
image cap. The COCO-style LVIS protocol applies per-category caps.

At two threads the segmentation process saved 24.4 MB of peak RSS.
The remaining COCO tasks saved 0.7–3.0 MB. LVIS peak RSS moved by less
than 0.5 MB across the measured configurations, including a 0.1 MB increase
for COCO-style boxes at two threads. Median sampled host CPU utilization
was 23.2%.

## Changes and validation

- Matching borrows already sorted detection indices, reads original scores
  when publishing results and reuses ground-truth match flags across
  thresholds. A detection-only cell fills its unmatched outcomes directly.
  A category with no ground truth keeps its initial summary sentinel. The
  diagnostic path still emits its detections and score order.
- Segmentation writes decoded mask references into the final vector in
  parallel. The RLE decoder handles single-character signed deltas directly.
  Mask boxes and areas consume foreground and background runs in pairs.
- Keypoints beyond the per-image cap can validate common arrays of bounded
  decimal numbers in blocks. Exponents, booleans, long tokens and other forms
  use the ordinary decoding path. Retained coordinates use the same float parser.
- Boundary erosion scans each column once with a vertical sliding window and
  horizontal streak counts. It needs one decoded image and one row counter
  per interior row.
- At both thread counts, every byte of the full precision, recall, scores
  and summary arrays for the three COCO tasks matched pycocotools 2.0.11 on
  Apple Silicon. All 36,781 official mask RLEs matched their respective
  pycocotools references on CPython 3.8 and 3.15. Official LVIS precision,
  recall and all 13 statistics matched lvis-api 0.5.3 byte for byte on the
  100-image bbox and segm inputs. For COCO-style LVIS, faster-coco-eval 1.8.1
  matched recall and scores exactly. Maximum precision difference was
  2.22 × 10⁻¹⁶ on 100 bbox images and the 93 annotated mask images.
- For boundary evaluation all 1,565 fixture RLEs matched 0.1.16 and an
  independent OpenCV erosion using the release's rounding rule. At image
  dimensions 375 × 500 and 500 × 375, the default radius is 12.5 pixels.
  This library rounds it to 13. The faster-coco-eval 1.8.1 native boundary
  implementation produced different boundaries for 49 fixture masks at those
  dimensions. A Rust regression test pins the released behavior.

## Reproduce

Download and extract the [input archive](https://github.com/developer0hye/ultrafast-pycocotools/releases/download/v0.1.7/ultralytics-pr26101-evidence-20260909.tar.gz)
(SHA-256 `8c9dd4d1cf3a0a6e1b4e83a49a7b799023756294a2108fc7389efffc5aafa33e`).
Build both revisions with the same interpreter and install their wheels into
separate environments. Run the paired driver from the candidate checkout with
`psutil` installed in the driving environment.

```sh
python bench/ab_builds.py --inputs /path/to/archive/inputs \
  --base /path/to/baseline/bin/python --new /path/to/candidate/bin/python \
  --tasks bbox segm keypoints boundary lvis-official-bbox lvis-official-segm \
          lvis-coco-bbox lvis-coco-segm --rounds 6 --out /path/to/new-output
```

Individual elapsed times, CPU times, peak RSS, source and input hashes and
reference array digests are in the [measurement data](../bench/results/all-evaluation-tasks-m2-20261129.json).
