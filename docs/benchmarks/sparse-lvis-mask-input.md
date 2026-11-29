# Sparse LVIS curves and COCO mask input

The release builds compare 0.1.17 (`beb7c40`) with `f761eed` on Apple M2 (macOS arm64, CPython 3.15 and NumPy 2.5.5) and Intel i5-10400 (Linux x86-64, CPython 3.12 and NumPy 2.4.4). Both evaluate on CPU. Each cell shows the median of six fresh processes per build. Build order and thread order alternate each round.

COCO bbox, segm and keypoints use all 5,000 val2017 images. Boundary uses the 93-image fixture. The 100-image LVIS example contains ground truths in 190 of 1,230 requested categories. Category density affects the gain. The engine keeps its dense path for diagnostics and when more than half the categories are occupied.

## Loading files through summary

| Host | Task | Threads | Wall ms, base → candidate | Change | CPU ms | Peak RSS MB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M2 | bbox | 1 | 457.0 → 458.3 | +0.3% | 456.9 → 458.3 | 266.6 → 266.5 |
| M2 | bbox | 2 | 273.9 → 276.2 | +0.9% | 446.7 → 449.4 | 288.2 → 289.4 |
| M2 | segm | 1 | 1817.1 → 1695.3 | -6.7% | 1813.8 → 1695.0 | 571.4 → 570.9 |
| M2 | segm | 2 | 975.8 → 901.1 | -7.7% | 1751.7 → 1618.5 | 601.3 → 600.8 |
| M2 | keypoints | 1 | 477.7 → 472.2 | -1.2% | 475.1 → 471.8 | 255.6 → 255.5 |
| M2 | keypoints | 2 | 284.1 → 272.6 | -4.0% | 460.8 → 453.5 | 256.6 → 256.3 |
| M2 | boundary | 1 | 135.2 → 135.0 | -0.1% | 135.2 → 135.1 | 60.9 → 60.7 |
| M2 | boundary | 2 | 74.9 → 75.1 | +0.3% | 126.8 → 127.1 | 60.9 → 61.0 |
| M2 | lvis-official-bbox | 1 | 61.3 → 47.8 | -22.1% | 61.3 → 47.8 | 137.2 → 69.9 |
| M2 | lvis-official-bbox | 2 | 54.9 → 41.8 | -23.8% | 61.7 → 48.3 | 138.1 → 71.0 |
| M2 | lvis-official-segm | 1 | 69.3 → 55.7 | -19.6% | 69.0 → 55.9 | 147.3 → 80.1 |
| M2 | lvis-official-segm | 2 | 58.8 → 46.2 | -21.3% | 69.3 → 56.5 | 148.0 → 80.9 |
| M2 | lvis-coco-bbox | 1 | 93.8 → 55.3 | -41.0% | 93.8 → 55.4 | 297.2 → 94.7 |
| M2 | lvis-coco-bbox | 2 | 85.6 → 47.1 | -45.0% | 95.8 → 56.5 | 297.2 → 95.5 |
| M2 | lvis-coco-segm | 1 | 100.9 → 63.1 | -37.4% | 101.0 → 63.3 | 307.4 → 104.9 |
| M2 | lvis-coco-segm | 2 | 89.1 → 51.7 | -42.0% | 102.7 → 64.2 | 307.0 → 105.3 |
| i5-10400 | bbox | 1 | 617.9 → 616.7 | -0.2% | 617.9 → 616.7 | 263.5 → 263.7 |
| i5-10400 | bbox | 2 | 407.2 → 406.6 | -0.2% | 658.8 → 658.6 | 269.0 → 269.4 |
| i5-10400 | segm | 1 | 2428.4 → 2319.4 | -4.5% | 2428.3 → 2319.2 | 562.9 → 562.9 |
| i5-10400 | segm | 2 | 1429.1 → 1372.6 | -4.0% | 2537.3 → 2441.9 | 569.2 → 569.2 |
| i5-10400 | keypoints | 1 | 573.4 → 575.6 | +0.4% | 573.4 → 575.5 | 256.1 → 256.2 |
| i5-10400 | keypoints | 2 | 367.2 → 367.0 | -0.1% | 592.7 → 592.7 | 256.1 → 256.1 |
| i5-10400 | boundary | 1 | 154.6 → 155.0 | +0.2% | 154.5 → 155.0 | 63.5 → 63.5 |
| i5-10400 | boundary | 2 | 95.0 → 95.2 | +0.1% | 161.2 → 161.5 | 63.9 → 64.0 |
| i5-10400 | lvis-official-bbox | 1 | 98.7 → 66.6 | -32.5% | 98.8 → 66.7 | 139.4 → 72.5 |
| i5-10400 | lvis-official-bbox | 2 | 91.5 → 59.6 | -34.8% | 101.6 → 69.6 | 139.7 → 72.8 |
| i5-10400 | lvis-official-segm | 1 | 114.6 → 83.6 | -27.0% | 114.8 → 83.8 | 147.6 → 80.5 |
| i5-10400 | lvis-official-segm | 2 | 101.4 → 69.9 | -31.1% | 118.8 → 87.0 | 147.6 → 80.6 |
| i5-10400 | lvis-coco-bbox | 1 | 162.4 → 80.0 | -50.8% | 162.5 → 80.1 | 299.5 → 97.0 |
| i5-10400 | lvis-coco-bbox | 2 | 153.6 → 72.5 | -52.8% | 166.0 → 84.9 | 299.9 → 97.7 |
| i5-10400 | lvis-coco-segm | 1 | 176.9 → 97.2 | -45.1% | 177.1 → 97.4 | 307.2 → 105.9 |
| i5-10400 | lvis-coco-segm | 2 | 163.2 → 82.1 | -49.7% | 182.1 → 101.2 | 307.4 → 106.0 |

On M2 with two threads, bbox took 2.3 ms longer (+0.9%) and boundary took 0.2 ms longer (+0.3%) in these medians. On Intel the two-thread boundary median also increased slightly. Every measured LVIS workload improved at both checkpoints on both machines.

## Loading files through first access to all curves

This includes obtaining all three public NumPy arrays after summary. Both builds expose identical C-order arrays. Hashing and its temporary buffers start after the memory and time samples. The candidate expands active categories backwards inside each final buffer. These measurements are peak physical process memory (RSS). The implementation still reserves virtual address space for every requested category.

| Host | Task | Threads | Wall ms, base → candidate | Change | CPU ms | Peak RSS MB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M2 | lvis-official-bbox | 1 | 61.3 → 55.6 | -9.3% | 62.3 → 56.6 | 137.2 → 136.8 |
| M2 | lvis-official-bbox | 2 | 54.9 → 49.2 | -10.3% | 62.8 → 56.6 | 138.1 → 137.9 |
| M2 | lvis-official-segm | 1 | 69.3 → 63.2 | -8.7% | 70.0 → 64.3 | 147.3 → 147.0 |
| M2 | lvis-official-segm | 2 | 58.8 → 53.9 | -8.3% | 70.3 → 65.0 | 148.0 → 147.8 |
| M2 | lvis-coco-bbox | 1 | 93.8 → 75.2 | -19.8% | 94.9 → 76.2 | 297.2 → 297.0 |
| M2 | lvis-coco-bbox | 2 | 85.6 → 67.4 | -21.3% | 96.9 → 77.7 | 297.2 → 296.8 |
| M2 | lvis-coco-segm | 1 | 100.9 → 83.2 | -17.6% | 102.0 → 84.3 | 307.4 → 307.3 |
| M2 | lvis-coco-segm | 2 | 89.1 → 71.7 | -19.5% | 103.7 → 85.3 | 307.0 → 306.7 |
| i5-10400 | lvis-official-bbox | 1 | 98.7 → 86.2 | -12.6% | 99.0 → 86.6 | 139.4 → 138.9 |
| i5-10400 | lvis-official-bbox | 2 | 91.5 → 79.2 | -13.5% | 101.8 → 89.3 | 139.7 → 139.2 |
| i5-10400 | lvis-official-segm | 1 | 114.6 → 102.7 | -10.4% | 115.0 → 103.1 | 147.6 → 147.5 |
| i5-10400 | lvis-official-segm | 2 | 101.4 → 89.3 | -11.9% | 119.0 → 106.7 | 147.6 → 147.5 |
| i5-10400 | lvis-coco-bbox | 1 | 162.4 → 134.9 | -17.0% | 162.8 → 135.2 | 299.5 → 299.2 |
| i5-10400 | lvis-coco-bbox | 2 | 153.6 → 127.6 | -16.9% | 166.3 → 140.3 | 299.9 → 299.9 |
| i5-10400 | lvis-coco-segm | 1 | 176.9 → 151.7 | -14.3% | 177.3 → 152.1 | 307.2 → 307.1 |
| i5-10400 | lvis-coco-segm | 2 | 163.2 → 137.4 | -15.8% | 182.3 → 156.7 | 307.4 → 307.2 |

## Predictions already in memory

A separate M2 comparison started with the same ground-truth handle and the same Python list of prediction dictionaries already in memory. Four alternating fresh processes per route measured either Python standard-library `json.dump(predictions, file)` plus file-based evaluation, or direct list-based evaluation. Generating the predictions and loading ground truth were outside both timers. Both routes returned identical curves and stats. This call pattern already works in 0.1.17.

| Task | Write JSON, then evaluate | Evaluate the list |
| --- | ---: | ---: |
| COCO bbox | 4.831 s | 0.544 s |
| COCO keypoints | 5.979 s | 0.189 s |

```python
dt = gt.loadRes(predictions)
ev = COCOeval(gt, dt, "keypoints")  # or "bbox"
ev.run()
```

Callers starting with an existing file can pass the path to `loadRes`. The timings above specifically include serializing a live Python list with the standard-library writer.


## Correctness and inputs

The three complete COCO arrays were compared byte for byte with the saved pycocotools reference on M2. Both LVIS official-mode tasks matched all 13 statistics and the complete precision and recall arrays from the official LVIS reference on the 100-image example. Both hosts matched the released evaluator on summary statistics and full-array digests across all eight workloads at both thread counts. Seeded differential tests cover arbitrary packed category layouts, empty dimensions and fully empty ground truth. The public API tests cover repeated evaluation, writable curves, diagnostics and simultaneous summary and curve readers.

To reproduce, use `bench/ab_builds.py --tasks bbox segm keypoints boundary lvis-official-bbox lvis-official-segm lvis-coco-bbox lvis-coco-segm --threads 1 2 --rounds 6` with the two installed release builds and the [pinned input archive](https://github.com/developer0hye/ultrafast-pycocotools/releases/download/v0.1.7/ultralytics-pr26101-evidence-20260909.tar.gz). The archive SHA-256 is `8c9dd4d1cf3a0a6e1b4e83a49a7b799023756294a2108fc7389efffc5aafa33e`. Its `SHA256SUMS` records each input file. The boundary fixture comes from the measured revision.
