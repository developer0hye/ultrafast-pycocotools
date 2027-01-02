# Independent calls on CPython 3.15 and 3.15t

[0.1.21](https://github.com/developer0hye/ultrafast-pycocotools/releases/tag/v0.1.21)
ships the free-threaded support measured here. See the
[installation and GIL check](../../README.md#free-threaded-python).
This comparison uses the same extension source for both interpreters.
The [later encoder changes](evaluation-021.md) were measured separately.

Four Python threads encoding 256 independent masks took **17.2 ms on 3.15t**
and **67.8 ms on 3.15** with two Rayon threads, a 3.94× throughput gain.
A single plane stays on the calling thread. Free threading lets several such
calls run at once. The CPU cost stayed close to 68 ms.

The same comparison for independent complete evaluations was **1.07× for
bbox** and **1.03× for segmentation**. Those paths already release the GIL
for the native evaluator and use a shared Rayon pool. Running a single
evaluation on 3.15t gave little benefit. The single-worker batch workload
took 14.5% longer with two Rayon threads. The free-threaded path tracks
NumPy borrows and the two interpreters have different runtime overheads.
This experiment does not separate those costs.

## Method

Both builds used the code in `991e0ad83cd033c45c0478a04fef318e7caab8a3`
(based on `e8b31e7` with the lockfile update `5f54ac2`), Rust 1.97.1 and
maturin 1.15.0 with `build --release --locked --strip`. The host was a
Linux x86-64 Intel Core i5-10400 with 6 cores and 12 logical CPUs.
Both conda-forge CPython 3.15.3 environments used NumPy 2.5.5. No GIL
override was set. Each configuration ran in five fresh processes with
alternating order. Each worker prepared its own inputs and warmed up once
before the timed barrier. CPU time covers all process threads.

Each cell gives median **wall / CPU milliseconds** for a fixed total amount
of work across all workers. Compare rows with the same thread counts.
The four workloads are 16 bbox evaluations, 12 segmentation evaluations,
400 16-image detector batches and 256 calls to encode a single
512 × 512 Fortran-order mask (10% foreground probability, seed 9).
Evaluations include file loading, matching, accumulation and summary on
the 93-image COCO val2017 subset. The batch generator uses seed 0 and 100
predictions per image. No full-dataset speedup is inferred from this sample.

| Python | Rayon | Python workers | bbox | Segmentation | Batch | Mask encode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.15 | 1 | 1 | 207.12 / 206.48 | 262.57 / 260.58 | 72.34 / 72.35 | 62.67 / 62.56 |
| 3.15t | 1 | 1 | 206.69 / 206.21 | 257.80 / 256.21 | 76.25 / 76.11 | 62.56 / 62.56 |
| 3.15 | 1 | 2 | 117.44 / 220.22 | 175.25 / 270.90 | 37.70 / 74.38 | 65.74 / 65.59 |
| 3.15t | 1 | 2 | 113.70 / 216.65 | 174.51 / 269.12 | 41.40 / 82.25 | 32.32 / 64.46 |
| 3.15 | 1 | 4 | 86.71 / 262.78 | 164.52 / 295.79 | 29.05 / 80.75 | 66.10 / 66.17 |
| 3.15t | 1 | 4 | 88.86 / 264.87 | 158.65 / 275.95 | 23.21 / 90.20 | 16.77 / 65.84 |
| 3.15 | 2 | 1 | 190.21 / 219.14 | 203.63 / 270.95 | 58.70 / 78.97 | 63.10 / 63.06 |
| 3.15t | 2 | 1 | 185.34 / 213.98 | 201.85 / 268.34 | 67.23 / 89.36 | 64.14 / 64.15 |
| 3.15 | 2 | 2 | 119.69 / 225.45 | 149.63 / 293.55 | 38.85 / 96.00 | 66.74 / 66.58 |
| 3.15t | 2 | 2 | 117.05 / 229.04 | 140.42 / 283.12 | 44.71 / 98.22 | 32.74 / 65.13 |
| 3.15 | 2 | 4 | 89.54 / 273.30 | 114.77 / 314.25 | 35.07 / 105.87 | 67.84 / 68.09 |
| 3.15t | 2 | 4 | 83.89 / 297.74 | 111.48 / 324.53 | 35.28 / 125.11 | 17.24 / 67.62 |

[Benchmark script](../../bench/free_threading.py) · [Raw samples](../../bench/results/free-threading.json)

```bash
python bench/free_threading.py /path/to/python3.15 /path/to/python3.15t > results.json
sha256sum tests/data/coco_subset_{gt,dt}.json
```

| Input | SHA-256 |
| --- | --- |
| coco_subset_gt.json | `95c3b461ec92847bb457fafbe9b90c3c78e81107b40ddf3e1509926ec2879c32` |
| coco_subset_dt.json | `b697823aeb03b78e50e8557f1f7fb8eead1843ec58f845f91fbc1e65ab685766` |

[The concurrency test](../../tests/test_free_threading.py) saves the complete
precision, recall, scores and stats from pycocotools 2.0.11 in the parent
process. A clean child compares their bytes from four workers on the real
bbox and segmentation subset and a seeded synthetic keypoint dataset.
It also checks shared read-only batch inputs and Fortran, C, reversed and
broadcast mask views. Each worker raises a segmentation error after four
complete rasteriser chunks, triggers garbage collection and verifies that
a fresh evaluator still works. Keeping the
reference in a separate process matters because its native module can
enable the GIL during import. The child checks the GIL state before import,
after import and after evaluation.
