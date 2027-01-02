# Peak memory for keypoint evaluation

On 5,000 COCO val2017 images with 134,663 YOLO26n-pose detections, streaming
the prediction file reduced median peak RSS from **246.4 to 169.4 MB** in
two-thread source builds. The hotcoco 1.8.0 wheel used **178.7 MB** in the
same experiment. This change is in the source tree after 0.1.22.

## Measurements

| Threads | Build | Wall s | CPU s | Peak RSS MB |
| ---: | --- | ---: | ---: | ---: |
| 1 | hotcoco 1.8.0 wheel | 0.871 | 0.870 | 176.6 |
| 1 | ultrafast 0.1.22 wheel | 0.356 | 0.348 | 247.0 |
| 1 | ultrafast 0.1.22 source | 0.349 | 0.347 | 246.9 |
| 1 | Packed source build | 0.348 | 0.337 | 169.6 |
| 2 | hotcoco 1.8.0 wheel | 0.533 | 0.964 | 178.7 |
| 2 | ultrafast 0.1.22 wheel | 0.246 | 0.340 | 246.6 |
| 2 | ultrafast 0.1.22 source | 0.270 | 0.362 | 246.4 |
| 2 | Packed source build | 0.248 | 0.375 | 169.4 |

Each cell is the median of six fresh processes. Peak RSS is the process
high-water mark in decimal MB. The timer includes reading both files,
indexing, matching, accumulation and summary. Model inference, imports
and verification are outside that timer. These figures apply to passing
the filename to `loadRes`. Creating Python dictionaries first or reading
all public annotations incurs separate allocations.

The two-thread build used about 31% less memory than the previous source
build and 5% less than hotcoco. Its median wall time was close to that of
the published ultrafast wheel. CPU time rose by 3.6% versus the matched
source build at two threads. One-thread wall time barely changed. The host
was busy during this run, so small timing differences are inconclusive.
[Samples, versions, input hashes and CPU load](../../bench/results/keypoint-memory.json)
include every timed run.

## Why memory fell

The 154,325,881-byte results file previously stayed in memory throughout
evaluation. The new loader reads 4 MiB at a time. It stores two numeric
characters per byte and shares matching prefixes of consecutive records.
With two threads the owned result snapshot used 76,868,113 bytes.
The annotation columns used 9,157,084 bytes in both builds. The input file
can be changed or deleted immediately after loading.

The [format and fallback rules](../../DESIGN.md#compact-file-inputs)
preserve integer and float types, all numeric digits, signs, metadata and
record order. The evaluator uses the same numeric decoder and OKS math.
Small files, unsupported layouts and non-file inputs keep their existing
paths. A late unsupported row can require a second read.

## Reproduction and checks

Linux x86-64, Intel Core i5-10400, CPython 3.12.14, NumPy 2.4.4, rustc 1.97.1
and maturin 1.15.0. Source builds used `maturin build --release --locked --strip`
on [the 0.1.22 base](https://github.com/developer0hye/ultrafast-pycocotools/commit/f45fe7f3054f0e0cf2a4888ba62fe00b23ac40e6)
and [the packed loader](https://github.com/developer0hye/ultrafast-pycocotools/commit/40f31835199d8413fdf282db37943c66e5ef1d56).
Both have the same package version. The wheel rows use the respective
published packages in a separate environment.

Use the [verified inputs](i5-10400-v0121.md) on a memory-backed filesystem.
Run each environment with `threads` set to 1 and 2 and `impl` set to
`ufcoco` or `hotcoco`. The sample file records the alternating order.

```bash
OPENBLAS_NUM_THREADS=1 python bench/run_impl.py --file-inputs \
  --impl "$impl" --threads "$threads" --iou-type keypoints \
  --gt "$inputs/person_keypoints_val2017.json" \
  --dt "$inputs/pose-predictions.json" --json-out "$output"
```

Separate two-thread runs with `--arrays-out` matched pycocotools 2.0.11
for every build on keypoints. The comparison checked shapes, dtypes and
every byte of `precision`, `recall` and `scores`, plus the summary statistics.
All 48 timed runs matched the reference curve digests and statistics.
The packed build also matched the complete saved reference outputs on
bbox, segmentation and keypoints under standard CPython 3.12 and
free-threaded CPython 3.14 with the GIL disabled.
