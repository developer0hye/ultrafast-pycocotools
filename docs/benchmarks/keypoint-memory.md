# Peak memory for keypoint evaluation

On 5,000 COCO val2017 images with 134,663 YOLO26n-pose detections, streaming
the prediction file reduced median peak RSS from **246.8 to 170.0 MB** in
two-thread source builds. The hotcoco 1.8.0 wheel used **179.2 MB** in the
same experiment. This change is in the source tree after 0.1.22.

## Measurements

| Threads | Build | Wall s | CPU s | Peak RSS MB |
| ---: | --- | ---: | ---: | ---: |
| 1 | hotcoco 1.8.0 wheel | 0.684 | 0.682 | 177.0 |
| 1 | ultrafast 0.1.22 wheel | 0.260 | 0.260 | 247.2 |
| 1 | ultrafast 0.1.22 source | 0.259 | 0.259 | 247.1 |
| 1 | Packed source build | 0.252 | 0.252 | 170.0 |
| 2 | hotcoco 1.8.0 wheel | 0.381 | 0.696 | 179.2 |
| 2 | ultrafast 0.1.22 wheel | 0.194 | 0.265 | 246.8 |
| 2 | ultrafast 0.1.22 source | 0.193 | 0.264 | 246.8 |
| 2 | Packed source build | 0.172 | 0.260 | 170.0 |

Each cell is the median of six fresh processes. Peak RSS is the process
high-water mark in decimal MB. The timer includes reading both files,
indexing, matching, accumulation and summary. Model inference, imports
and verification are outside that timer. These figures apply to passing
the filename to `loadRes`. Creating Python dictionaries first or reading
all public annotations incurs separate allocations.

The packed build used about 31% less memory than the previous source
build at two threads and 5.2% less than hotcoco. Two-thread wall time
fell by 11% versus the matched source build. One-thread wall time and CPU
time changed by less than 3%. The updated unpacker lets the compiler process
multiple characters per instruction on Apple silicon. The measurements
in this table are from Linux x86-64. Other processes were active during
the runs, so small timing differences are inconclusive.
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
and [the packed loader](https://github.com/developer0hye/ultrafast-pycocotools/commit/925ce68a40358a66efcc324c220c1c466fe0bd8b).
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
