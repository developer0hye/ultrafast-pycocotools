# Mask encoding and evaluator costs in 0.1.22

[PR #49](https://github.com/developer0hye/ultrafast-pycocotools/pull/49)
is included in 0.1.22. The baseline has the same evaluator code as the [0.1.21 tag](https://github.com/developer0hye/ultrafast-pycocotools/releases/tag/v0.1.21).
This report measures the effect of changing the source at a fixed Python
version and thread count. The [wheel comparison](i5-10400-v0121.md) and
[free-threading experiment](free-threading.md) answer separate questions.

For a single binary mask in C order, the public encoder improved by **10.77–11.09×** on a sample of 256 real objects. Fortran-order masks already ran in about 23 microseconds. Faster mask encoding does not directly accelerate evaluation of JSON files that already contain compressed RLE.

On the complete 5,000-image validation set, all three tasks improved. On free-threaded Python with two Rayon threads the wall time fell by **12.3% for detection, 11.0% for segmentation and 4.5% for keypoints**. The tenfold target remains open for complete evaluations. These numbers compare source builds on one host.

## Changes

Profiling with `bench/profile_tasks.py` and `bench/profile_engine.py` showed that detection and pose spent most time loading the prediction file. Segmentation also spent substantial time rasterising ground truth and evaluating mask overlaps.

- The compact loader recognises a common JSON record prefix and short decimals. Unrecognised layouts still use the general parser. On supported x86-64 CPUs the coordinate validator checks 64 bytes using two AVX2 vectors and the same grammar.
- The rasteriser starts a worker only when it can overlap a second chunk with the first. Compact inputs, boxes and keypoints no longer wait for an empty queue. Tiny mask groups reuse one polygon scratch buffer.
- A contiguous C-order plane can be scanned as two streams one row apart. Each changed byte identifies a vertical run boundary. Column boundaries still compare to the previous column's final pixel. Dense columns fall back to tiled transposition. Fortran planes use adjacent byte comparisons. Dense short runs have a byte-packed path.
- The polygon converter maps exact grid crossings to integer coordinates. Edge interpolation retains platform-specific rounding. The mask decoder expands groups of single-byte COCO deltas using two independent parity chains.

## Complete evaluation

Medians in milliseconds, including file input, evaluation, accumulation and summary. CPU sums all threads. RSS is peak resident memory in decimal MB. Each pair is baseline → candidate. The speedup is the ratio of the median wall times.

| Python | Rayon | Task | Wall ms | CPU ms | Peak MB | Speedup |
|---|---:|---|---:|---:|---:|---:|
| 3.12 | 1 | bbox | 404.6 → 350.9 | 404.6 → 351.0 | 261.9 → 261.9 | 1.15× |
| 3.12 | 1 | segm | 1461.0 → 1295.7 | 1460.9 → 1295.6 | 561.7 → 561.7 | 1.13× |
| 3.12 | 1 | keypoints | 273.4 → 253.2 | 273.4 → 253.2 | 247.0 → 247.0 | 1.08× |
| 3.12 | 2 | bbox | 276.0 → 244.0 | 441.7 → 378.9 | 265.7 → 265.7 | 1.13× |
| 3.12 | 2 | segm | 885.6 → 792.4 | 1510.4 → 1330.6 | 571.2 → 571.1 | 1.12× |
| 3.12 | 2 | keypoints | 199.7 → 192.3 | 282.6 → 265.1 | 246.9 → 246.9 | 1.04× |
| 3.15t | 1 | bbox | 441.5 → 364.9 | 441.1 → 365.0 | 273.7 → 273.9 | 1.21× |
| 3.15t | 1 | segm | 1538.0 → 1390.8 | 1537.4 → 1390.9 | 575.3 → 575.1 | 1.11× |
| 3.15t | 1 | keypoints | 300.3 → 257.8 | 300.1 → 257.8 | 258.8 → 258.7 | 1.16× |
| 3.15t | 2 | bbox | 288.1 → 252.8 | 460.0 → 392.9 | 277.8 → 277.8 | 1.14× |
| 3.15t | 2 | segm | 942.4 → 838.4 | 1585.7 → 1398.3 | 584.6 → 584.7 | 1.12× |
| 3.15t | 2 | keypoints | 207.8 → 198.4 | 296.2 → 274.7 | 258.3 → 258.2 | 1.05× |

Peak RSS changed by less than 1 MB in each comparison. The smallest wall improvement was the two-thread keypoint task. Process scheduling also affects these timings. Median system CPU utilisation during the file runs was 12.7% on 3.12 and 32.65% on 3.15t. Compare the two builds within each row.

## Individual operations

Each cell shows median wall / CPU microseconds per call, with the same thread count in both builds. The COCO rows average the same 256 masks per process. The stack contains eight 640 × 640 shifted ellipses. Noise inputs use independent pixels in a 512 × 512 Fortran plane. The one-image rows time the private native constructor followed by matching with one category, one threshold and a single ground-truth and prediction pair. They exclude the Python file reader and summary. The raw data also includes constructor-only timings.

| Python | Rayon | Operation | Baseline µs | Candidate µs | Wall speedup |
|---|---:|---|---:|---:|---:|
| 3.12 | 1 | COCO C | 265.37 / 265.36 | 24.17 / 24.17 | 10.98× |
| 3.12 | 1 | COCO Fortran | 22.81 / 22.81 | 22.19 / 22.20 | 1.03× |
| 3.12 | 1 | C stack | 1810.28 / 1810.32 | 813.49 / 813.63 | 2.23× |
| 3.12 | 1 | 10% noise | 248.14 / 248.17 | 189.63 / 189.66 | 1.31× |
| 3.12 | 1 | 50% noise | 388.80 / 388.84 | 144.55 / 144.54 | 2.69× |
| 3.12 | 1 | One-image bbox | 34.29 / 40.64 | 5.55 / 5.55 | 6.18× |
| 3.12 | 1 | One-image segm | 44.72 / 62.55 | 6.88 / 6.89 | 6.50× |
| 3.12 | 1 | One-image pose | 33.80 / 40.82 | 6.34 / 6.34 | 5.33× |
| 3.12 | 2 | COCO C | 267.32 / 267.31 | 24.10 / 24.10 | 11.09× |
| 3.12 | 2 | COCO Fortran | 22.58 / 22.59 | 22.07 / 22.07 | 1.02× |
| 3.12 | 2 | C stack | 1089.70 / 2114.13 | 733.74 / 1385.35 | 1.49× |
| 3.12 | 2 | 10% noise | 255.80 / 255.83 | 193.08 / 193.11 | 1.32× |
| 3.12 | 2 | 50% noise | 389.69 / 389.71 | 145.41 / 145.43 | 2.68× |
| 3.12 | 2 | One-image bbox | 33.74 / 40.02 | 5.65 / 5.65 | 5.97× |
| 3.12 | 2 | One-image segm | 47.02 / 82.27 | 6.87 / 6.87 | 6.84× |
| 3.12 | 2 | One-image pose | 33.13 / 40.60 | 6.52 / 6.52 | 5.08× |
| 3.15t | 1 | COCO C | 275.27 / 275.27 | 24.95 / 24.96 | 11.03× |
| 3.15t | 1 | COCO Fortran | 24.01 / 24.02 | 23.61 / 23.62 | 1.02× |
| 3.15t | 1 | C stack | 1788.36 / 1788.65 | 931.75 / 932.00 | 1.92× |
| 3.15t | 1 | 10% noise | 250.12 / 250.17 | 185.90 / 185.93 | 1.35× |
| 3.15t | 1 | 50% noise | 373.01 / 373.06 | 146.19 / 146.24 | 2.55× |
| 3.15t | 1 | One-image bbox | 34.56 / 41.10 | 5.63 / 5.64 | 6.14× |
| 3.15t | 1 | One-image segm | 45.12 / 62.15 | 6.86 / 6.87 | 6.58× |
| 3.15t | 1 | One-image pose | 34.24 / 41.41 | 6.54 / 6.54 | 5.24× |
| 3.15t | 2 | COCO C | 273.40 / 273.40 | 25.40 / 25.40 | 10.77× |
| 3.15t | 2 | COCO Fortran | 24.11 / 24.12 | 22.83 / 22.83 | 1.06× |
| 3.15t | 2 | C stack | 1102.82 / 2134.65 | 749.53 / 1426.86 | 1.47× |
| 3.15t | 2 | 10% noise | 253.59 / 253.64 | 185.31 / 185.35 | 1.37× |
| 3.15t | 2 | 50% noise | 377.78 / 377.80 | 147.06 / 147.11 | 2.57× |
| 3.15t | 2 | One-image bbox | 35.65 / 41.30 | 5.57 / 5.57 | 6.40× |
| 3.15t | 2 | One-image segm | 50.16 / 87.09 | 6.74 / 6.75 | 7.44× |
| 3.15t | 2 | One-image pose | 35.68 / 41.18 | 6.57 / 6.58 | 5.43× |

## Reproduction

The host was an Intel Core i5-10400 running Linux x86-64. The baseline was `00a0b6c3e732802edafb155144521672dc5f5704` and the candidate was `5a389b4d84391675c5b7e63c9e5f70d3b651965f`. Both arms used Rust 1.97.1, maturin 1.15.0 and `maturin build --release --locked --strip`. The Python environments used CPython 3.12.14 with NumPy 2.4.4 or conda-forge CPython 3.15.3t with NumPy 2.5.5. AVX2 was available. Timings on other architectures can differ.

Each configuration used six pairs of fresh processes with alternating order. Benchmark inputs were the [v0.1.7 evidence archive](https://github.com/developer0hye/ultrafast-pycocotools/releases/download/v0.1.7/ultralytics-pr26101-evidence-20260909.tar.gz) used by performance CI. The mask driver sampled without replacement from sorted annotation IDs using seed 9. The driver prepared reference bytes with pycocotools 2.0.11 in a different process so its extension could not enable the GIL in the timed 3.15t workers. Each worker checked the encoded bytes before timing. Both candidate builds also matched separately saved pycocotools 2.0.11 arrays for all three tasks, including the shape, dtype and bytes of precision, recall, scores and stats.

[Raw paired measurements](../../bench/results/evaluation-021)

From the repository root, follow the [wheel comparison setup](i5-10400-v0121.md#reproduce)
through the `uv pip install` step to prepare the archive and the 3.12 driver.
For each source revision above, use a separate checkout and virtual environment.
In that checkout, run `maturin build --release --locked --strip -i /path/to/venv/bin/python`
and install the resulting wheel and the matching NumPy version into that
environment. Use the same interpreter version for both builds. Set `BASE`
and `NEW` to the absolute paths of their respective Python executables.
Use a fresh output directory for each interpreter pair.

```bash
INPUTS="$PWD/ultralytics-pr26101-evidence-20260909/inputs"
driver=.venv-readme/bin/python
"$driver" bench/ab_builds.py --inputs "$INPUTS" --base "$BASE" --new "$NEW" \
  --threads 1 2 --tasks bbox segm keypoints --rounds 6 --out files
"$driver" bench/paired_masks.py "$INPUTS/instances_val2017.json" \
  --base "$BASE" --new "$NEW" --rounds 6 --out masks.json
```

| Input | SHA-256 |
|---|---|
| instances_val2017.json | `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f` |
| person_keypoints_val2017.json | `788e2dae83c86bd547be7fab269d6399df5671063d29a61360cdb2cc370d2b14` |
| detect-predictions.json | `950756817cbaf3442e766a787852729cbb5dd6781a242117c36d6a9dbac7c4be` |
| segment-predictions.json | `5299053c37b1621e2c819ab23800ad43960983afd89e9a480a5ae46342c182de` |
| pose-predictions.json | `15701515f2a27a5e3ca5db903ae0997360728c375739b12b1c198e460c83b885` |

## Correctness and concurrency

The tests in `8321d30` use the same native implementation as the timed build.
Each local Python suite passed 642 tests with 32 skips. Pinned downstream
integrations run in separate CI jobs. The extended numeric and LVIS checks
passed 36 tests with seed 26101.

The concurrency check saves reference results in the parent process. A
clean child process compares all evaluation arrays and mask bytes with four
concurrent callers, shared read-only views, independent evaluator objects,
invalid inputs and forced garbage collection. It checks that the GIL stays
off on 3.15t. Both builds passed three child runs at each of one, two and four
Rayon threads. The test does not cover concurrent mutation of inputs.

Rust AddressSanitizer on Linux x86-64 passed 104 core tests and 12 parser
tests, including unaligned SIMD comparisons and scalar tails. An instrumented
extension passed 242 additional Python tests for masks, free threading,
compact files and reentrant calls. This last run disabled leak detection
for the Python process. Only the isolated child requires the GIL to stay
off because the reference extension enables it in the parent.

To reproduce the Rust checks with a nightly compiler and the Python tests
with a release wheel installed in a free-threaded environment, run

```bash
export PYO3_PYTHON="$(command -v python)"
for threads in 1 2 4; do
  RAYON_NUM_THREADS="$threads" python -m pytest -q tests/test_free_threading.py
done
export RUSTFLAGS="-Zsanitizer=address -Cforce-frame-pointers=yes"
cargo +nightly test --target x86_64-unknown-linux-gnu --release --locked -p ufcoco-core --lib
cargo +nightly test --target x86_64-unknown-linux-gnu --release --locked -p ufcoco-py --test pose_numbers
```
