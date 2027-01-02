# Automated regression checks

[Workflow runs](https://github.com/developer0hye/ultrafast-pycocotools/actions/workflows/ci.yml)
are defined in [ci.yml](../.github/workflows/ci.yml).

The required **CI** job runs on pushes, pull requests, merge groups, a
weekly schedule and manual dispatch. It requires the standard Python matrix,
the free-threaded matrix, the Rust tests, the minimum Rust version check,
the three downstream integration jobs and the paired performance checks.
A failed, cancelled or skipped prerequisite fails this job. The separate
[cargo-deny workflow](../.github/workflows/cargo-deny.yml) checks advisories
against the locked Rust dependencies. Branch protection requires the current
`CI` result on an up-to-date branch and also applies to administrators.
Force pushes to `main` and deletion of `main` are disabled.

## Standard CPython

Each entry builds the checked-out source, imports the extension and reference
packages, and runs the Python suite. These are the development checks. The
[release workflow](publishing.md#build-and-verify) installs and tests each
of the 45 distribution wheels and builds from the source archive separately.

| Runner | NumPy 1 | NumPy 2 |
| --- | --- | --- |
| Linux x86-64 | 3.8, 3.9, 3.12 | 3.12, 3.14 |
| Linux ARM64 | 3.8 | 3.12 |
| macOS Apple Silicon | 3.8 | 3.15 |
| Windows x64 | — | 3.12 |

- Python 3.8 uses pycocotools 2.0.7. Later versions use 2.0.11. On Apple
  Silicon, `uv` provisions Python 3.8.20.
- Tests cover COCO API behaviour, tied scores, crowds, area boundaries,
  masks, custom grids, subclass overrides and determinism across Rayon
  thread counts. The suite compares complete precision, recall, scores and
  summary arrays. It uses the committed COCO subset and a checksum-verified
  100-image LVIS example with `lvis==0.5.3`. Some optional tests require
  full local annotations or additional packages.
- NumPy 2 jobs on macOS and on Linux with Python 3.12 also
  [compare the RLE of every COCO val2017 instance](../scripts/check_coco_masks.py)
  with the reference after verifying the annotation file hash.
- Each entry runs the [synthetic reproduction](reproducibility.md) in memory
  and with compact file inputs. Jobs keep JUnit reports and reproduction logs
  for 14 days, including on failure.
- Linux x86-64 with Python 3.12 and NumPy 2 also checks published hashes
  with NumPy 2.4.4, runs the faster-coco-eval 1.8.0 comparison and LVIS
  protocol tests, and checks CPU tensor inputs with PyTorch 2.13.0.
  The [README wheel comparison](benchmarks/i5-10400-v0121.md) has its own
  package pins and workload.

## Free-threaded CPython

Three dedicated jobs run CPython 3.15t on Linux x86-64, Windows x64 and Apple
Silicon with NumPy 2.5.5, pytest 9.0.2 and pycocotools 2.0.11. On Linux
x86-64 the C reference builds with `-O3 -march=x86-64 -ffp-contract=off`
to match the release reference arithmetic.

The first check imports the extension in an isolated process without a GIL
override. A reference extension can enable the GIL during ordinary test
collection. To keep the concurrency test independent,
[`test_free_threading.py`](../tests/test_free_threading.py) generates
reference arrays and RLE bytes in a parent process and starts a clean
child with runtime warnings treated as errors.

Four workers share read-only inputs but each owns its evaluators. They
test unaligned, reversed and broadcast mask views, batch metrics, file and
dictionary loading, garbage collection and recovery after a failed conversion.
The child checks the GIL before import, after import and during and after
the workload. The suite compares precision, recall, scores and stats by
shape, dtype and bytes. Concurrent mutation of shared inputs is unsupported.

To repeat the checks with 3.15t, build this checkout in a fresh environment.
On Linux x86-64 set the C flags above before installing pycocotools. Leave
`PYTHON_GIL` and `-X gil` unset.

```sh
python -m pip install . numpy==2.5.5 pytest==9.0.2 pycocotools==2.0.11
python -I -Werror::RuntimeWarning -c "import sys; assert not sys._is_gil_enabled(); import ultrafast_pycocotools; assert not sys._is_gil_enabled()"
python -m pytest -q --strict-markers tests/test_free_threading.py
```

## Rust checks

The Rust job tests `ufcoco-core` in debug and release builds and checks pose
decimal conversion against its oracle in release mode. The MSRV job uses
the `rust-version` in [Cargo.toml](../Cargo.toml) (currently 1.83) to run
`cargo check --locked --workspace --all-targets` with Python 3.12.

## Downstream integrations

[The shared workflow](../.github/workflows/upstream-integrations.yml)
installs each project and replaces the published evaluator with a build of
the tested revision. [The build check](../scripts/check_integration_build.py)
verifies the replacement. Required CI pins the revisions in
[ci.yml](../.github/workflows/ci.yml).

| Revision in required CI | Coverage |
| --- | --- |
| RF-DETR 1.14.3 (`d6a8ef5`) | The `ufcoco` backend for boxes and masks, metric lifecycle and two-rank Gloo merge, plus RF-DETR's own metric, callback and trainer tests. |
| Ultralytics integration branch (`45f70fd`) | YOLO26n detection, segmentation and pose on coco8 using both memory and file routes. Checks full arrays and reported results against pycocotools and runs the upstream evaluator test. Weights and datasets have pinned hashes. |
| SAHI 0.12.8 (`80ebdb6`) | Both `sahi coco evaluate` backends, including detection limits, custom thresholds and areas, empty results, exported metrics and SAHI's own parity tests. |

The weekly and manual [upstream canary](../.github/workflows/upstream-canary.yml)
runs the same checks against RF-DETR `develop`, the head of the closed
[Ultralytics PR #26101](https://github.com/ultralytics/ultralytics/pull/26101)
and SAHI `main`. The Ultralytics check exercises the proposed integration
and makes no claim about support in a released Ultralytics package.
The canary is separate from the required PR check. Before publishing, run
it on `main` and investigate any failures.

## Differential tests for numerical parity

Every PR runs 128 polygons, 18 boundary masks and four small datasets for
each of bbox, segm and keypoints per Python matrix entry, plus the JSON cases
in `tests/data/parity_regressions/`. The fixed seed is 26101. Polygon cases
alternate between independent triangles and variations on two real COCO
edges. Each comparison uses the reference installed on that runner, including
pycocotools 2.0.7 on Python 3.8. Boundary masks use a NumPy erosion with zero
padding and the library's positive half-up radius rounding. The evaluation
tests compare every precision, recall, score and summary value byte for byte
on tied detections, crowd regions, one-sided images and multiple detection caps.

[Extended numeric parity](../.github/workflows/numeric-parity.yml) runs daily
at 18:43 UTC on x86-64 Linux and Apple Silicon. Each job runs 4,096 polygons,
180 boundary masks and 80 datasets per evaluation task, plus the replay
corpus. Scheduled runs use the GitHub run ID as the seed across platforms.
Pull requests that touch a path listed in `numeric-parity.yml` also run
the extended profile with seed 26101. Manual runs accept a seed for replay.

On a generated mismatch the test writes the original input before reducing
it, then records the reduced input with the same differing output field.
The JSON also records the seed, case index, platform and package versions.
Download the failure artifact and run the following commands from the checkout
with the recorded reference version and architecture.

```sh
COCO_PARITY_REPLAY=/path/to/failure.json python -m pytest -q tests/test_numeric_parity.py -k test_replay_numeric_case
COCO_PARITY_PROFILE=extended COCO_PARITY_SEED=26101 python -m pytest -q tests/test_numeric_parity.py
```

For a local run, set `COCO_PARITY_OUT` to keep failures in a chosen directory.
Include the reduced JSON's `case` and provenance in
`tests/data/parity_regressions/` with the fix. Both profiles replay every file
in that directory. The ARM64 triangle in the corpus was generated independently
and reproduced a polygon rounding difference in version 0.1.14.

## Paired speed and memory checks

The [performance workflow](../.github/workflows/performance.yml) builds both
revisions with the same release flags, compiler, Python and NumPy on x86-64
Linux and Apple Silicon. Pull requests compare against the base commit.
Pushes and scheduled runs compare against the most recent version tag on the
first-parent history before the tested commit.

Each runner alternates build order over six paired rounds at one and two
Rayon threads. The file benchmarks cover COCO val2017 bbox, segmentation and
pose, the boundary fixture, and bbox and segmentation with both LVIS
protocols. For LVIS, both the summary and the first read of all three public
curve arrays are timed and checked for peak RSS before hashing. The batch benchmarks cover 16 update configurations and 12 best-F1
sweeps with continuous, rounded and identical scores. Complete file output
digests and statistics, and batch result digests, must agree. Raw timings,
peak RSS, digests and build revisions are retained as workflow artifacts.

A workload is flagged when at least five of its six pairs exceed the allowance.
The wall-time allowance is 10% for files, batch update medians, update p90
and sweeps. File peak RSS must increase by both 5% and 4 MB to fail.
Flagged files and sweeps fail the job. For a flagged batch update, run six
fresh pairs of that workload alone at 2,200 repetitions per build with 100
warmups. Three pairs exceeding the same 10% allowance for median or p90
fail the job. Both reports are retained. Changed digests and missing samples
fail immediately. Smaller changes can be seen in the raw data. A separate two-thread test
executes 22,000 reset cycles with three read-only 16-image updates and a
compute per cycle. It checks result and input digests and samples RSS every
2,000 cycles. The median of the last three samples may exceed the median
of the first three by at most 8 MiB.
