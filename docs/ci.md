# Automated regression checks

[Workflow runs](https://github.com/developer0hye/ultrafast-pycocotools/actions/workflows/ci.yml)
are defined in [ci.yml](../.github/workflows/ci.yml).

Every push and pull request runs the full test suite. Weekly and manual runs
also check that a fresh source build still works with current dependencies.
The upstream integration jobs live in
[upstream-integrations.yml](../.github/workflows/upstream-integrations.yml):
`ci.yml` calls them with pinned RF-DETR, Ultralytics and SAHI commits as part of the
required `CI` status, and
[upstream-canary.yml](../.github/workflows/upstream-canary.yml) calls them
weekly with the latest upstream revisions. Both install the upstream project
first and then replace its released ultrafast-pycocotools wheel with a build of
this revision; `scripts/check_integration_build.py` fails the job if that
replacement did not happen or the upstream revision no longer uses ultrafast.
Actions are pinned to commit SHAs, and jobs have read-only repository access.

| Check | Coverage |
|---|---|
| Linux | Python 3.9 / NumPy 1; Python 3.12 / NumPy 1 and 2; Python 3.14 / NumPy 2 |
| macOS and Windows | Python 3.12 / NumPy 2 |
| Rust core | Unit tests in debug and optimized release builds |
| LVIS on every OS | Official 100-image example, bbox/segmentation full precision and recall arrays plus all 13 summary metrics; federated synthetic edge cases |
| Scorer parity | Complete precision, recall, scores and stats arrays; bbox, segmentation and keypoints |
| Edge cases and API | Crowds, tied scores, area boundaries, RLE/masks, query ordering, subclass overrides and diagnostics |
| Determinism | Comparison across Rayon thread counts |
| Reproduction | Fresh synthetic inputs, both in-memory and compact file loading, isolated backend processes, published hashes on the recorded reference environment |
| RF-DETR integration | CPU job on RF-DETR `develop` with the `ufcoco` backend (roboflow/rf-detr#1449): this repository's adapter tests (bbox/segmentation metrics, lifecycle, two-rank Gloo merge) and RF-DETR's own COCO metric, evaluation-callback and trainer tests, with this revision replacing the released wheel |
| Ultralytics integration | CPU job on the head of ultralytics/ultralytics#26101: YOLO26n detect/segment/pose validation on coco8 through Ultralytics' in-memory and file evaluation routes, with complete arrays, statistics and reported metrics compared to pycocotools, plus Ultralytics' own evaluator test. Datasets and weights are pinned by SHA-256 and Ultralytics runs offline |
| SAHI integration | Job on SAHI 0.12.8, the release line that ships obss/sahi#1452: `sahi coco evaluate` with both backends on the bundled real COCO fixture (bbox and segmentation, `maxDets` 1/100/500, default, single and listed IoU thresholds, custom area ranges, empty results), with complete arrays, statistics, reported and exported metrics compared to pycocotools, plus SAHI's own backend parity tests. No model framework is installed |
| Upstream canary | Weekly, non-blocking: the same three jobs against RF-DETR `develop`, the latest #26101 head and SAHI `main` |
| Additional backend | Linux / Python 3.12 checks faster-coco-eval 1.8.0 on identical generated inputs; numerical agreement is distinct from byte identity |
| Benchmark integrity | Changed inputs fail before scoring; one-ULP array changes fail; nested scaling subsets preserve input order and categories |

The source distribution is compiled on every platform; importing the native
extension and reference package is mandatory before tests start. The bundled
real COCO fixture is always tested. Three optional tests needing full local
COCO files skip on hosted runners; the synthetic and bundled-fixture checks do
not need GPUs. Every Python matrix job additionally downloads the official LVIS
example JSON files (~5.5 MiB total), checks pinned SHA-256 hashes, and runs the
LVIS tests against lvis 0.5.3. A failed download/hash check fails the job.
No image files are downloaded. `lvis-test` dependencies are installed on all
three operating systems, with Matplotlib using its noninteractive Agg backend. Logs and JUnit reports are retained for
14 days, including on failure.

The required **CI** check succeeds only when every Python matrix entry, both
Rust builds, paired performance checks on Linux and macOS, and the RF-DETR, Ultralytics and SAHI integration jobs succeed. Failed, cancelled or skipped prerequisite jobs make that
check fail. The `main` branch requires this check on an up-to-date commit;
administrators are included in enforcement. Force pushes and branch deletion
are disabled. Changes are tested on a branch before main is updated; pull requests use the
same required check.

This follows GitHub's [Python testing guidance](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)
and [required status-check protection](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches).
Tests guard the covered behavior; they cannot prove the absence of every bug.
New fixes should add a regression case that fails before the fix.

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
PRs that change the parity suite also run the extended profile with seed 26101.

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
