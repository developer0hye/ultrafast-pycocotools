# Agent guidelines

Guidance for coding agents (and people) working in this repository. The
[README](README.md) says what the library does; [DESIGN.md](DESIGN.md) says why
it is built this way. Read DESIGN.md's "Where to start" table before changing
evaluation code.

## The one rule

Every change must keep the complete `precision`, `recall` and `scores` arrays
**bit-identical** to pycocotools, not just the rounded AP. Speed and memory come
second. In particular:

- Do not reassociate floating-point arithmetic, reorder divisions, or enable
  fast-math, SIMD or FMA that changes results
  ([DESIGN.md, rule 1](DESIGN.md#rule-1-do-not-reassociate-floating-point-arithmetic)).
- Keep every sort stable (`sort_by`, never `sort_unstable` on keyed data;
  [rule 2](DESIGN.md#rule-2-preserve-stable-ordering)).
- Take IoU/recall threshold grids from the caller
  ([rule 3](DESIGN.md#rule-3-the-caller-constructs-the-grids)).
- Parsing must give the same `f64` as serde_json with `float_roundtrip`, and the
  same errors or fallbacks for invalid input.

When an exact claim rests on reasoning (for example "this skip cannot change a
match"), write the argument in a comment and add a test that compares against
the previous implementation or pycocotools.

## Downstream projects

Other projects install this package as their evaluator, and their version
ranges pick up every new release without anyone there reviewing it: RF-DETR
requires `>=0.1.10,<0.2`, SAHI `>=0.1.11,<0.2`, and the Ultralytics pull request
`>=0.1.7` with no upper bound. A regression here becomes their users'
regression on the next `pip install`. Treat compatibility with them as part of
the one rule above.

- **Verify every change against them before it merges.** The upstream
  integration jobs in the required `CI` status run each project's own
  evaluation path and tests against the pull request build. A change is not
  ready until they pass. Never skip, mark optional, or loosen one of these
  jobs or its assertions to get a change through; if one fails, fix this
  repository or explain the upstream cause in the pull request.
- **Keep their call patterns working.** They use the public `COCO` /
  `COCOeval` API the way pycocotools does: loading from file paths and
  dictionaries, `loadRes` on lists and arrays, assigning `params` fields
  (`catIds`, `maxDets`, `iouThrs`, `areaRng`), reading `eval['precision']` and
  `stats`, and subclassing `COCOeval`. Do not rename, remove or
  change the defaults or return types of anything they reach, including
  private hooks a subclass overrides (`_collect`). Optional new behavior goes
  behind an argument that defaults to the current behavior.
- **No breaking change inside 0.1.x.** Every downstream range allows any 0.1
  release. A change that requires downstream code to change waits for a new
  minor version, and the pull request says so.
- **Before a release, run the canary.** Dispatch
  [upstream-canary.yml](.github/workflows/upstream-canary.yml) on `main` so the
  release candidate is checked against the latest upstream revisions, not only
  the pins. A red canary blocks the release until it is understood.
- **Every adopter gets a CI job.** When an upstream project merges an
  integration, add a job to `upstream-integrations.yml` in the same week: pin
  the upstream release commit in `ci.yml`, point the canary at its default
  branch, run that project's own tests for the backend, and add a test here
  that runs its real evaluation path against pycocotools on the committed
  fixture and compares complete arrays. Move the pins forward when upstream
  releases, so CI checks what users actually run.

## Layout

| Path | Contents |
| --- | --- |
| `rust/ufcoco-core` | Evaluation engine and RLE code; no Python dependency |
| `rust/ufcoco-py` | PyO3 bindings, JSON loading, compact file inputs (`compact.rs`) |
| `python/ultrafast_pycocotools` | `COCO`, `COCOeval`, `mask` Python API |
| `tests/` | Python parity, API, determinism and integration tests |
| `bench/` | Benchmark and profiling scripts; `bench/results/` holds condensed evidence |
| `docs/` | Reports (one per change or measurement) and [docs/benchmarks](docs/benchmarks/README.md) index |

## Build and test

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin
maturin develop --release              # add --features alloc-stats for allocation counters
pip install -e ".[test,lvis-test]"
python bench/fetch_lvis_fixture.py     # otherwise the LVIS tests skip
python -m pytest -q
cargo test -p ufcoco-core --release
PYO3_PYTHON=$(which python) cargo test -p ufcoco-py --release --test pose_numbers
```

`cargo` commands on `ufcoco-py` need a Python interpreter (`PYO3_PYTHON` or an
active virtual environment). If both `VIRTUAL_ENV` and `CONDA_PREFIX` are set,
maturin refuses to run; unset one.

Tests needing full COCO val2017 skip unless `bench/data/` contains
`instances_val2017.json`, `person_keypoints_val2017.json` and the output of
`bench/make_dets.py`. `tests/test_rfdetr_integration.py`,
`tests/test_ultralytics_integration.py` and `tests/test_sahi_integration.py`
skip without those projects; CI runs them in
[upstream-integrations.yml](.github/workflows/upstream-integrations.yml).

## Performance work

- Profile before optimizing: `bench/profile_tasks.py` (per-phase wall time,
  CPU, RSS and, with `alloc-stats`, Rust allocations) and
  `bench/profile_engine.py` (engine timers).
- Compare builds made the same way (`maturin build --release`, same flags) in
  fresh processes; report medians, CPU time next to wall time, and results at
  one and two threads ([DESIGN.md, measurement methods](DESIGN.md#measurement-methods)).
- Check exactness on real data, not only unit tests: complete arrays against a
  saved pycocotools oracle for bbox, segm and keypoints.
- State what got worse or did not move. Record commits, host and input hashes
  in a `docs/*.md` report and link it from `docs/benchmarks/README.md`.
- Follow the [documentation checklist](#documentation-checklist) in the same
  pull request, including changes that land between releases.

## Documentation checklist

Before finishing any change, check the user-facing claims it affects.
Update the README, examples, API docs, `DESIGN.md`, benchmark reports and
index, and publishing instructions wherever the change makes them stale.

1. **Refresh measurements when performance changes.** For changes to
   loading, evaluation, memory use or benchmark methodology, remeasure the
   affected comparisons on the final code. For the headline chart, run
   `bench/hotcoco_benchmark.py` on the same inputs and settings across all
   displayed backends and tasks. Save the samples, medians, exactness checks,
   versions, host, thread count and input hashes under `bench/results/`.
2. **Identify the build.** Label a source build with its measured commit in
   the README, charts and report, even when its package version matches the
   last release. Keep installation instructions on the published version.
   On release, verify the shipped wheels before attributing results to them.
   Keep older reports under their original versions. If a measurement is
   unavailable, label the older result as historical and explain the gap.
3. **Update the whole comparison together.** Use one result file for the
   headline numbers, ratios, README table and both themes. Regenerate
   `docs/assets/readme-benchmark-{light,dark}.svg` with `bench/plot_readme.py`.
   Pass `--results <run>/results.json --summary-out bench/results/readme-<id>/summary.json`
   and add `--ultrafast-source <measured-commit>` for a source build.
   Check wall time and peak RSS for boxes, segmentation and keypoints.
   Link the data and report, update `docs/benchmarks/README.md`, and check
   descriptions, alt text and image URLs for stale labels. Set `?v=` on both
   image URLs to the seven-character commit or measured wheel version so
   readers get fresh images.
4. **Verify what readers see.** Run `python -m pytest -q tests/test_readme_benchmark.py`,
   inspect both rendered charts, and check links and examples. After merge,
   verify the README and both SVGs served from `main`. Include the evidence
   and any remaining limitations in the pull request.

## Temporary files

Use a task-specific temporary directory for builds, downloaded fixtures and
benchmark runs. After each stage, clean up the files and environments you
created that are no longer needed. Keep reproducible results and user files.
Remove a temporary worktree only after checking it is clean and its commits
are preserved.

## Adding or upgrading an external dependency

Treat every new crate or package as code that runs on users' machines and in
CI. This repository was hardened after the
[2026-08-20 crates.io supply-chain attack](https://blog.rust-lang.org/2026/08/20/supply-chain-attack-on-arrayref/)
(#14). Before adding or upgrading a Rust crate (including a new feature of an
existing one) or a Python runtime dependency:

1. **Need.** Prefer the standard library or an existing dependency. Show with a
   measurement that the dependency is worth it; a speedup claim needs numbers
   from this repository's benchmarks.
2. **Identity.** Confirm the exact crate name (watch for typosquats such as
   `serde-json` vs `serde_json`), that the crates.io page links the expected
   repository, and who the owners are. Be wary of recent ownership changes, a
   first release, or a sudden version jump.
3. **Advisories.** Search the [RustSec advisory database](https://rustsec.org/)
   for the crate and run the repository gate after changing `Cargo.lock`:
   `cargo deny --all-features --workspace --locked check advisories`
   (the same check as [cargo-deny.yml](.github/workflows/cargo-deny.yml)).
   It must pass with no new ignore entries.
4. **License.** Compatible with BSD-2-Clause distribution in wheels: MIT,
   Apache-2.0, BSD, ISC, Zlib or Unlicense. `deny.toml` does not check licenses,
   so check the crate and every new transitive crate by hand
   (`cargo tree -e normal --prefix none -f '{p} {l}'`).
5. **Transitive footprint.** Review everything the change adds to `Cargo.lock`
   (`git diff Cargo.lock`, `cargo tree -i <crate>`). Disable default features you
   do not use. Prefer crates with no build script and no proc macros; a
   `build.rs` or proc macro runs arbitrary code at build time, so read it.
6. **Code.** Skim the source you will actually call, especially `unsafe` blocks,
   and any network, file-system or environment access. Numeric crates used in
   exact paths need their own bit-for-bit tests against the current behavior.
7. **Pinning.** Registry versions only (no git or path dependencies), a committed
   `Cargo.lock`, and builds with `--locked` (CI sets
   `MATURIN_PEP517_ARGS: --locked`). Python test and CI dependencies are pinned
   to exact versions; the only runtime Python dependency is NumPy.
8. **Record it.** Put the checks above and their results in the pull request
   description, and note the dependency's purpose next to it in `Cargo.toml`.

Upgrades follow the same steps for the versions in between: read the
changelog and the diff of anything that runs at build time.

## Releases and keeping documentation current

A release is three things: the PyPI upload, the GitHub release and
documentation that matches both. Versions 0.1.12 and 0.1.13 reached PyPI
without GitHub releases, and the README still listed SAHI as under review a
week after its integration was merged and shipped. Do not report a release or
an integration as done until all of these hold.

- **Every published version gets a GitHub release.** After the release
  workflow uploads to PyPI, create the GitHub release on the same tag in the
  same session, following
  [docs/publishing.md](docs/publishing.md#publish-the-github-release).
  Before preparing a new version, check that `gh release list` has an entry
  for every `v*` tag on PyPI and fill any gap first.
- **Release notes claim only what was checked.** Numbers come from the
  release-preparation pull request or a `docs/` report, with host and build
  type. Validation lines (wheel tests, checksum matches, fresh installs) are
  written only for checks that ran for that version; do not copy them from an
  earlier release.
- **Integration status in the README follows upstream.** When starting
  release or documentation work, and whenever an upstream pull request
  changes state, run `gh pr view <n> -R <owner/repo> --json state,mergedAt`
  for every pull request the README links. A merged integration moves from
  "Proposed integrations under review" to "Used by", with the upstream
  release that ships it and how users turn it on. A closed one is removed.
- **Version-specific text moves with the version.** The README benchmark,
  `docs/publishing.md` examples and `docs/benchmarks/README.md` name versions;
  update them in the release-preparation pull request or say in it why they
  stay.

## Git and pull requests

- Commits need a DCO sign-off (`git commit -s`); a DCO check runs on every
  pull request.
- Branch from `main`; one topic per pull request. Documentation, comments and
  examples are written in English.
- After merge, clean up the task's temporary branches and worktrees. Check
  that the PR head is in `main`, the branch still points to that commit,
  and the worktree has no unsaved files. Preserve unmerged work and tags.
- The required `CI` status includes the RF-DETR, Ultralytics and SAHI integration
  jobs, which run pinned upstream commits against the pull request build.
  `upstream-canary.yml` checks the latest upstream revisions weekly.
