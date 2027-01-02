# Publishing to PyPI

The release workflow is `.github/workflows/release.yml`. Building or testing
does not upload anything. Publishing requires an explicit workflow dispatch
with `publish=true` on a matching version tag.

## One-time account configuration

Log into PyPI, verify the account email and enable two-factor authentication.
Open [Publishing](https://pypi.org/manage/account/publishing/) and add a pending
GitHub publisher with these exact values:

| Field | Value |
|---|---|
| PyPI project name | `ultrafast-pycocotools` |
| Owner | `developer0hye` |
| Repository name | `ultrafast-pycocotools` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

The workflow field is the filename, not the workflow display name or full path.
Pending publishers create the project on the first successful upload; they do
not reserve its name. See the [official PyPI instructions](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
No long-lived API token or password is stored in GitHub. Only the upload job has
OIDC permission, using [Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/).

The GitHub environment `pypi` allows version tags matching `v*`. The workflow
also checks the exact tag against the Cargo workspace version, main ancestry
and a successful `CI` check on the exact commit before allowing publication.

## Build and verify

The workflow builds **45 CPython wheels** covering Python 3.8–3.15 and 3.15t for Linux x86-64/ARM64,
Windows x86-64, macOS Intel and macOS Apple Silicon. Linux wheels use
manylinux2014 (glibc 2.17+). The free-threaded wheels use the
`cp315-cp315t` tag. The matrix excludes musl wheels.

Every wheel is installed directly from its artifact without rebuilding the
package and runs the existing pycocotools comparison suite. The reference
extension may enable the GIL. A separate process checks the default GIL state
and compares concurrent calls to arrays saved by the reference. The separate
Library CI covers optional LVIS and RF-DETR dependencies. A source archive is
also rebuilt and tested independently. The final verification checks all 45
wheel tags, package versions, required Python/native files, source archive
contents and strict PyPI metadata validity, then records SHA-256 checksums.

ARM64 wheels for Python 3.8 match the polygon arithmetic of pycocotools
2.0.7, the last release supporting that interpreter. ARM64 wheels for Python
3.9 and later follow the multiply-add rounding in pycocotools 2.0.11. Library
CI exercises both ARM64 Python 3.8 targets before the release workflow.

For a build without upload:

```bash
gh workflow run release.yml --ref main -f publish=false
```

Branches named `release/**` also build automatically without uploading. Download
the tested wheels from the run's `distribution-*` artifacts into `dist/`.
In a fresh environment, install NumPy first and restrict the evaluator
install to that directory. Substitute the candidate version for 0.1.22.

```bash
python -m pip install numpy
python -m pip install --no-index --only-binary=ultrafast-pycocotools \
  --find-links=dist ultrafast-pycocotools==0.1.22
```

Installing a compatible wheel requires no Rust compiler. Installing the source
archive requires a Rust/compiler toolchain. Matching wheels are selected by pip.

## Publish a reviewed version

After the build and Library CI pass, and the PyPI publisher is configured:

1. Ensure the Cargo workspace version and lockfile match the intended release.
2. Run the upstream canary on main (`gh workflow run upstream-canary.yml --ref main`)
   and confirm it passes, so the release is checked against the latest
   RF-DETR, Ultralytics and SAHI revisions as well as the pinned ones.
3. Create and push `v<version>` at the tested commit on main.
4. Explicitly run the release workflow on that tag with `publish=true`.

For example, for version 0.1.22:

```bash
git tag v0.1.22
git push origin v0.1.22
gh workflow run release.yml --ref v0.1.22 -f publish=true
```

The upload job publishes the exact artifacts that passed the build/test jobs in
that run. It does not rebuild them or silently skip existing files. PyPI does
not allow overwriting a released distribution: fixes require a new version.
After publication, verify installation from PyPI in a fresh environment:

```bash
python -m pip install --only-binary=ultrafast-pycocotools ultrafast-pycocotools==0.1.22
python -c "import importlib.metadata as m; import ultrafast_pycocotools._ufcoco; print(m.version('ultrafast-pycocotools'))"
```

## Publish the GitHub release

A version is not released until its GitHub release exists. Publishing to PyPI
does not create one, and versions 0.1.12 and 0.1.13 went without one for days.
Create it right after the upload succeeds, on the same tag:

1. Download the run's `release-checksums` artifact (`SHA256SUMS`) and compare
   every public PyPI file against it (PyPI JSON API `digests.sha256`). Record
   the result in `pypi-verification.json` with the same fields as earlier
   releases.
2. Write the notes from the release-preparation pull request: what changed,
   measured numbers with their host and build type, a pinned
   `pip install ultrafast-pycocotools==<version>`, links to the pull requests
   and to `docs/` reports at `blob/v<version>/`, a validation paragraph that
   claims only what was checked, and the publication workflow link.
3. Create it, attaching both files:

   ```bash
   gh release create v0.1.22 --verify-tag --latest \
     -t "v0.1.22: <one-line summary>" --notes-file notes.md \
     SHA256SUMS pypi-verification.json
   ```

   When filling in an older missing release, pass `--latest=false` so the
   newest version stays marked as latest.
4. Confirm with `gh release list` that every `v*` tag published to PyPI has a
   release.

## Verify the published artifacts

For 0.1.21 the [publication run](https://github.com/developer0hye/ultrafast-pycocotools/actions/runs/53169100455)
tested 45 wheels and one source archive. All 46 downloads matched the
workflow checksums, PyPI file digests and published attestation subjects.
The [GitHub release](https://github.com/developer0hye/ultrafast-pycocotools/releases/tag/v0.1.21)
includes `SHA256SUMS` and `pypi-verification.json`. Fresh Linux x86-64 PyPI
installs on CPython 3.12 and 3.15t passed mask round trips, concurrent
calls and full COCO val2017 parity checks for all three tasks.

To check 0.1.22 after publication, run the following in a new directory. The script checks the
filenames and content digests. It does not verify attestation signatures.

```sh
gh release download v0.1.22 -R developer0hye/ultrafast-pycocotools -p SHA256SUMS
python3 - <<'PY'
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

expected = {}
for line in Path("SHA256SUMS").read_text().splitlines():
    digest, path = line.split()
    name = Path(path.lstrip("*")).name
    if name in expected:
        raise SystemExit(f"duplicate entry for {name}")
    expected[name] = digest
with urlopen("https://pypi.org/pypi/ultrafast-pycocotools/0.1.22/json") as response:
    files = json.load(response)["urls"]
if len(expected) != 46 or len(files) != 46 or set(expected) != {f["filename"] for f in files}:
    raise SystemExit("distribution set mismatch")
for item in files:
    name = item["filename"]
    with urlopen(item["url"]) as response:
        digest = hashlib.sha256(response.read()).hexdigest()
    if not (digest == expected[name] == item["digests"]["sha256"]):
        raise SystemExit(f"checksum mismatch for {name}")
print(f"Verified {len(files)} distributions")
PY
```

## conda-forge

The [feedstock](https://github.com/conda-forge/ultrafast-pycocotools-feedstock)
builds from the published source archive. Its packages have separate build
identifiers and checksums. Update the recipe version, source SHA-256 and
build number, then rerender and lint the feedstock. Check both regular
and free-threaded builds before merging. Check that the channel index
serves the version before announcing availability.

[Feedstock PR #3](https://github.com/conda-forge/ultrafast-pycocotools-feedstock/pull/3)
published 18 packages for 0.1.21. Each of `linux-64`, `osx-64` and `win-64`
has Python 3.11, 3.12, 3.13, 3.14, 3.15 and free-threaded 3.15t builds.
The final Linux check used two fresh environments resolved from conda-forge
and compared all three tasks with the saved pycocotools arrays. See the
[installation commands](../README.md#conda-forge) and [GIL check](../README.md#free-threaded-python).

## Release history

Version 0.1.4 published all 24 wheels, but PyPI rejected its source archive
because the declared LICENSE file was missing from the archive. Version 0.1.5
adds that file explicitly and checks declared license paths before upload.
The evaluator implementation is unchanged from 0.1.4.

Version 0.1.6 adds Python 3.8 and Linux ARM64 wheels, plus an explicit
`lvis_protocol="coco"` mode that retains the federated per-category detection
limits and COCO crowd semantics used by faster-coco-eval. The default official
LVIS protocol and default pycocotools metrics remain unchanged.

Version 0.1.7 adds and natively validates the Python 3.8/macOS arm64 wheel,
completing the 35-wheel matrix, and optimizes mask encoding.

Version 0.1.8 adds direct native geometry loading for eligible file-backed
segmentation, boundary and keypoint evaluation, omits mask payload for empty
opposing groups, and writes masks into their final buffers. Duplicate geometry
JSON fields retain ordinary last-value semantics. Full real-task arrays and
metrics match 0.1.7; see the [paired measurements and limitations](nonbbox-buffer-optimization.md).

Version 0.1.9 omits decoded mask payload beyond maxDets, materializes only
federated detections from eligible LVIS result snapshots, and gathers summary
values in native code before NumPy performs the unchanged mean. Zero-cap
evalImgs diagnostics now preserve detection-only records. Complete output
arrays, stable score ties, mutable views and both LVIS protocols are retained.

Version 0.1.10 fixes joint bbox/mask evaluation for empty images without dimensions,
checks reentrant coordinate-list conversions, and explicitly requires the GIL.

Version 0.1.11 adds indexed pose snapshot spans, capped coordinate storage,
parallel detection decoding and validated numeric decoding directly into the
final x/y buffers. Retained coordinates use exact floating-point conversion;
unused plain decimals with a proven finite bound avoid conversion. Unsupported
forms retain the checked serde fallback and OKS arithmetic is unchanged.
The [source-build comparison](hotcoco-performance-goal.md) records both hosts,
all 24 configurations, complete output parity, host load and raw evidence.
Those timings were measured before the version bump, not from the PyPI wheels.

Version 0.1.12 optimizes the three largest operations of bbox, segmentation and
keypoint evaluation, decodes segmentation masks lazily from recorded file spans,
parses large result files in parallel chunks, and loads NumPy result arrays
straight into compact columns. Complete `precision`/`recall`/`scores` arrays
stay byte-identical to pycocotools 2.0.11. Against source builds of 0.1.11 every
task and pool size 1/2 is faster on both the Apple M2 and the i5-10400, and
segmentation peak RSS falls by a third; see the
[per-task report](task-bottleneck-optimization.md) and [NumPy arrays](numpy-results.md).
Those timings were measured before the version bump, not from the PyPI wheels.

Version 0.1.13 lets `COCOeval` subclasses that keep `_collect`, such as ones
that only override `summarize`, evaluate compact file inputs and NumPy result
arrays without materializing them, as plain `COCOeval` already did. RF-DETR's
ufcoco evaluator and this package's RF-DETR adapter are such subclasses. Metrics
are unchanged; with box-only RF-DETR state loaded from an array, `compute()` on
733,070 COCO val2017 detections takes 0.81 s instead of 2.65 s on the dictionary
path. See [#24](https://github.com/developer0hye/ultrafast-pycocotools/pull/24).

Version 0.1.14 adds precision, recall and F1 from the matching behind AP
([#28](https://github.com/developer0hye/ultrafast-pycocotools/issues/28)):
`COCOeval.detection_metrics()` and `metrics.DetectionMetrics`, which scores
batches of arrays, tensors or COCO data and accumulates them into a result
bit-identical to one evaluation over every image. Per category, micro and
macro, at any IoU thresholds, with a fixed score threshold or the best-F1 cut.
On one i5-10400 thread a 16-image COCO batch takes 0.26 ms and all of COCO
val2017 in batches of 16 takes 0.085 s; see the
[comparison with other libraries](batch-metrics-comparison.md) and the
[performance report](batch-metrics-performance.md). The engine changes behind
it make the AP path 1–8% faster on COCO val2017 with identical output digests.
The declared Rust version is corrected to 1.83, which the locked dependencies
already required. Those timings were measured before the version bump, not
from the PyPI wheels.

Version 0.1.16 corrected ARM64 polygon rasterization and added full COCO
mask comparisons against the reference on native architectures.

Version 0.1.17 speeds up COCO and LVIS evaluation and batch detection metrics.
The [paired source-build report](benchmarks/paired-i5-m2-20261129.md) records
wall time, CPU and peak memory on the i5-10400 and Apple M2. Required CI now
checks repeated latency and memory regressions alongside numerical parity.

Version 0.1.18 delays expansion of empty LVIS category slices until callers read
the full evaluation curves. Common compressed COCO result masks are read directly
from the validated JSON snapshot. The [paired comparison with 0.1.17](benchmarks/sparse-lvis-mask-input.md)
covers summary and full-curve time, CPU and peak RSS on Intel and Apple Silicon.

Version 0.1.19 speeds up compact file loading, evaluation matching and
accumulation, boundary mask extraction, best-F1 threshold sweeps and NumPy mask
encoding while keeping complete `precision`, `recall` and `scores` arrays
bit-identical to pycocotools 2.0.11. See
[#42](https://github.com/developer0hye/ultrafast-pycocotools/pull/42) and the
[paired comparison with 0.1.18](benchmarks/v0119-optimizations.md). Those
timings were measured from paired source builds before the version bump, not
from the PyPI wheels.

Version 0.1.20 accelerates keypoint JSON scanning/decoding/OKS (64B/16B NEON &
SSE2 decimal array validation, rounded-up Eisel-Lemire decimal conversion,
parallel GT decoding and linear-time bucketed `maxDets` capping), boundary IoU
(separable bit-packed 2D box erosion and lazy floor-gated boundary extraction),
interval-pair RLE IoU with exact early abort, score-ordered flat matching and
accumulation, parallel category grouping, and native compact LVIS filtering
while keeping complete `precision`, `recall` and `scores` arrays bit-identical
to pycocotools 2.0.11. See
[#44](https://github.com/developer0hye/ultrafast-pycocotools/pull/44) and the
[paired comparison with 0.1.19](benchmarks/v0120-optimizations.md). Those
timings were measured from paired source builds before the version bump, not
from the PyPI wheels.

Version 0.1.21 adds free-threaded CPython 3.15t wheels on all five release
platforms. Concurrent tests keep the reference extension in a separate process,
check GIL state on import and after use, and compare full evaluation arrays.
The [release PR](https://github.com/developer0hye/ultrafast-pycocotools/pull/48)
also updates the locked serde dependencies and the pinned RF-DETR test
environment. See the [independent-call benchmarks](benchmarks/free-threading.md)
and the [published wheel comparison](benchmarks/i5-10400-v0121.md).

Version 0.1.22 includes the mask encoder, compact prediction reader and
rasterisation changes in [PR #49](https://github.com/developer0hye/ultrafast-pycocotools/pull/49).
The [paired source-build report](benchmarks/evaluation-021.md) compares the
evaluation code with 0.1.21. The four-wheel comparison retains the versions
actually measured. The Python API and supported wheel platforms are unchanged.
