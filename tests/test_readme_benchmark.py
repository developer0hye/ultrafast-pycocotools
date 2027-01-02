"""Check the published benchmark without rerunning COCO or installing matplotlib."""

import json
import re
from pathlib import Path
from statistics import median
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]
TASKS = {"bbox": "Bounding boxes", "segm": "Segmentation", "keypoints": "Keypoints"}


def _row(table, label):
    (row,) = [line for line in table.splitlines() if line.startswith(f"| {label} |")]
    return [cell.strip().strip("*") for cell in row.strip("|").split("|")[1:]]


def _is_exact(check):
    return (
        check["same_params"]
        and check["stats_max_abs_diff"] == 0
        and all(check["arrays"][field]["byte_identical"] for field in ("precision", "recall", "scores"))
    )


def test_readme_benchmark_matches_samples():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (data_path,) = re.findall(r"bench/results/readme-[\w-]+/summary\.json", readme)
    data = json.loads((ROOT / data_path).read_text(encoding="utf-8"))
    (threads,) = data["threads"]
    assert set(data["tasks"]) == set(TASKS)
    assert data["backends"] == ["pycocotools", "faster", "hotcoco", "ufcoco"]
    source = data.get("ultrafast_source")
    version = source[:7] if source else data["packages"]["ultrafast-pycocotools"]
    charts = []
    for theme in ("light", "dark"):
        path = f"docs/assets/readme-benchmark-{theme}.svg"
        assert f'{path}?v={version}"' in readme
        charts.append(ElementTree.parse(ROOT / path))

    (table,) = [block for block in readme.split("\n\n") if block.startswith("| Task | pycocotools ")]
    labels = [f"{name} {data['packages'][name]}" for name in ("pycocotools", "faster-coco-eval", "hotcoco")]
    assert _row(table, "Task") == labels + [f"ultrafast {version}"]
    for chart in charts:
        text = "".join(chart.getroot().itertext())
        for label in labels + [f"main @ {version}" if source else f"ultrafast-pycocotools {version}"]:
            assert label in text

    parity = ["Reference"]
    for impl in data["backends"][1:]:
        count = sum(_is_exact(data["parity"][f"{task}-files"][f"{impl}-t{threads}"]) for task in TASKS)
        parity.append(f"{count} of {len(TASKS)}")
    assert _row(table, "Exact arrays and stats") == parity

    speedups, savings = [], []
    for task, label in TASKS.items():
        cells = _row(table, label)
        assert len(cells) == len(data["backends"])
        for impl, cell in zip(data["backends"], cells):
            samples = [
                run for run in data["runs"]
                if not run["diagnostic"] and (run["task"], run["mode"], run["threads"], run["impl"])
                == (task, "files", threads, impl)
            ]
            assert len(samples) == data["rounds"]
            assert {run["label"] for run in samples} == {f"round{i}" for i in range(data["rounds"])}
            summary = data["summary"][f"{task}-files-t{threads}-{impl}"]
            values = []
            for metric, fmt in (("wall_total", ".3f"), ("peak_rss_mb", ",.0f")):
                value = median(run[metric] for run in samples)
                assert value == summary[metric]["median"]
                values.append(format(value, fmt))
                for chart in charts:
                    tag = f"{task}-{metric}-{impl}"
                    annotation = chart.find(f".//*[@id='{tag}']")
                    assert annotation is not None, tag
                    assert "".join(annotation.itertext()).strip() == values[-1], tag
            assert cell == f"{values[0]} s · {values[1]} MB", (task, impl)

        reference = data["summary"][f"{task}-files-t{threads}-pycocotools"]
        candidate = data["summary"][f"{task}-files-t{threads}-ufcoco"]
        speedups.append(reference["wall_total"]["median"] / candidate["wall_total"]["median"])
        savings.append(100 * (1 - candidate["peak_rss_mb"]["median"] / reference["peak_rss_mb"]["median"]))

    assert f"{min(speedups):.1f}–{max(speedups):.1f}×" in readme
    assert f"{min(savings):.1f}–{max(savings):.1f}%" in readme
