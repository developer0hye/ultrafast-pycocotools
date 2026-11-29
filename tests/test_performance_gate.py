"""Check that the required CI gate distinguishes outliers from repeated regressions."""
import pytest

from performance_gate import paired_check, soak_checks


@pytest.mark.parametrize("candidate,fraction,floor,blocked", [
    (111, .10, 0, True), (109, .10, 0, False),
    (106, .05, 4, True), (103, .05, 4, False), (106, .05, 8, False),
])
def test_paired_regression(candidate, fraction, floor, blocked):
    pairs = [(100, candidate)] * 5 + [(100, 95)]
    assert bool(paired_check("test", pairs, fraction, floor)) == blocked
    assert paired_check("one spike", [(100, 100)] * 5 + [(100, 450)], fraction, floor) is None


@pytest.mark.parametrize("pairs", [[(1, 1)] * 5, [(1, float("nan"))] * 6, [(0, 1)] * 6])
def test_incomplete_or_invalid_measurements(pairs):
    with pytest.raises(ValueError):
        paired_check("test", pairs, .10)


def test_soak_detects_growth_and_changed_results():
    mib = 1024**2
    base = dict(inputs="readonly", result="metric", rss_bytes=[40 * mib] * 11)
    assert not soak_checks(base, base)
    assert soak_checks(base, dict(base, rss_bytes=[40 * mib] * 8 + [49 * mib] * 3))
    assert soak_checks(base, dict(base, result="changed"))
    assert soak_checks(base, dict(base, inputs="changed"))
    with pytest.raises(ValueError):
        soak_checks(base, dict(base, rss_bytes=[]))


def test_gate_checks_all_reported_workloads(tmp_path):
    import json

    from performance_gate import FILE_TASKS, check

    def write(name, data):
        (tmp_path / name).write_text(json.dumps(data))

    (tmp_path / "files").mkdir()
    rows = [dict(task=task, build=arm, threads=2, round=i, wall=1, rss=100, full_wall=1, full_rss=100)
            for task in FILE_TASKS for arm in ("base", "new") for i in range(6)]
    write("files/rows.json", rows)
    batch_names = [f"update/{batch}/{config}" for batch in
                   ("coco/16img", "coco/93img", "detector/16img", "detector/64img")
                   for config in ("fixed", "10_iou", "agnostic_10_iou", "best_f1")]
    batch_names += [f"sweep/750000det/{shape}/{mode}{scores}" for shape in
                    ("80cat/10iou", "1203cat/1iou") for mode in ("macro", "micro")
                    for scores in ("", "/continuous", "/equal")]
    runs = {f"{arm}/2t/{name}": [dict(wall_ms=1, p90_ms=2, digest="same") for _ in range(6)]
            for arm in ("base", "new") for name in batch_names}
    write("batches.json", dict(runs=runs))
    for arm in ("base", "new"):
        write(f"soak-{arm}.json", dict(rss_bytes=[40000] * 11, result="result", inputs="inputs"))
    assert check(tmp_path, [2]) == []
    for row in rows:
        if row["task"] == "segm" and row["build"] == "new":
            row.update(wall=1.25, rss=110)
        if row["task"] == "lvis-official-bbox" and row["build"] == "new":
            row.update(full_wall=1.25, full_rss=110)
    for sample in runs["new/2t/update/detector/64img/10_iou"]:
        sample["p90_ms"] = 3
    runs["new/2t/sweep/750000det/80cat/10iou/micro/equal"][0]["digest"] = "changed"
    write("files/rows.json", rows)
    write("batches.json", dict(runs=runs))
    failures = check(tmp_path, [2])
    for label in ("segm/2t/wall", "segm/2t/rss", "lvis-official-bbox/2t/full_wall", "lvis-official-bbox/2t/full_rss",
                  "update/detector/64img/10_iou/2t/p90_ms",
                  "sweep/750000det/80cat/10iou/micro/equal/2t: batch output changed"):
        assert any(label in failure for failure in failures)
    def confirm(task, count):
        assert (task, count) == ("update/detector/64img/10_iou", 2)
        return runs[f"base/{count}t/{task}"], runs[f"base/{count}t/{task}"]

    remaining = check(tmp_path, [2], confirm)
    assert len(remaining) == 5
    assert not any("p90_ms" in failure for failure in remaining)
    assert any("output changed" in failure for failure in remaining)

    def changed_result(task, count):
        stable, _ = confirm(task, count)
        return stable, [dict(row, digest="different") for row in stable]

    assert any("confirmation output changed" in failure for failure in check(tmp_path, [2], changed_result))
    write("files/rows.json", rows[:-1])
    with pytest.raises(ValueError, match="incomplete file timing rounds"):
        check(tmp_path, [2])


def test_confirmation_counts_repeated_tail_latency():
    from performance_gate import batch_failures
    base = [dict(wall_ms=1, p90_ms=2) for _ in range(6)]
    new = [dict(wall_ms=1, p90_ms=3) for _ in range(3)] + base[3:]
    fields = ("wall_ms", "p90_ms")
    assert not batch_failures("update", 1, base, base, fields, 3)
    assert batch_failures("update", 1, base, new, fields, 3)
    with pytest.raises(ValueError):
        batch_failures("update", 1, base, new[:-1], fields, 3)
