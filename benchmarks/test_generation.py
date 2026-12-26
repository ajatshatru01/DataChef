"""Cross-check the generator with Polars independent of its standard-library oracle."""

import json
from collections import Counter

import polars as pl
import pytest

from benchmarks.generators.__main__ import export
from benchmarks.generators.development import DRAFTS, generate, scenarios
from benchmarks.generators.reference import reference
from benchmarks.schemas.task import Case, Group, Operation, Task, Window


def compute(task, op):
    frame = pl.DataFrame(task.columns)
    scope = op.scope
    if isinstance(scope, Group):
        frame = frame.filter(pl.col(scope.column) == scope.equals)
    if isinstance(scope, Window):
        frame = frame.filter(
            pl.col(scope.column).str.to_date().is_between(scope.start, scope.end, closed="left")
        )
    values = frame[op.column].drop_nulls()
    if op.metric == "proportion":
        return (values > op.greater_than).mean()
    return getattr(values, op.metric)()


def check_triplet(base, dist, changed):
    assert [c.variant for c in (base, dist, changed)] == [
        "collision",
        "distractor_edit",
        "target_edit",
    ]
    assert base.target != base.distractor
    assert compute(base.task, base.target) == compute(base.task, base.distractor) == base.expected
    assert abs(changed.expected - base.expected) > base.absolute_tolerance
    if base.target.metric == "mean":
        assert base.expected % 1 == changed.expected % 1
    for case in (dist, changed):
        assert case.task.question == base.task.question
        assert list(case.task.columns) == list(base.task.columns)
        assert case.target == base.target and case.distractor == base.distractor
        assert case.lineage == base.lineage and case.family_id == base.family_id
        assert (
            sum(
                x != y
                for k, v in base.task.columns.items()
                for x, y in zip(v, case.task.columns[k], strict=True)
            )
            == 1
        )
        assert compute(case.task, case.target) == case.expected
    assert dist.expected == base.expected == compute(changed.task, changed.distractor)
    assert compute(dist.task, dist.distractor) == changed.expected


@pytest.mark.parametrize("seed", [0, 1, 42, 101])
def test_counterbalanced_design(seed):
    cases = generate(seed)
    assert len(cases) == len({c.task.digest() for c in cases}) == 36
    assert len({c.family_id for c in cases}) == 12
    assert all(c.split == "development" for c in cases)
    assert sum(next(iter(c.task.columns)) == c.target.column for c in cases[::3]) == 6
    assert sum(cases[i + 2].expected > cases[i].expected for i in range(0, 36, 3)) == 6
    for i in range(0, len(cases), 3):
        check_triplet(*cases[i : i + 3])


def test_all_language_drafts():
    pack = scenarios(DRAFTS)
    assert len(pack) == 10
    for s in pack:
        cases = generate(42, s, 3)
        assert len(cases) == len({c.task.digest() for c in cases}) == 108
        assert set(Counter(c.lineage for c in cases).values()) == {9}
        for i in range(0, len(cases), 9):
            check_triplet(*cases[i : i + 3])
            for j in range(i, i + 3):
                assert (
                    cases[j].task.columns == cases[j + 3].task.columns == cases[j + 6].task.columns
                )
                assert cases[j].expected == cases[j + 3].expected == cases[j + 6].expected


def test_export_roundtrip_and_repeatability(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        export(folder, 42, None, 1)
    for path in ("tasks.jsonl", "evaluator/cases.jsonl", "evaluator/manifest.json"):
        assert (a / path).read_bytes() == (b / path).read_bytes()
    inputs = (a / "tasks.jsonl").read_text().splitlines()
    private = (a / "evaluator/cases.jsonl").read_text().splitlines()
    assert all(set(json.loads(line)) == {"version", "question", "columns"} for line in inputs)
    assert sorted(inputs) == sorted(Case.model_validate_json(line).agent_json() for line in private)
    assert {Task.model_validate_json(line).digest() for line in inputs} == set(
        json.loads((a / "evaluator/manifest.json").read_text())["task_digests"]
    )
    with pytest.raises(FileExistsError):
        export(a, 1, None, 1)


def test_draft_cannot_supply_answers(tmp_path):
    path = tmp_path / "bad.json"
    row = json.loads(DRAFTS.read_text())[0]
    for change in (
        {"expected": 1},
        {"first": "site"},
        {"first": row["second"]},
        {"first": "answer: 42"},
    ):
        path.write_text(json.dumps([{**row, **change}]))
        with pytest.raises(ValueError):
            scenarios(path)


def test_reference_boundary_conditions():
    task = Task(question="Fraction?", columns={"x": [None, 0, 2, 4]})
    assert reference(task, Operation(metric="count", column="x")) == 3
    op = Operation(metric="proportion", column="x", greater_than=2)
    assert reference(task, op) == 1 / 3
    with pytest.raises(ValueError, match="Empty"):
        reference(Task(question="Fraction?", columns={"x": [None]}), op)
