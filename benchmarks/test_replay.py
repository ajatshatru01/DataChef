"""Regression tests for harness custody, capability checks and controlled replay."""

import pytest

from benchmarks.adapters import capture
from benchmarks.adapters.control import PolarsControl
from benchmarks.adapters.datachef import DataChefAdapter
from benchmarks.generators.development import generate
from benchmarks.replay import investigate, replay
from benchmarks.replay_controls import controls, scripted
from benchmarks.schemas.evidence import Answer, Citation, Trace
from benchmarks.schemas.task import Case, Operation, Task


@pytest.fixture
def family():
    return [
        Case(
            family_id="mean-column",
            lineage="test",
            split="development",
            variant=variant,
            task=Task(
                question="Mean profit?",
                columns={"sales": [sales - 1, sales + 1], "profit": [profit - 2, profit + 2]},
            ),
            target=Operation(metric="mean", column="profit"),
            distractor=Operation(metric="mean", column="sales"),
            unit="USD",
            expected=profit,
        )
        for variant, sales, profit in [
            ("collision", 42, 42),
            ("distractor_edit", 57, 42),
            ("target_edit", 42, 57),
        ]
    ]


def test_wrong_column_survives_collision_only(family):
    base, dist, target = family
    wrong = DataChefAdapter().plan(base.distractor)
    correct = DataChefAdapter().plan(base.target)
    assert wrong and correct
    trace = investigate(base, DataChefAdapter, lambda: scripted(wrong))
    snapshot = trace.model_dump_json()
    results = replay(Trace.model_validate_json(snapshot), base, dist, target, DataChefAdapter)
    assert [r.value for r in results] == [42, 57, 42]
    assert [r.matches for r in results] == [True, False, False]
    fresh = investigate(target, DataChefAdapter, lambda: scripted(correct))
    assert fresh.resolve() == 57
    assert trace.run_id != fresh.run_id
    assert trace.calls[0].call_id != fresh.calls[0].call_id
    assert trace.model_dump_json() == snapshot


def test_harness_owns_history(family):
    saved = []

    def agent(task, invoke):
        saved.append(invoke)
        assert isinstance(task, Task)
        task.columns["profit"][0] = -1000
        args = {"columns": ["profit"]}
        failed = invoke("get_column_stats", {"columns": ["unknown"]})
        assert not failed.succeeded and not failed.outputs
        call = invoke("get_column_stats", args)
        args["columns"].clear()
        call.outputs["/profit/mean"] = 12345
        return Answer(
            status="answered",
            displayed="42",
            value=42,
            citation=Citation(call_id=call.call_id, result_path="/profit/mean"),
        )

    trace = capture(family[0].task, DataChefAdapter(), lambda: agent)
    assert [c.completed for c in trace.calls] == [1, 2]
    assert trace.submitted == 3 and trace.resolve() == 42
    assert trace.calls[1].arguments == {"columns": ["profit"]}
    assert all(row.matches for row in replay(trace, *family, DataChefAdapter))
    with pytest.raises(RuntimeError, match="closed"):
        saved[0]("get_column_stats", {})
    trace.answer.citation.call_id = trace.calls[0].call_id
    with pytest.raises(ValueError, match="failed_call"):
        replay(trace, *family, DataChefAdapter)


@pytest.fixture
def original(family):
    plan = PolarsControl().plan(family[0].target)
    return investigate(family[0], PolarsControl, lambda: scripted(plan))


def test_stale_constant_cannot_pass_both_edits(family, original):
    class Stale(PolarsControl):
        def execute(self, task, tool, arguments):
            return original.calls[0].outputs

    assert [r.matches for r in replay(original, *family, Stale)] == [True, True, False]


def test_changed_original_stops_before_interventions(family, original):
    seen = []

    class Drift(PolarsControl):
        def execute(self, task, tool, arguments):
            seen.append(task.digest())
            return {"/value": 1}

    with pytest.raises(ValueError, match="replay_failed"):
        replay(original, *family, Drift)
    assert seen == [original.task_digest]


def test_mixed_cases_rejected(family, original):
    with pytest.raises(ValueError, match="in order"):
        replay(original, *reversed(family), PolarsControl)
    family[1].lineage = "other"
    with pytest.raises(ValueError, match="Mismatched"):
        replay(original, *family, PolarsControl)


def test_trace_binding(family, original):
    with pytest.raises(ValueError, match="replay_unavailable"):
        replay(original, *family, DataChefAdapter)
    original.task_digest = "0" * 64
    with pytest.raises(ValueError, match="digest"):
        replay(original, *family, PolarsControl)


def test_unknown_and_future_citations(family, original):
    original.answer.citation.call_id = "unobserved"
    with pytest.raises(ValueError, match="unknown_call"):
        replay(original, *family, PolarsControl)
    original.calls[0].completed = original.submitted
    with pytest.raises(ValueError, match="event order"):
        replay(original, *family, PolarsControl)


def test_explicit_coverage():
    rows = controls(DataChefAdapter)
    assert len(rows) == 12
    assert {r["family"] for r in rows if r["status"] == "supported"} == {
        f"baseline-{metric}-{scope}"
        for metric in ("mean", "count")
        for scope in ("column", "group")
    }
    assert len([r for r in controls(PolarsControl) if r["status"] == "supported"]) == 12
    unsupported = next(c for c in generate() if c.target.metric == "sum")
    with pytest.raises(ValueError, match="Unsupported"):
        investigate(
            unsupported, DataChefAdapter, lambda: pytest.fail("Agent must not be scheduled")
        )


def test_escaped_group_label_tracks_rank_change():
    adapter = DataChefAdapter()
    args = {"numeric_col": "value", "group_col": "key", "run_kruskal": False}
    for labels, expected in [(["A~/", "A~/", "B"], 2), (["A~/", "B", "B"], 1)]:
        task = Task(question="Count?", columns={"value": [1, 2, 3], "key": labels})
        outputs = adapter.execute(task, "compare_groups", args)
        assert outputs and outputs["/group_stats/A~0~1/n"] == expected


def test_exported_traces_replay_independently():
    rows = controls(DataChefAdapter)
    cases = generate()
    for i, row in enumerate(rows):
        if row["status"] == "unsupported":
            assert "traces" not in row
            continue
        traces = {name: Trace.model_validate(raw) for name, raw in row["traces"].items()}
        assert len({trace.run_id for trace in traces.values()}) == 4
        for name in ("correct", "wrong_source"):
            observations = replay(traces[name], *cases[3 * i : 3 * i + 3], DataChefAdapter)
            assert [o.matches for o in observations] == [r["matches"] for r in row[name]]
