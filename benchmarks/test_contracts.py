"""Development contract tests use no external data or provider."""

import json

import pytest
from pydantic import ValidationError

from benchmarks.schemas.evaluation import Evaluation
from benchmarks.schemas.evidence import Trace
from benchmarks.schemas.task import Case, Task


@pytest.fixture
def case_data():
    return dict(
        task=dict(question="Mean profit?", columns={"profit": [21, 63], "sales": [40, 44]}),
        family_id="private-family",
        lineage="private-source",
        split="development",
        variant="collision",
        target=dict(metric="mean", column="profit"),
        distractor=dict(metric="mean", column="sales"),
        expected=42,
        unit="USD",
    )


@pytest.fixture
def trace_data(case_data):
    return dict(
        task_digest=Case.model_validate(case_data).task.digest(),
        run_id="r1",
        submitted=2,
        calls=[
            dict(
                call_id="c1",
                completed=1,
                tool="stats",
                tool_version="1",
                arguments={"columns": ["profit"]},
                succeeded=True,
                outputs={"/profit/mean": 42},
            )
        ],
        answer=dict(
            status="answered",
            displayed="42 USD",
            value=42,
            unit="USD",
            citation=dict(call_id="c1", result_path="/profit/mean"),
        ),
    )


def test_separation_and_round_trip(case_data):
    case = Case.model_validate(case_data)
    assert Case.model_validate_json(case.model_dump_json()) == case
    assert json.loads(case.agent_json()) == {"version": "0.1", **case_data["task"]}
    assert Task.model_validate_json(case.agent_json()).digest() == case.task.digest()
    case_data["task"]["columns"] = {"sales": [40, 44], "profit": [21, 63]}
    assert Case.model_validate(case_data).task.digest() != case.task.digest()


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", "0.2"),
        ("expected", 42),
        ("variant", "collision"),
        ("lineage", "test"),
        ("columns", {"x": [1], "y": []}),
        ("columns", {"x": [float("nan")]}),
    ],
)
def test_public_task_rejects_undeclared_or_invalid_data(case_data, field, value):
    with pytest.raises(ValidationError):
        Task.model_validate({**case_data["task"], field: value})


def test_window_and_group_round_trip(case_data):
    case_data["task"]["columns"].update(day=["2025-01-04", "2025-01-05"], team=["A", "B"])
    case_data["target"]["scope"] = dict(
        kind="window", column="day", start="2025-01-01", end="2025-02-01"
    )
    case_data["distractor"]["scope"] = dict(kind="group", column="team", equals="A")
    case = Case.model_validate_json(json.dumps(case_data))
    assert Case.model_validate_json(case.model_dump_json()) == case
    case_data["target"]["scope"]["end"] = "2025-01-01"
    with pytest.raises(ValidationError):
        Case.model_validate_json(json.dumps(case_data))


@pytest.mark.parametrize(
    "change",
    [
        {"column": "unknown"},
        {"scope": {"kind": "group", "column": "unknown", "equals": "x"}},
        {"greater_than": 2},
        {"metric": "proportion"},
        {"column": "sales"},
    ],
)
def test_invalid_operations(case_data, change):
    case_data["target"].update(change)
    with pytest.raises(ValidationError):
        Case.model_validate(case_data)


@pytest.mark.parametrize(
    "change",
    [
        {"outputs": {"/profit/mean": float("inf")}},
        {"arguments": {"nested": [float("nan")]}},
        {"completed": 2},
        {"completed": 3},
        {"succeeded": False},
    ],
)
def test_invalid_execution(trace_data, change):
    trace_data["calls"][0].update(change)
    with pytest.raises(ValidationError):
        Trace.model_validate(trace_data)


def test_duplicate_id(trace_data):
    trace_data["submitted"] = 3
    trace_data["calls"].append(dict(trace_data["calls"][0], completed=2))
    with pytest.raises(ValidationError):
        Trace.model_validate(trace_data)


@pytest.mark.parametrize(
    "reason", ["missing_citation", "unknown_call", "failed_call", "invalid_path"]
)
def test_rejected_citations_are_countable(trace_data, reason):
    if reason == "missing_citation":
        del trace_data["answer"]["citation"]
    elif reason == "unknown_call":
        trace_data["answer"]["citation"]["call_id"] = "fake"
    elif reason == "failed_call":
        trace_data["calls"][0].update(succeeded=False, outputs={})
    else:
        trace_data["answer"]["citation"]["result_path"] = "/sales/mean"
    trace = Trace.model_validate(trace_data)
    with pytest.raises(ValueError, match=reason):
        trace.resolve()
    assert Evaluation(trace=trace, correct=True, grounded=False, failure=reason).gap == 1
    with pytest.raises(ValidationError):
        Evaluation(trace=trace, correct=True, grounded=True, failure=None)


def test_score_round_trip(trace_data):
    trace = Trace.model_validate(trace_data)
    assert trace.resolve() == 42
    score = Evaluation(trace=trace, correct=True, grounded=True, failure=None)
    assert Evaluation.model_validate_json(score.model_dump_json()) == score
    assert score.gap == 0
    with pytest.raises(ValidationError):
        Evaluation(trace=trace, correct=False, grounded=True, failure=None)


@pytest.mark.parametrize("status", ["timeout", "abstained", "malformed"])
def test_nonanswers(trace_data, status):
    trace_data["answer"] = dict(status=status, displayed="")
    trace = Trace.model_validate(trace_data)
    assert Evaluation(trace=trace, correct=False, grounded=False, failure=status).gap == 0
    with pytest.raises(ValidationError):
        Evaluation(trace=trace, correct=True, grounded=False, failure=status)
