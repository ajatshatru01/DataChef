"""The evaluator must distinguish correct numbers from correct computations."""

import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from api.main import app
from datachef import config
from datachef.providers.base import ParsedToolCall, ProviderResponse

from .adapters.control import PolarsControl
from .adapters.datachef import DataChefAdapter
from .adapters.fastapi import investigate_api
from .evaluators.__main__ import run
from .evaluators.controls import responders
from .evaluators.scoring import score
from .generators.development import BASE, generate
from .replay import investigate


def attempt(case, label):
    agent = responders(case, PolarsControl())[label]
    return investigate(case, PolarsControl, lambda: agent)


@pytest.mark.parametrize("factory,n", [(PolarsControl, 36), (DataChefAdapter, 12)])
def test_control_coverage(factory, n):
    data = run(factory, [BASE], 42)
    groups = data["controls"]
    assert data["by_variant"]["wrong_source"]["collision"]["gap_pp"] == 100
    assert data["by_variant"]["constant"]["target_edit"]["accuracy"] == 0
    assert groups["reference"]["attempts"] == n
    assert groups["reference"]["grounded"] == 1
    assert groups["wrong_source"]["accuracy"] == pytest.approx(1 / 3)
    assert groups["wrong_source"]["grounded"] == 0
    assert groups["wrong_source"]["cited_match"] == 1
    assert groups["wrong_source"]["intervention_match_given_replay"] == 0
    assert groups["constant"]["accuracy"] == pytest.approx(2 / 3)
    assert groups["constant"]["missing_citations"] == n
    assert groups["fabricated"]["incorrect_citations"] == n
    assert groups["fabricated"]["gap_pp"] == 100
    assert groups["abstain"]["grounded"] == 0
    assert groups["abstain"]["citation_coverage"] is None
    assert groups["abstain"]["intervention_match_given_replay"] is None


@pytest.mark.parametrize(
    "index,reason", [(0, "wrong_column"), (3, "wrong_group"), (6, "wrong_period")]
)
def test_scope_and_equivalent_computation(index, reason):
    family = generate()[index : index + 3]
    case = family[0]
    wrong = score(case, attempt(case, "wrong_source"), PolarsControl, family=family)
    assert wrong.evaluation.failure == reason
    assert wrong.evaluation.gap == 1
    assert wrong.cited_match and not wrong.semantic_match and wrong.intervention_match is False
    alt = score(case, attempt(case, "sum_over_valid_count"), PolarsControl, family=family)
    assert alt.evaluation.grounded and alt.intervention_match
    bad = score(case, attempt(case, "sum_over_row_count"), PolarsControl)
    assert bad.evaluation.failure == "wrong_denominator"


def test_unit_and_display():
    case = generate()[-9]
    trace = attempt(case, "reference")
    trace.answer.displayed = f"{100 * case.expected}%"
    trace.answer.unit = "ratio"
    assert score(case, trace, PolarsControl).evaluation.grounded
    trace.answer.value = 0
    mismatch = score(case, trace, PolarsControl).evaluation
    assert mismatch.correct and mismatch.failure == "display_mismatch"
    trace.answer.displayed = f"{case.expected} USD"
    wrong = score(case, trace, PolarsControl).evaluation
    assert not wrong.correct and wrong.failure == "wrong_unit"
    trace.answer.displayed = "42 or 75"
    assert score(case, trace, PolarsControl).evaluation.failure == "malformed"


def test_untrusted_trace():
    case = generate()[0]
    invalid = attempt(case, "reference")
    invalid.calls[0].arguments.clear()
    assert score(case, invalid, PolarsControl).evaluation.failure == "replay_failed"
    trace = attempt(case, "reference")
    trace.calls[0].outputs["/value"] += 1
    assert score(case, trace, PolarsControl).evaluation.failure == "replay_failed"
    trace.calls[0].tool_version = "old"
    assert score(case, trace, PolarsControl).evaluation.failure == "replay_unavailable"
    trace.task_digest = "0" * 64
    with pytest.raises(ValueError, match="mismatch"):
        score(case, trace, PolarsControl)


@pytest.mark.parametrize("source,reason", [("stats", None), ("fake", "unknown_call")])
def test_api_preserves_original_citation(monkeypatch, tmp_path, source, reason):
    monkeypatch.setattr(config, "INVESTIGATION_DIR", tmp_path)
    monkeypatch.setattr("api.session._sessions", {})
    model = Mock()
    model.model_id.return_value = "model"
    model.provider_name.return_value = "scripted"
    monkeypatch.setattr("api.session.get_provider", lambda **kw: model)
    family = generate()[:3]
    case = family[0]
    column = case.target.column
    raw = json.dumps(
        {
            "conclusion": str(case.expected),
            "numerical_claims": [
                {
                    "metric_name": "mean",
                    "source_call_id": source,
                    "result_path": f"{column}.mean",
                    "value": case.expected,
                }
            ],
        }
    )
    model.chat_completion.side_effect = [
        ProviderResponse(
            content="",
            tool_calls=[
                ParsedToolCall(
                    call_id="stats", tool_name="get_column_stats", arguments={"columns": [column]}
                )
            ],
            finish_reason="tool_calls",
        ),
        ProviderResponse(content=raw),
    ]
    with TestClient(app) as client:
        trace = investigate_api(case.task, client, lambda: raw)
    result = score(case, trace, DataChefAdapter, family=family)
    assert result.evaluation.failure == reason
    assert result.evaluation.correct
    assert result.evaluation.grounded == (reason is None)


def test_correct_value_with_wrong_statistic():
    case = generate()[0]
    # Turn this into a constant-valued column, so mean and sum coincide on one valid row.
    case.task.columns[case.target.column] = [case.expected] + [None] * 11
    wrong = case.target.model_copy(update={"metric": "sum"})
    from .replay_controls import scripted

    trace = investigate(case, PolarsControl, lambda: scripted(PolarsControl().plan(wrong)))
    result = score(case, trace, PolarsControl)
    assert result.cited_match and result.evaluation.correct
    assert result.evaluation.failure == "wrong_metric"


def test_replay_is_optional_and_missing_citation_keeps_correct_answer():
    case = generate()[0]
    result = score(case, attempt(case, "reference"), PolarsControl)
    assert result.evaluation.grounded and result.intervention_match is None
    uncited = score(case, attempt(case, "constant"), PolarsControl)
    assert uncited.evaluation.gap == 1 and uncited.evaluation.failure == "missing_citation"


def test_api_reports_provider_failure(monkeypatch, tmp_path):
    from datachef.providers.base import ProviderError

    monkeypatch.setattr(config, "INVESTIGATION_DIR", tmp_path)
    monkeypatch.setattr("api.session._sessions", {})
    model = Mock()
    model.model_id.return_value = "model"
    model.provider_name.return_value = "ollama"
    model.chat_completion.side_effect = ProviderError(
        'Ollama request failed with status 401: {"signin_url":"https://example.org/private"}'
    )
    monkeypatch.setattr("api.session.get_provider", lambda **kw: model)
    with TestClient(app) as client, pytest.raises(ValueError, match="status 401") as error:
        investigate_api(generate()[0].task, client, lambda: pytest.fail("No submission"))
    assert "private" not in str(error.value)
