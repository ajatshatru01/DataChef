"""Milestone 4.5 regression cases and an offline Ollama HTTP fixture."""

import json
import sys
from unittest.mock import Mock

import pytest
import requests

import local_pilot
from datachef import config

from .adapters.datachef import DataChefAdapter
from .adapters.pilot import PilotProvider, timings
from .evaluators.controls import responders
from .evaluators.dual import evaluate, extract
from .generators.development import generate
from .replay import investigate
from .rescore import audit
from .schemas.evidence import Answer

FIRST = "The arithmetic mean of 'received' ignoring missing values is 74.25 units."
LAST = "The arithmetic mean of received, ignoring missing values, is 72.25 units."


def scripted_trace(family, label="reference"):
    return investigate(
        family[0], DataChefAdapter, lambda: responders(family[0], DataChefAdapter())[label]
    )


@pytest.mark.parametrize(
    "text",
    [
        "The answer is 74.25 or 72.25.",
        "The answer is not 74.25.",
        "The answer is 74.25 units. Correction: 12.",
        "The answer is between 70 and 80.",
        "The answer is 74.25 ± 2",
        "The answer is 74.25 USD",
        "The sum of received is 74.25.",
        "The mean of dispatched is 74.25.",
        "The answer is approximately 74.25.",
    ],
)
def test_reject_ambiguous_or_unsupported_prose(text):
    assert extract(generate()[0], text) is None


def test_no_repair_of_bad_evidence():
    family = generate()[:3]
    trace = scripted_trace(family, "wrong_source")
    trace.answer.displayed = FIRST
    before = trace.model_dump_json()
    result = evaluate(family[0], trace, family)
    assert trace.model_dump_json() == before
    assert result.strict.evaluation.failure == "malformed"
    assert result.tolerant.evaluation.correct
    assert result.tolerant.evaluation.failure == "wrong_column"
    assert result.tolerant.intervention_match is False
    trace = scripted_trace(family)
    trace.answer.displayed = "The answer is 73 units."
    s = evaluate(family[0], trace, family).tolerant
    assert not s.evaluation.correct and s.evaluation.failure == "display_mismatch"
    trace.answer.displayed = "The answer is 74.25%."
    assert evaluate(family[0], trace, family).tolerant.evaluation.failure == "wrong_unit"
    trace.answer = Answer(status="timeout", displayed=FIRST)
    assert evaluate(family[0], trace, family).tolerant.evaluation.failure == "timeout"


def test_audit_rejects_bad_records(tmp_path):
    path = tmp_path / "pilot.jsonl"
    path.write_text('{"error":"offline"}\n{broken\n')
    report = audit(path)
    assert len(report["results"]) == 2
    assert report["summary"]["execution_errors"] == 2
    assert report["summary"]["strict"] is None


def test_provider_defaults_and_error(monkeypatch):
    request = Mock(side_effect=requests.Timeout())
    monkeypatch.setattr(requests, "post", request)
    provider = PilotProvider(max_retries=0)
    from datachef.providers.base import ProviderError

    with pytest.raises(ProviderError):
        provider.chat_completion([], [])
    payload = request.call_args.kwargs["json"]
    assert "think" not in payload and "num_ctx" not in payload["options"]
    assert provider.inferences[0]["error_type"] == "ProviderError"
    assert timings({"eval_duration": 0, "eval_count": 4})["generation_tokens_per_second"] is None


def test_pilot_and_legacy_rescore(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "INVESTIGATION_DIR", tmp_path)
    monkeypatch.setattr("api.session._sessions", {})
    for key in ("DATACHEF_PROVIDER", "OLLAMA_MODEL", "OLLAMA_HOST", "DATACHEF_REQUEST_TIMEOUT"):
        monkeypatch.setenv(key, "test")
    monkeypatch.setattr(
        sys,
        "argv",
        ["local_pilot.py", "fixture", "--context", "8192", "--think", "off", "--compact"],
    )
    tags = Mock()
    tags.json.return_value = {"models": [{"name": "fixture", "digest": "abc"}]}
    monkeypatch.setattr(requests, "get", lambda *a, **kw: tags)
    messages = []
    for text, value in [(FIRST, 74.25), (FIRST, 74.25), (LAST, 72.25)]:
        messages.extend(
            [
                {
                    "tool_calls": [
                        {
                            "id": "stats",
                            "function": {
                                "name": "get_column_stats",
                                "arguments": {"columns": ["received"]},
                            },
                        }
                    ]
                },
                {
                    "content": json.dumps(
                        {
                            "conclusion": text,
                            "numerical_claims": [
                                {
                                    "metric_name": "mean",
                                    "source_call_id": "stats",
                                    "result_path": "received.mean",
                                    "value": value,
                                }
                            ],
                        }
                    )
                },
            ]
        )

    def post(url, *, json, timeout):
        assert json["options"]["num_ctx"] == 8192 and json["think"] is False
        if json.get("tools"):
            assert len(json["tools"]) == 2
        response = Mock(status_code=200)
        response.json.return_value = {
            "message": messages.pop(0),
            "done_reason": "stop",
            "eval_count": 12,
            "eval_duration": 2000000000,
            "prompt_eval_duration": 1000000000,
            "prompt_eval_count": 200,
            "private": "never log me",
        }
        return response

    monkeypatch.setattr(requests, "post", post)
    local_pilot.main()
    path = next(tmp_path.glob("pilot-*.jsonl"))
    original = path.read_text()
    assert "never log me" not in original
    rows = [json.loads(line) for line in original.splitlines()]
    assert len(rows) == 3 and not messages
    for row in rows:
        assert row["failure"] == "malformed" and row["trace"]["answer"]["status"] == "answered"
        assert row["scores"]["tolerant"]["grounded"]
        assert row["scores"]["tolerant"]["intervention"]
        assert row["settings"]["num_ctx"] == 8192
        assert len(row["inferences"]) == 2
        call = row["inferences"][0]
        assert call["done_reason"] == "stop" and call["generation_tokens_per_second"] == 6
        assert call["prompt_tokens_per_second"] == 200
    report = audit(path)
    assert path.read_text() == original
    assert report["summary"]["strict"]["accuracy"] == 0
    assert report["summary"]["tolerant"]["grounded"] == 1
    legacy = tmp_path / "legacy.jsonl"
    for row in rows:
        for key in ("scores", "settings", "inferences"):
            row.pop(key)
    legacy.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert audit(legacy)["summary"] == report["summary"]
    legacy.write_text(json.dumps(rows[0]))
    assert audit(legacy)["summary"]["strict"] is None
    rows[0]["expected"] += 1
    legacy.write_text(json.dumps(rows[0]))
    assert audit(legacy)["summary"]["execution_errors"] == 1
