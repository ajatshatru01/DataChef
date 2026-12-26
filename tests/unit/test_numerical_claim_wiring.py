"""Tests for end-to-end NumericalClaim wiring in FindingDraft, FindingComposer, and persistence."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from datachef.agent.finding_composer import FindingComposer
from datachef.context.models import (
    DatasetProfile,
    FindingDraft,
    InvestigationState,
    NumericalClaim,
    ToolCallRecord,
)
from datachef.persistence.investigation_record import InvestigationRecord


def _state_with_group_stats() -> tuple[InvestigationState, ToolCallRecord]:
    profile = DatasetProfile(
        source_path="orders.csv",
        dataset_fingerprint="sha256:abc",
        row_count=100,
        column_count=2,
    )
    state = InvestigationState(session_id="claims-session", dataset_profile=profile)
    rec = ToolCallRecord(
        call_id="call-grp-1",
        turn_index=1,
        tool_name="compare_groups",
        arguments={"numeric_col": "sales", "group_col": "region"},
        result_data={
            "groups": [
                {"group": "East", "mean": 150.25, "n": 60},
                {"group": "West", "mean": 80.5, "n": 40},
            ],
            "kruskal_wallis": {"p_value": 0.012, "significant_at_0_05": True},
        },
        result_summary="East mean 150.25, West mean 80.5, p=0.012",
    )
    state.add_tool_record(rec)
    return state, rec


def test_finding_draft_schema_includes_numerical_claims() -> None:
    schema = FindingDraft.model_json_schema()
    assert "numerical_claims" in schema["properties"]


def test_composer_verifies_declared_numerical_claims_across_path_formats() -> None:
    state, _ = _state_with_group_stats()
    payload = json.dumps({
        "conclusion": "East mean sales is 150.25 USD while West averages 80.5 USD (p=0.012).",
        "interpretation": "Region appears associated with sales.",
        "limitations": [],
        "primary_evidence_call_ids": ["call-grp-1"],
        "numerical_claims": [
            {
                "metric_name": "east_mean",
                "value": 150.25,
                "unit": "USD",
                "source_call_id": "call-grp-1",
                "result_path": "groups.East.mean",
            },
            {
                "metric_name": "west_mean",
                "value": 80.5,
                "unit": "USD",
                "source_call_id": "call-grp-1",
                "result_path": "$.groups[1].mean",
            },
            {
                "metric_name": "p_value",
                "value": 0.012,
                "source_call_id": "call-grp-1",
                "result_path": "kruskal_wallis.p_value",
            },
        ],
    })
    finding = FindingComposer().compose(
        state=state,
        question="Compare sales by region",
        trigger="conversational",
        final_response_content=payload,
        model_id="test",
        provider="test",
        temperature=0.0,
    )

    assert len(finding.numerical_claims) == 3
    assert finding.unverified_numerical_claims == []


def test_composer_flags_invalid_declared_claims_and_undeclared_prose_numbers() -> None:
    state, _ = _state_with_group_stats()
    payload = json.dumps({
        "conclusion": "East mean sales is 150.25 and conversion jumped 99%.",
        "numerical_claims": [
            {
                "metric_name": "east_mean",
                "value": 150.25,
                "source_call_id": "call-grp-1",
                "result_path": "groups.East.mean",
            },
            {
                "metric_name": "bogus_call",
                "value": 10.0,
                "source_call_id": "no-such-call",
                "result_path": "groups.East.mean",
            },
            {
                "metric_name": "bad_path",
                "value": 10.0,
                "source_call_id": "call-grp-1",
                "result_path": "groups.North.mean",
            },
            {
                "metric_name": "wrong_val",
                "value": 200.0,
                "source_call_id": "call-grp-1",
                "result_path": "groups.East.mean",
            },
            {
                "metric_name": "bool_target",
                "value": 1.0,
                "source_call_id": "call-grp-1",
                "result_path": "kruskal_wallis.significant_at_0_05",
            },
        ],
    })
    finding = FindingComposer().compose(
        state=state,
        question="Compare sales",
        trigger="conversational",
        final_response_content=payload,
        model_id="test",
        provider="test",
        temperature=0.0,
    )

    assert [c.metric_name for c in finding.numerical_claims] == ["east_mean"]
    joined = " | ".join(finding.unverified_numerical_claims)
    assert "unknown source_call_id" in joined
    assert "not found" in joined
    assert "value mismatch" in joined
    assert "not numeric" in joined
    assert "99%" in finding.unverified_numerical_claims


def test_composer_legacy_mode_extracts_verified_claims_from_result_data() -> None:
    state, _ = _state_with_group_stats()
    finding = FindingComposer().compose(
        state=state,
        question="Compare sales",
        trigger="conversational",
        final_response_content="CONCLUSION: East mean is 150.25 and fake value is 777.",
        model_id="test",
        provider="test",
        temperature=0.0,
    )

    assert len(finding.numerical_claims) == 1
    assert finding.numerical_claims[0].source_call_id == "call-grp-1"
    assert finding.numerical_claims[0].result_path == "groups.East.mean"
    assert finding.numerical_claims[0].value == 150.25
    assert finding.unverified_numerical_claims == ["777"]


def test_investigation_record_persists_numerical_claims() -> None:
    record_dir = Path(".pytest-records") / str(uuid.uuid4())
    record_dir.mkdir(parents=True)
    state, _ = _state_with_group_stats()
    finding = FindingComposer().compose(
        state=state,
        question="East mean?",
        trigger="conversational",
        final_response_content=json.dumps({
            "conclusion": "East mean is 150.25.",
            "numerical_claims": [
                NumericalClaim(
                    metric_name="east_mean",
                    value=150.25,
                    unit="USD",
                    source_call_id="call-grp-1",
                    result_path="groups.East.mean",
                ).model_dump()
            ],
        }),
        model_id="test",
        provider="test",
        temperature=0.0,
    )
    try:
        store = InvestigationRecord(record_dir)
        store.save(finding)
        saved = store.load_session("claims-session")[0]
        assert len(saved["numerical_claims"]) == 1
        assert saved["numerical_claims"][0]["result_path"] == "groups.East.mean"
        assert len(saved["finding"]["numerical_claims"]) == 1
    finally:
        shutil.rmtree(record_dir)
