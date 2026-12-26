"""Tests for end-to-end NumericalClaim wiring in FindingDraft, FindingComposer, and persistence."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from datachef.agent.finding_composer import FindingComposer
from datachef.context.models import (
    DatasetProfile,
    Finding,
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


def test_composer_legacy_mode_marks_undeclared_numbers_unverified() -> None:
    """Matching values without declared numerical_claims must never be implicitly verified."""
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

    assert finding.numerical_claims == []
    assert finding.unverified_numerical_claims == ["150.25", "777"]
    assert any(
        "Numerical claims without explicit source references could not be verified." in lim
        for lim in finding.limitations
    )


def test_matching_value_in_summary_only_is_unverified() -> None:
    """Values appearing only in result_summary (empty result_data) must stay unverified."""
    state = InvestigationState(session_id="summary-only-session")
    state.add_tool_record(
        ToolCallRecord(
            call_id="call-summary-only",
            turn_index=1,
            tool_name="get_column_stats",
            arguments={"columns": ["sales"]},
            result_data={},
            result_summary="East mean sales is 150.25.",
        )
    )

    legacy_finding = FindingComposer().compose(
        state=state,
        question="East mean?",
        trigger="conversational",
        final_response_content="CONCLUSION: East mean is 150.25.",
        model_id="test",
        provider="test",
        temperature=0.0,
    )
    assert legacy_finding.numerical_claims == []
    assert legacy_finding.unverified_numerical_claims == ["150.25"]

    declared_finding = FindingComposer().compose(
        state=state,
        question="East mean?",
        trigger="conversational",
        final_response_content=json.dumps({
            "conclusion": "East mean is 150.25.",
            "numerical_claims": [
                {
                    "metric_name": "east_mean",
                    "value": 150.25,
                    "source_call_id": "call-summary-only",
                    "result_path": "groups.East.mean",
                }
            ],
        }),
        model_id="test",
        provider="test",
        temperature=0.0,
    )
    assert declared_finding.numerical_claims == []
    assert any("not found" in msg for msg in declared_finding.unverified_numerical_claims)


def test_legacy_finding_record_loaded_from_storage_remains_readable() -> None:
    """An existing NDJSON record written without numerical_claims loads cleanly."""
    record_dir = Path(".pytest-records") / str(uuid.uuid4())
    record_dir.mkdir(parents=True)
    legacy_record = {
        "record_id": "legacy-rec-1",
        "session_id": "legacy-session",
        "dataset_fingerprint": "sha256:legacy",
        "trigger": "conversational",
        "question": "Average sales?",
        "tool_calls": [],
        "conclusion": "Average sales is 150.25.",
        "interpretation": "",
        "limitations": [],
        "unverified_numerical_claims": ["150.25"],
        "model_config": {"model_id": "test", "provider": "test", "temperature": 0.2},
        "hit_limit": False,
        "limit_reason": None,
        "turn_count": 1,
        "tool_call_count": 0,
        "error": None,
        "created_at": "2026-01-01T00:00:00+00:00",
        "finding": {
            "conclusion": "Average sales is 150.25.",
            "evidence": [],
            "interpretation": "",
            "limitations": [],
            "unverified_numerical_claims": ["150.25"],
        },
    }
    try:
        (record_dir / "legacy-session.ndjson").write_text(
            json.dumps(legacy_record) + "\n",
            encoding="utf-8",
        )
        store = InvestigationRecord(record_dir)
        loaded = store.load_session("legacy-session")
        assert len(loaded) == 1
        assert loaded[0]["conclusion"] == "Average sales is 150.25."
        finding = Finding.model_validate({
            "session_id": loaded[0]["session_id"],
            "trigger": loaded[0]["trigger"],
            "question": loaded[0]["question"],
            **loaded[0]["finding"],
        })
        assert finding.numerical_claims == []
        assert finding.unverified_numerical_claims == ["150.25"]
    finally:
        shutil.rmtree(record_dir)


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


def test_coincidental_match_across_unrelated_tool_results_is_rejected() -> None:
    """A matching number in call A must NOT verify a claim referencing call B or a wrong path."""
    state = InvestigationState(session_id="coincidental-session")
    call_a = ToolCallRecord(
        call_id="call-a",
        turn_index=1,
        tool_name="get_column_stats",
        arguments={"columns": ["sales"]},
        result_data={"sales": {"mean": 150.25, "median": 80.0, "n_valid": 100}},
        result_summary="sales mean=150.25 median=80.0 n_valid=100",
    )
    call_b = ToolCallRecord(
        call_id="call-b",
        turn_index=2,
        tool_name="get_column_stats",
        arguments={"columns": ["profit"]},
        result_data={"profit": {"mean": 42.0, "n_valid": 50}},
        result_summary="profit mean=42.0 n_valid=50",
    )
    state.add_tool_record(call_a)
    state.add_tool_record(call_b)

    payload = json.dumps({
        "conclusion": "Profit mean is 150.25 and sales median is 150.25.",
        "numerical_claims": [
            {
                "metric_name": "profit_mean",
                "value": 150.25,
                "source_call_id": "call-b",
                "result_path": "profit.mean",
            },
            {
                "metric_name": "sales_median",
                "value": 150.25,
                "source_call_id": "call-a",
                "result_path": "sales.median",
            },
        ],
    })
    finding = FindingComposer().compose(
        state=state,
        question="Compare profit mean and sales median",
        trigger="conversational",
        final_response_content=payload,
        model_id="test",
        provider="test",
        temperature=0.0,
    )

    assert finding.numerical_claims == []
    assert len(finding.unverified_numerical_claims) == 2
    assert all("value mismatch" in msg for msg in finding.unverified_numerical_claims)


def test_rounding_counts_percentages_and_ratios_verification() -> None:
    """Verify exact counts, rounded floats, percentage/ratio scaling, and no double-scaling."""
    state = InvestigationState(session_id="units-session")
    rec = ToolCallRecord(
        call_id="call-units",
        turn_index=1,
        tool_name="custom_stats",
        arguments={},
        result_data={
            "mean_val": 12.3456,
            "small_val": 0.0123,
            "sub_one": 0.4,
            "n_rows": 100,
            "conversion_rate": 0.125,
            "null_pct": 0.5,
            "missing_pct": 25.0,
            "win_ratio": 0.75,
        },
        result_summary="metrics computed",
    )
    state.add_tool_record(rec)

    payload = json.dumps({
        "conclusion": (
            "Mean is 12.3 (or 12), small metric is 0.01, rows=100, "
            "conversion rate is 12.5%, null rate is 0.5%, missing ratio is 0.25, "
            "win ratio is 0.75, and bogus spike is 1250%."
        ),
        "numerical_claims": [
            {"metric_name": "mean_1dp", "value": 12.3, "source_call_id": "call-units", "result_path": "mean_val"},
            {"metric_name": "mean_int", "value": 12, "source_call_id": "call-units", "result_path": "mean_val"},
            {"metric_name": "small_2dp", "value": 0.01, "source_call_id": "call-units", "result_path": "small_val"},
            {"metric_name": "count_exact", "value": 100, "unit": "count", "source_call_id": "call-units", "result_path": "n_rows"},
            {"metric_name": "conv_pct", "value": 12.5, "unit": "%", "source_call_id": "call-units", "result_path": "conversion_rate"},
            {"metric_name": "null_pct_ok", "value": 0.5, "unit": "%", "source_call_id": "call-units", "result_path": "null_pct"},
            {"metric_name": "missing_ratio", "value": 0.25, "unit": "ratio", "source_call_id": "call-units", "result_path": "missing_pct"},
            {"metric_name": "win_ratio", "value": 0.75, "unit": "ratio", "source_call_id": "call-units", "result_path": "win_ratio"},
            # Must be rejected:
            {"metric_name": "bad_round", "value": 12.4, "source_call_id": "call-units", "result_path": "mean_val"},
            {"metric_name": "bad_zero_round", "value": 0, "source_call_id": "call-units", "result_path": "sub_one"},
            {"metric_name": "bad_count_round", "value": 100.4, "unit": "count", "source_call_id": "call-units", "result_path": "n_rows"},
            {"metric_name": "double_scaled_pct", "value": 50.0, "unit": "%", "source_call_id": "call-units", "result_path": "null_pct"},
        ],
    })
    finding = FindingComposer().compose(
        state=state,
        question="Summarize metrics",
        trigger="conversational",
        final_response_content=payload,
        model_id="test",
        provider="test",
        temperature=0.0,
    )

    verified_names = {c.metric_name for c in finding.numerical_claims}
    assert verified_names == {
        "mean_1dp",
        "mean_int",
        "small_2dp",
        "count_exact",
        "conv_pct",
        "null_pct_ok",
        "missing_ratio",
        "win_ratio",
    }
    unverified_joined = " | ".join(finding.unverified_numerical_claims)
    for bad in ("bad_round", "bad_zero_round", "bad_count_round", "double_scaled_pct", "1250%"):
        assert bad in unverified_joined


def test_prose_decimal_precision_prevents_loose_rounding_match() -> None:
    """In prose cross-checking against a verified claim, '12.30' (2 dp) must not match 12.34."""
    state = InvestigationState(session_id="precision-session")
    state.add_tool_record(
        ToolCallRecord(
            call_id="call-prec",
            turn_index=1,
            tool_name="get_column_stats",
            arguments={},
            result_data={"x": {"mean": 12.34}},
            result_summary="mean 12.34",
        )
    )
    finding = FindingComposer().compose(
        state=state,
        question="Mean of x?",
        trigger="conversational",
        final_response_content=json.dumps({
            "conclusion": "The mean is 12.30.",
            "numerical_claims": [
                {
                    "metric_name": "mean",
                    "value": 12.34,
                    "source_call_id": "call-prec",
                    "result_path": "x.mean",
                }
            ],
        }),
        model_id="test",
        provider="test",
        temperature=0.0,
    )
    assert len(finding.numerical_claims) == 1
    assert finding.unverified_numerical_claims == ["12.30"]

