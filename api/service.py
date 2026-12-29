"""Dataset ingestion, history and export services shared by both APIs."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException, UploadFile
from fastapi.responses import Response

from api.common import _json_safe, provider_failure_fields
from api.schemas import Findings
from api.session import AppSession
from api.uploads import parse_upload
from datachef.persistence.investigation_record import InvestigationRecord

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _normalize_disk_record(rec: dict[str, Any], index: int) -> dict[str, Any]:
    """Convert an NDJSON record from InvestigationRecord into the Finding JSON contract."""
    failure = rec.get("error")
    nested = rec.get("finding") or {}
    model_cfg = rec.get("model_config") or {}
    tool_calls = rec.get("tool_calls") or []
    evidence = nested.get("evidence") or []
    # An explicitly empty evidence list means the composer rejected all calls.
    if "evidence" not in nested and tool_calls:
        successful = [
            tc for tc in tool_calls if tc.get("validation_passed") and tc.get("execution_succeeded")
        ]
        evidence = [
            {
                "call_id": tc.get("call_id", ""),
                "turn_index": tc.get("turn_index", 0),
                "tool_name": tc.get("tool_name", ""),
                "arguments": tc.get("arguments", {}),
                "result_summary": tc.get("result_summary", ""),
                "result_data": tc.get("result_data", {}),
                "chart_json": None,
                "execution_time_ms": tc.get("execution_time_ms", 0),
                "execution_succeeded": tc.get("execution_succeeded", True),
                "result_truncated": tc.get("result_truncated", False),
                "timestamp": tc.get("timestamp"),
                "is_primary": i == len(successful) - 1,
            }
            for i, tc in enumerate(successful)
        ]

    return {
        "finding_id": rec.get("finding_id")
        or rec.get("record_id")
        or f"disk-{rec.get('session_id', 's')}-{index}",
        "session_id": rec.get("session_id", ""),
        "dataset_fingerprint": rec.get("dataset_fingerprint", ""),
        "trigger": rec.get("trigger", "conversational"),
        "question": rec.get("question", "Untitled Investigation"),
        "conclusion": nested.get("conclusion") or rec.get("conclusion", ""),
        "evidence": evidence,
        "tool_call_log": tool_calls,
        "interpretation": nested.get("interpretation") or rec.get("interpretation", ""),
        "limitations": nested.get("limitations") or rec.get("limitations", []),
        "unverified_numerical_claims": (
            nested.get("unverified_numerical_claims") or rec.get("unverified_numerical_claims", [])
        ),
        "numerical_claims": nested.get("numerical_claims") or rec.get("numerical_claims", []),
        "tool_call_count": rec.get("tool_call_count", len(tool_calls)),
        "turn_count": rec.get("turn_count", 0),
        "hit_limit": bool(rec.get("hit_limit", False)),
        "limit_reason": rec.get("limit_reason"),
        "model_id": model_cfg.get("model_id", ""),
        "provider": model_cfg.get("provider", ""),
        "temperature": model_cfg.get("temperature", 0.2),
        "created_at": rec.get("created_at") or datetime.now(timezone.utc).isoformat(),
        **(provider_failure_fields(failure) if failure else {"error": None}),
    }


def _generate_markdown_report(findings: list[dict[str, Any]], dataset_name: str) -> str:
    lines = [
        "# DataChef Investigation Monograph",
        f"> **Dataset:** `{dataset_name}` · **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "---",
        "",
    ]
    for idx, f in enumerate(findings, 1):
        lines.append(f"## FIG. {idx:02d} — {f.get('question', 'Untitled')}")
        lines.append(
            f"- **Trigger:** `{f.get('trigger', 'conversational')}` · "
            f"**Tool calls:** {f.get('tool_call_count', 0)} · **Turns:** {f.get('turn_count', 0)}"
        )
        if f.get("model_id"):
            lines.append(f"- **Model:** `{f.get('provider', '')} / {f.get('model_id', '')}`")
        lines.append("")
        lines.append("### Conclusion")
        lines.append(f.get("conclusion") or "_No conclusion recorded._")
        lines.append("")
        claims = f.get("numerical_claims") or []
        if claims:
            lines.append("### Verified Numerical Claims")
            lines.append("| Metric | Value | Unit | Source Call ID | Result Path |")
            lines.append("| :--- | ---: | :--- | :--- | :--- |")
            for c in claims:
                lines.append(
                    f"| `{c.get('metric_name', '')}` | `{c.get('value', '')}` | "
                    f"{c.get('unit') or ''} | `{c.get('source_call_id', '')}` | `{c.get('result_path', '')}` |"
                )
            lines.append("")
        unverified = f.get("unverified_numerical_claims") or []
        if unverified:
            lines.append(
                f"> **Warning — Unverified Claims:** {', '.join(str(x) for x in unverified)}"
            )
            lines.append("")
        if f.get("interpretation"):
            lines.append("### Interpretation")
            lines.append(f["interpretation"])
            lines.append("")
        lims = f.get("limitations") or []
        if lims:
            lines.append("### Limitations")
            for lim in lims:
                lines.append(f"- {lim}")
            lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def preview(
    session: AppSession,
    dataset_id: uuid.UUID | None,
    offset: int,
    limit: int,
) -> dict[str, Any]:
    df, _ = session.dataset(dataset_id)
    sliced = df.slice(offset, limit)
    rows = [_json_safe(row) for row in sliced.to_dicts()]
    return {
        "columns": [
            {"name": name, "dtype": str(dtype)}
            for name, dtype in zip(df.columns, df.dtypes, strict=True)
        ],
        "rows": rows,
        "total_rows": df.height,
        "offset": offset,
        "limit": limit,
    }


def list_sessions(session: AppSession) -> dict[str, Any]:
    state = session.state
    active_id = state.session_id
    disk_sessions = session.record_store.list_sessions()
    # Pre-migration records are shared local files without browser ownership.
    disk_sessions.extend(InvestigationRecord().list_sessions())
    result: list[dict[str, Any]] = []

    if state.findings:
        result.append(
            {
                "session_id": active_id,
                "is_active": True,
                "n_findings": len(state.findings),
                "first_question": state.findings[0].question,
                "created_at": state.findings[0].created_at.isoformat(),
                "dataset_name": state.dataset_profile.source_path if state.dataset_profile else "",
            }
        )

    for s in disk_sessions:
        if s["session_id"] == active_id and state.findings:
            continue
        result.append(
            {
                "session_id": s["session_id"],
                "is_active": s["session_id"] == active_id,
                "n_findings": s["n_findings"],
                "first_question": s.get("first_question", ""),
                "created_at": s.get("created_at", ""),
                "dataset_name": "",
            }
        )

    return {"active_session_id": active_id, "sessions": result}


def get_session_findings(
    session: AppSession, session_id: str, *, strict: bool = False
) -> dict[str, Any]:
    state = session.state
    if not _SESSION_ID_RE.fullmatch(session_id):
        raise HTTPException(status_code=400, detail="Invalid session_id format.")

    if session_id == state.session_id and state.findings:
        findings = [_json_safe(f.model_dump(mode="json")) for f in state.findings]
        return {"session_id": session_id, "is_active": True, "findings": findings}

    records = session.record_store.load_session(session_id) or InvestigationRecord().load_session(
        session_id
    )
    if not records:
        if strict and session_id != state.session_id:
            raise HTTPException(404, "Session not found.")
        return {
            "session_id": session_id,
            "is_active": session_id == state.session_id,
            "findings": [],
        }

    findings = [_json_safe(_normalize_disk_record(rec, idx)) for idx, rec in enumerate(records)]
    return {"session_id": session_id, "is_active": False, "findings": findings}


def export_session(
    session: AppSession,
    session_id: str,
    format: str,
    *,
    strict: bool = False,
) -> Response:
    state = session.state
    data = get_session_findings(session, session_id, strict=strict)
    if strict:
        # Keep attachment fields identical to the public JSON contract.
        data = Findings.model_validate(data).model_dump(mode="json")
    findings = data["findings"]
    short = session_id[:8]

    if format == "json":
        content = json.dumps(findings, indent=2, default=str)
        return Response(
            content=content,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="datachef_{short}.json"'},
        )
    if format == "ndjson":
        content = "\n".join(json.dumps(f, default=str) for f in findings)
        return Response(
            content=content,
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="datachef_{short}.ndjson"'},
        )
    dataset_name = (
        state.dataset_profile.source_path
        if state.dataset_profile and session_id == state.session_id
        else f"Session {short}"
    )
    content = _generate_markdown_report(findings, dataset_name)
    return Response(
        content=content,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="datachef_monograph_{short}.md"'},
    )


def upload(session: AppSession, file: UploadFile):
    df, name = parse_upload(file)
    profile, sid, dataset_id = session.set_dataframe(df, name)
    return {
        "dataset_id": dataset_id,
        "session_id": sid,
        "profile": _json_safe(profile.model_dump(mode="json")),
    }
