"""FastAPI application exposing DataChef's local analytical engine over HTTP + SSE."""

from __future__ import annotations

import asyncio
import io
import json
import math
import queue
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from api.samples import build_ecommerce_sample, build_titanic_sample
from api.session import session
from datachef.analytics.discovery_engine import DiscoveryEngine

MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")

app = FastAPI(title="DataChef API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "OPTIONS"],
    allow_headers=["Content-Type"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (datetime,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if hasattr(value, "isoformat") and not isinstance(value, str):
        try:
            return value.isoformat()
        except Exception:
            return str(value)
    return value


def _sse(event: str, data: Any) -> str:
    payload = json.dumps(_json_safe(data), default=str)
    return f"event: {event}\ndata: {payload}\n\n"


def _normalize_disk_record(rec: dict[str, Any], index: int) -> dict[str, Any]:
    """Convert an NDJSON record from InvestigationRecord into the Finding JSON contract."""
    nested = rec.get("finding") or {}
    model_cfg = rec.get("model_config") or {}
    tool_calls = rec.get("tool_calls") or []
    evidence = nested.get("evidence") or []
    if not evidence and tool_calls:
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
                "is_primary": i == 0,
            }
            for i, tc in enumerate(tool_calls)
        ]

    return {
        "finding_id": rec.get("record_id") or f"disk-{rec.get('session_id', 's')}-{index}",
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
            nested.get("unverified_numerical_claims")
            or rec.get("unverified_numerical_claims", [])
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
        "error": rec.get("error"),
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
            lines.append(f"> **Warning — Unverified Claims:** {', '.join(str(x) for x in unverified)}")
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


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class ProviderUpdateRequest(BaseModel):
    provider: str
    ollama_host: str | None = None
    ollama_model: str | None = None
    hf_api_key: str | None = None
    hf_model_id: str | None = None


class InvestigateRequest(BaseModel):
    question: str


class DiscoveryRunRequest(BaseModel):
    indices: list[int] | None = None
    max_candidates: int = 6


# ---------------------------------------------------------------------------
# Routes: Health & Provider
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "0.1.0",
        "session_id": session.state.session_id,
        "dataset_loaded": session.dataset_store.is_loaded(),
    }


@app.get("/api/provider/status")
def get_provider_status() -> dict[str, Any]:
    return session.provider_status()


@app.put("/api/provider/settings")
def update_provider_settings(payload: ProviderUpdateRequest) -> dict[str, Any]:
    try:
        return session.update_provider(
            provider=payload.provider,
            ollama_host=payload.ollama_host,
            ollama_model=payload.ollama_model,
            hf_api_key=payload.hf_api_key,
            hf_model_id=payload.hf_model_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/provider/test")
def test_provider(payload: ProviderUpdateRequest | None = None) -> dict[str, Any]:
    return session.test_provider(payload.model_dump() if payload else None)


# ---------------------------------------------------------------------------
# Routes: Dataset Ingestion & Profiling
# ---------------------------------------------------------------------------


@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = Path(file.filename or "dataset.csv").name
    ext = Path(filename).suffix.lower()
    if ext not in {".csv", ".parquet"}:
        raise HTTPException(status_code=400, detail="Only .csv and .parquet files are supported.")

    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 200 MB limit.")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        buffer = io.BytesIO(data)
        df = pl.read_csv(buffer, infer_schema_length=10000) if ext == ".csv" else pl.read_parquet(buffer)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse {filename}: {exc}") from exc

    if df.height == 0:
        raise HTTPException(status_code=400, detail="Dataset contains zero rows.")

    profile = session.set_dataframe(df, source_path=filename)
    return _json_safe({"profile": profile.model_dump(mode="json"), "session_id": session.state.session_id})


@app.post("/api/dataset/sample/{name}")
def load_sample_dataset(name: str) -> dict[str, Any]:
    key = name.strip().lower()
    if key == "ecommerce":
        df, source_path = build_ecommerce_sample()
    elif key == "titanic":
        df, source_path = build_titanic_sample()
    else:
        raise HTTPException(status_code=404, detail=f"Unknown sample dataset '{name}'.")

    profile = session.set_dataframe(df, source_path=source_path)
    return _json_safe({"profile": profile.model_dump(mode="json"), "session_id": session.state.session_id})


@app.get("/api/dataset/profile")
def get_dataset_profile() -> dict[str, Any]:
    if not session.dataset_store.is_loaded() or session.state.dataset_profile is None:
        raise HTTPException(status_code=404, detail="No dataset loaded.")
    return _json_safe(
        {
            "profile": session.state.dataset_profile.model_dump(mode="json"),
            "session_id": session.state.session_id,
        }
    )


@app.get("/api/dataset/preview")
def get_dataset_preview(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=25, ge=1, le=100),
) -> dict[str, Any]:
    if not session.dataset_store.is_loaded():
        raise HTTPException(status_code=404, detail="No dataset loaded.")
    df = session.dataset_store.get_frame()
    sliced = df.slice(offset, limit)
    rows = [_json_safe(row) for row in sliced.to_dicts()]
    return {
        "columns": [{"name": name, "dtype": str(dtype)} for name, dtype in zip(df.columns, df.dtypes, strict=True)],
        "rows": rows,
        "total_rows": df.height,
        "offset": offset,
        "limit": limit,
    }


@app.get("/api/dataset/sparklines")
def get_dataset_sparklines() -> dict[str, Any]:
    if not session.dataset_store.is_loaded() or session.state.dataset_profile is None:
        raise HTTPException(status_code=404, detail="No dataset loaded.")
    df = session.dataset_store.get_frame()
    profile = session.state.dataset_profile
    result: dict[str, Any] = {}

    for col in profile.columns:
        if col.inferred_role == "numeric":
            series = df[col.name].drop_nulls()
            if series.len() == 0:
                result[col.name] = {"kind": "empty", "values": []}
                continue
            arr = series.cast(pl.Float64).to_numpy()
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                result[col.name] = {"kind": "empty", "values": []}
                continue
            counts, edges = np.histogram(arr, bins=8)
            result[col.name] = {
                "kind": "histogram",
                "values": [int(c) for c in counts],
                "labels": [f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(len(counts))],
            }
        elif col.inferred_role == "categorical":
            vc = (
                df[col.name]
                .drop_nulls()
                .cast(pl.Utf8)
                .value_counts()
                .sort("count", descending=True)
                .head(6)
            )
            result[col.name] = {
                "kind": "bars",
                "values": [int(x) for x in vc["count"].to_list()],
                "labels": [str(x) for x in vc[col.name].to_list()],
            }
        else:
            result[col.name] = {"kind": "none", "values": []}

    return result


# ---------------------------------------------------------------------------
# Routes: Conversational Investigation (SSE)
# ---------------------------------------------------------------------------


@app.post("/api/investigate")
async def investigate(payload: InvestigateRequest) -> StreamingResponse:
    if not session.dataset_store.is_loaded() or session.state.dataset_profile is None:
        raise HTTPException(status_code=400, detail="Load a dataset before investigating.")
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    event_queue: queue.Queue[tuple[str, Any] | None] = queue.Queue()

    def on_step(step_name: str, step_payload: dict[str, Any]) -> None:
        event_queue.put(("step", {"step": step_name, "payload": step_payload}))

    def worker() -> None:
        try:
            agent = session.build_agent()
            finding = agent.investigate(question, on_step=on_step)
            session.record_store.save(finding, session_id=session.state.session_id)
            event_queue.put(("finding", finding.model_dump(mode="json")))
        except Exception as exc:
            event_queue.put(("error", {"message": str(exc)}))
        finally:
            event_queue.put(None)

    threading.Thread(target=worker, daemon=True).start()

    async def stream():
        while True:
            try:
                item = event_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.05)
                continue
            if item is None:
                yield _sse("done", {"ok": True})
                break
            event_name, data = item
            yield _sse(event_name, data)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Routes: Autonomous Discovery
# ---------------------------------------------------------------------------


@app.get("/api/discovery/candidates")
def get_discovery_candidates() -> dict[str, Any]:
    if not session.dataset_store.is_loaded() or session.state.dataset_profile is None:
        raise HTTPException(status_code=400, detail="Load a dataset first.")
    df = session.dataset_store.get_frame()
    engine = DiscoveryEngine()
    candidates = engine.run(session.state.dataset_profile, df=df)
    return _json_safe(
        {
            "candidates": [
                {**c.model_dump(mode="json"), "index": idx}
                for idx, c in enumerate(candidates)
            ]
        }
    )


@app.post("/api/discovery/run")
async def run_discovery(payload: DiscoveryRunRequest) -> StreamingResponse:
    if not session.dataset_store.is_loaded() or session.state.dataset_profile is None:
        raise HTTPException(status_code=400, detail="Load a dataset first.")

    df = session.dataset_store.get_frame()
    engine = DiscoveryEngine()
    all_candidates = engine.run(session.state.dataset_profile, df=df)
    if payload.indices is not None:
        selected = [all_candidates[i] for i in payload.indices if 0 <= i < len(all_candidates)]
    else:
        selected = all_candidates[: max(1, min(payload.max_candidates, 12))]

    event_queue: queue.Queue[tuple[str, Any] | None] = queue.Queue()

    def on_step(step_name: str, step_payload: dict[str, Any]) -> None:
        event_queue.put(("step", {"step": step_name, "payload": step_payload}))

    def worker() -> None:
        try:
            agent = session.build_agent()
            for pos, cand in enumerate(selected, 1):
                event_queue.put(
                    (
                        "candidate_start",
                        {"position": pos, "total": len(selected), "description": cand.description},
                    )
                )
                finding = agent._investigate_candidate(cand, on_step=on_step)
                session.record_store.save(finding, session_id=session.state.session_id)
                event_queue.put(("finding", finding.model_dump(mode="json")))
        except Exception as exc:
            event_queue.put(("error", {"message": str(exc)}))
        finally:
            event_queue.put(None)

    threading.Thread(target=worker, daemon=True).start()

    async def stream():
        while True:
            try:
                item = event_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.05)
                continue
            if item is None:
                yield _sse("done", {"ok": True})
                break
            event_name, data = item
            yield _sse(event_name, data)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Routes: Sessions, Audit Log & Exports
# ---------------------------------------------------------------------------


@app.get("/api/sessions")
def list_sessions() -> dict[str, Any]:
    active_id = session.state.session_id
    disk_sessions = session.record_store.list_sessions()
    result: list[dict[str, Any]] = []

    if session.state.findings:
        result.append(
            {
                "session_id": active_id,
                "is_active": True,
                "n_findings": len(session.state.findings),
                "first_question": session.state.findings[0].question,
                "created_at": session.state.findings[0].created_at.isoformat(),
                "dataset_name": session.state.dataset_profile.source_path if session.state.dataset_profile else "",
            }
        )

    for s in disk_sessions:
        if s["session_id"] == active_id and session.state.findings:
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


@app.get("/api/sessions/{session_id}")
def get_session_findings(session_id: str) -> dict[str, Any]:
    if not _SESSION_ID_RE.fullmatch(session_id):
        raise HTTPException(status_code=400, detail="Invalid session_id format.")

    if session_id == session.state.session_id and session.state.findings:
        findings = [_json_safe(f.model_dump(mode="json")) for f in session.state.findings]
        return {"session_id": session_id, "is_active": True, "findings": findings}

    records = session.record_store.load_session(session_id)
    if not records:
        return {"session_id": session_id, "is_active": session_id == session.state.session_id, "findings": []}

    findings = [_json_safe(_normalize_disk_record(rec, idx)) for idx, rec in enumerate(records)]
    return {"session_id": session_id, "is_active": False, "findings": findings}


@app.get("/api/sessions/{session_id}/export")
def export_session(session_id: str, format: str = Query(default="json", pattern="^(json|md|ndjson)$")) -> Response:
    data = get_session_findings(session_id)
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
        session.state.dataset_profile.source_path
        if session.state.dataset_profile and session_id == session.state.session_id
        else f"Session {short}"
    )
    content = _generate_markdown_report(findings, dataset_name)
    return Response(
        content=content,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="datachef_monograph_{short}.md"'},
    )


@app.post("/api/session/reset")
def reset_session() -> dict[str, Any]:
    new_id = session.reset()
    return {"session_id": new_id or str(uuid.uuid4())}
