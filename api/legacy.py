"""Compatibility endpoints for the React app and benchmark adapter."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import polars as pl
from fastapi import APIRouter, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse

from api import jobs, service
from api.common import (
    DiscoveryRunRequest,
    InvestigateRequest,
    PayloadPreviewRequest,
    PreviewOffset,
    PrivacyUpdateRequest,
    ProviderUpdateRequest,
    Session,
    _json_safe,
)
from api.samples import build_ecommerce_sample, build_titanic_sample
from api.session import AppSession
from datachef import config
from datachef.analytics.discovery_engine import DiscoveryEngine

app = APIRouter()


@app.get("/api/health")
def health(session: Session) -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "0.1.0",
        "session_id": session.state.session_id,
        "dataset_loaded": session.dataset_store.is_loaded(),
    }


@app.get("/api/provider/status")
def get_provider_status(session: Session) -> dict[str, Any]:
    return session.provider_status()


@app.put("/api/provider/settings")
def update_provider_settings(session: Session, payload: ProviderUpdateRequest) -> dict[str, Any]:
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
def test_provider(session: Session, payload: ProviderUpdateRequest | None = None) -> dict[str, Any]:
    return session.test_provider(payload.model_dump() if payload else None)


@app.get("/api/privacy/settings")
def get_privacy_settings(session: Session) -> dict[str, Any]:
    return session.privacy_settings()


@app.put("/api/privacy/settings")
def update_privacy_settings(session: Session, payload: PrivacyUpdateRequest) -> dict[str, Any]:
    try:
        return session.update_privacy_settings(
            redact_categorical_values=payload.redact_categorical_values,
            max_column_name_length=payload.max_column_name_length,
            max_categorical_value_length=payload.max_categorical_value_length,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/privacy/preview")
def preview_outbound_payload(
    session: Session, payload: PayloadPreviewRequest | None = None
) -> dict[str, Any]:
    body = payload or PayloadPreviewRequest()
    return _json_safe(
        session.outbound_payload_preview(
            question=body.question,
            discovery_mode=body.discovery_mode,
        )
    )


# ---------------------------------------------------------------------------
# Routes: Dataset Ingestion & Profiling
# ---------------------------------------------------------------------------


@app.post("/api/dataset/upload")
def upload_dataset(session: Session, file: UploadFile):
    result = service.upload(session, file)
    result.pop("dataset_id")
    return result


@app.post("/api/dataset/sample/{name}")
def load_sample_dataset(session: Session, name: str) -> dict[str, Any]:
    key = name.strip().lower()
    if key == "ecommerce":
        df, source_path = build_ecommerce_sample()
    elif key == "titanic":
        df, source_path = build_titanic_sample()
    else:
        raise HTTPException(status_code=404, detail=f"Unknown sample dataset '{name}'.")

    profile, session_id, _ = session.set_dataframe(df, source_path=source_path)
    return _json_safe({"profile": profile.model_dump(mode="json"), "session_id": session_id})


@app.get("/api/dataset/profile")
def get_dataset_profile(session: Session) -> dict[str, Any]:
    state = session.state
    if state.dataset_profile is None:
        raise HTTPException(status_code=404, detail="No dataset loaded.")
    return _json_safe(
        {
            "profile": state.dataset_profile.model_dump(mode="json"),
            "session_id": state.session_id,
        }
    )


@app.get("/api/dataset/preview")
def get_dataset_preview(
    session: Session, offset: PreviewOffset = 0, limit: int = Query(25, ge=1, le=100)
):
    return service.preview(session, None, offset, limit)


@app.get("/api/dataset/sparklines")
def get_dataset_sparklines(session: Session) -> dict[str, Any]:
    df, profile = session.dataset()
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
                "labels": [f"{edges[i]:.1f}–{edges[i + 1]:.1f}" for i in range(len(counts))],
            }
        elif col.inferred_role == "categorical":
            vc = (
                df[col.name]
                .drop_nulls()
                .cast(pl.Utf8)
                .rename("value")
                .value_counts()
                .sort("count", descending=True)
                .head(6)
            )
            result[col.name] = {
                "kind": "bars",
                "values": [int(x) for x in vc["count"].to_list()],
                "labels": [str(x) for x in vc["value"].to_list()],
            }
        else:
            result[col.name] = {"kind": "none", "values": []}

    return result


def _stream_run(session: AppSession, payload: InvestigateRequest | DiscoveryRunRequest):
    return jobs.stream_events(jobs.start(session, payload), owner=session)


@app.post("/api/runs/{run_id}/cancel")
def cancel_run(session: Session, run_id: uuid.UUID) -> dict[str, bool]:
    session.cancel(run_id)
    return {"ok": True}


@app.post("/api/investigate")
def investigate(session: Session, payload: InvestigateRequest) -> StreamingResponse:
    if not payload.question.strip():
        raise HTTPException(400, "Question cannot be empty.")
    return _stream_run(session, payload)


@app.get("/api/discovery/candidates")
def get_discovery_candidates(session: Session) -> dict[str, Any]:
    try:
        df, profile = session.dataset()
    except HTTPException as exc:
        raise HTTPException(400, "Load a dataset first.") from exc
    candidates = DiscoveryEngine().run(profile, df=df)
    return _json_safe(
        {
            "max_candidates": config.MAX_DISCOVERY_CANDIDATES,
            "candidates": [
                {**c.model_dump(mode="json"), "index": idx} for idx, c in enumerate(candidates)
            ],
        }
    )


@app.post("/api/discovery/run")
def run_discovery(session: Session, payload: DiscoveryRunRequest) -> StreamingResponse:
    return _stream_run(session, payload)


# ---------------------------------------------------------------------------
# Routes: Sessions, Audit Log & Exports
# ---------------------------------------------------------------------------


@app.get("/api/sessions")
def list_sessions(session: Session):
    return service.list_sessions(session)


@app.get("/api/sessions/{session_id}")
def get_session_findings(session: Session, session_id: str):
    return service.get_session_findings(session, session_id)


@app.get("/api/sessions/{session_id}/export")
def export_session(
    session: Session, session_id: str, format: str = Query("json", pattern="^(json|md|ndjson)$")
):
    return service.export_session(session, session_id, format)


@app.post("/api/session/reset")
def reset_session(session: Session) -> dict[str, Any]:
    return {"session_id": session.reset()}
