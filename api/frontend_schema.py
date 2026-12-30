"""Export a build-only OpenAPI document without publishing internal routes."""

import json
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.routing import APIRoute
from pydantic import BaseModel

from api import legacy, schemas, v1
from datachef.context.models import CandidateFinding, DatasetProfile


class Profile(BaseModel):
    profile: DatasetProfile
    session_id: str


class SparklineData(BaseModel):
    kind: Literal["histogram", "bars", "empty", "none"]
    values: list[int]
    labels: list[str] | None = None


class IndexedCandidate(CandidateFinding):
    index: int


class Candidates(BaseModel):
    candidates: list[IndexedCandidate]
    max_candidates: int


class SessionSummary(BaseModel):
    session_id: str
    is_active: bool
    n_findings: int
    first_question: str
    created_at: str
    dataset_name: str


class Sessions(BaseModel):
    active_session_id: str
    sessions: list[SessionSummary]


class Reset(BaseModel):
    session_id: str


class ProviderStatus(BaseModel):
    provider: str
    model: str
    ollama_host: str
    ollama_model: str
    hf_model_id: str
    has_hf_api_key: bool
    connected: bool
    model_available: bool | None
    local_models: list[str]
    errors: list[str]


class ProviderTestResult(BaseModel):
    ok: bool
    reachable: bool
    model_available: bool
    latency_ms: float
    local_models: list[str]
    message: str


class PrivacySettings(BaseModel):
    redact_categorical_values: bool
    max_column_name_length: int
    max_categorical_value_length: int


class OutboundPayloadMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class OutboundPayloadGuarantees(BaseModel):
    includes_raw_rows: bool
    includes_source_path: bool
    includes_sample_values: bool
    dataset_metadata_format: str
    system_prompt_contains_dataset_content: bool
    categorical_values_redacted: bool


class OutboundPayloadPreview(BaseModel):
    provider: str
    model: str
    is_remote_provider: bool
    dataset_loaded: bool
    messages: list[OutboundPayloadMessage]
    tools: list[dict[str, Any]]
    tool_names: list[str]
    tool_count: int
    token_estimate: int
    privacy_config: PrivacySettings
    guarantees: OutboundPayloadGuarantees
    excluded_fields: list[str]


# Supply response metadata only for generation. Do not reserialize legacy data.
RESPONSES = {
    legacy.upload_dataset: Profile,
    legacy.load_sample_dataset: Profile,
    legacy.get_dataset_profile: Profile,
    legacy.get_dataset_preview: schemas.Preview,
    legacy.get_dataset_sparklines: dict[str, SparklineData],
    legacy.get_discovery_candidates: Candidates,
    legacy.list_sessions: Sessions,
    legacy.get_session_findings: schemas.Findings,
    legacy.reset_session: Reset,
    legacy.get_provider_status: ProviderStatus,
    legacy.update_provider_settings: ProviderStatus,
    legacy.test_provider: ProviderTestResult,
    legacy.get_privacy_settings: PrivacySettings,
    legacy.update_privacy_settings: PrivacySettings,
    legacy.preview_outbound_payload: OutboundPayloadPreview,
}


def frontend_schema() -> dict[str, Any]:
    app = FastAPI()
    app.include_router(v1.router)
    for route in legacy.app.routes:
        if isinstance(route, APIRoute) and route.methods:
            app.add_api_route(
                route.path,
                route.endpoint,
                methods=sorted(route.methods),
                response_model=RESPONSES.get(route.endpoint, route.response_model),
                responses={422: {"model": schemas.Error}},
            )
    return app.openapi()


if __name__ == "__main__":
    print(json.dumps(frontend_schema()))
