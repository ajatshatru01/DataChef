from __future__ import annotations

import json
import math
import re
import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import Depends, Query
from pydantic import BaseModel, Field

from api.session import AppSession, get_session

Session = Annotated[AppSession, Depends(get_session)]
# Polars slice offsets are signed 64-bit integers.
PreviewOffset = Annotated[int, Query(ge=0, le=2**63 - 1)]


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


class ProviderUpdateRequest(BaseModel):
    provider: str
    ollama_host: str | None = None
    ollama_model: str | None = None
    hf_api_key: str | None = None
    hf_model_id: str | None = None


class PrivacyUpdateRequest(BaseModel):
    redact_categorical_values: bool | None = None
    max_column_name_length: int | None = Field(default=None, ge=4, le=1024)
    max_categorical_value_length: int | None = Field(default=None, ge=4, le=4096)


class PayloadPreviewRequest(BaseModel):
    question: str | None = None
    discovery_mode: bool = False


class RunRequest(BaseModel):
    run_id: uuid.UUID = Field(default_factory=uuid.uuid4)


class InvestigateRequest(RunRequest):
    question: str


class DiscoveryRunRequest(RunRequest):
    indices: list[int] | None = None
    max_candidates: int | None = Field(default=None, ge=1)


def provider_failure_fields(message: str) -> dict[str, Any]:
    """Allowlist HTTP status, never return arbitrary provider bodies or local paths."""
    match = re.search(r"\bstatus ([45]\d{2})\b", message)
    suffix = f" (status {match[1]})" if match else ""
    # Older records could include exception text in any field derived from prose.
    return {
        "error": f"Inference failed{suffix}. Check the provider settings.",
        "conclusion": "Investigation failed.",
        "interpretation": "",
        "limitations": [],
        "numerical_claims": [],
        "unverified_numerical_claims": [],
    }
