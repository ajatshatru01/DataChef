"""Public HTTP contracts. Reuse analytical models where their fields are public."""

from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from datachef.context.models import DatasetProfile, Finding


class Error(BaseModel):
    code: str
    detail: str


class Health(BaseModel):
    status: str
    version: str
    session_id: str
    dataset_loaded: bool


class Models(BaseModel):
    provider: str
    model: str
    providers: list[str]
    local_models: list[str]
    hf_model_id: str


class Dataset(BaseModel):
    dataset_id: UUID
    session_id: str
    profile: DatasetProfile


class Column(BaseModel):
    name: str
    dtype: str


class Preview(BaseModel):
    columns: list[Column]
    rows: list[dict[str, Any]]
    total_rows: int
    offset: int
    limit: int


class RequestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NewSession(RequestBody):
    dataset_id: UUID


class SessionInfo(BaseModel):
    session_id: str
    is_active: bool
    dataset_id: UUID | None
    n_findings: int
    active_job_id: UUID | None


class Findings(BaseModel):
    session_id: str
    is_active: bool
    findings: list[Finding]


class Investigation(RequestBody):
    question: str = Field(min_length=1, pattern=r"\S")


class Discovery(RequestBody):
    indices: list[Annotated[int, Field(ge=0)]] | None = Field(default=None, min_length=1)
    max_candidates: int | None = Field(default=None, ge=1)


JobStatus = Literal["running", "completed", "failed", "cancelled"]


class Job(BaseModel):
    job_id: UUID
    session_id: str
    status: JobStatus
    event_count: int
    error: Error | None = None
