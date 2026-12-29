"""Versioned operations for the current cookie or browser/tab workspace."""

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Header, Query, Response, UploadFile
from fastapi.responses import StreamingResponse

from api import jobs, service
from api import schemas as dto
from api.common import DiscoveryRunRequest, InvestigateRequest, PreviewOffset, Session

router = APIRouter(
    prefix="/api/v1",
    responses={status: {"model": dto.Error} for status in (400, 404, 409, 413, 422, 500, 503)},
)


@router.get("/health", response_model=dto.Health, tags=["System"])
def health(session: Session):
    return session.health()


@router.get("/models", response_model=dto.Models, tags=["System"])
def models(session: Session):
    """Supported providers, installed Ollama models and configured hosted model."""
    return session.models()


@router.post("/datasets", status_code=201, response_model=dto.Dataset, tags=["Datasets"])
def upload(session: Session, file: UploadFile):
    """Load CSV or Parquet, replacing the active dataset and opening a session."""
    return service.upload(session, file)


@router.get("/datasets/{dataset_id}/profile", response_model=dto.Dataset, tags=["Datasets"])
def profile(session: Session, dataset_id: UUID):
    return session.profile(dataset_id)


@router.get("/datasets/{dataset_id}/preview", response_model=dto.Preview, tags=["Datasets"])
def preview(
    session: Session,
    dataset_id: UUID,
    offset: PreviewOffset = 0,
    limit: int = Query(25, ge=1, le=100),
):
    return service.preview(session, dataset_id, offset, limit)


@router.post("/sessions", status_code=201, response_model=dto.SessionInfo, tags=["Sessions"])
def create_session(session: Session, body: dto.NewSession):
    """Start a fresh conversation on the loaded dataset after any running job ends."""
    return session.fresh_session(body.dataset_id)


@router.get("/sessions/{session_id}", response_model=dto.SessionInfo, tags=["Sessions"])
def session_details(session: Session, session_id: str):
    info = session.active_info(session_id)
    if info:
        return info
    data = service.get_session_findings(session, session_id, strict=True)
    return dto.SessionInfo(
        session_id=session_id,
        is_active=False,
        dataset_id=None,
        active_job_id=None,
        n_findings=len(data["findings"]),
    )


@router.get("/sessions/{session_id}/findings", response_model=dto.Findings, tags=["Sessions"])
def findings(session: Session, session_id: str):
    return service.get_session_findings(session, session_id, strict=True)


@router.get(
    "/sessions/{session_id}/export",
    response_class=Response,
    tags=["Sessions"],
    responses={
        200: {
            "content": {
                "application/json": {
                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Finding"}}
                },
                "text/markdown": {"schema": {"type": "string"}},
                "application/x-ndjson": {"schema": {"type": "string"}},
            }
        }
    },
)
def export(session: Session, session_id: str, format: Literal["json", "ndjson", "md"] = "json"):
    return service.export_session(session, session_id, format, strict=True)


@router.post(
    "/sessions/{session_id}/investigations", status_code=202, response_model=dto.Job, tags=["Jobs"]
)
def investigate(session: Session, session_id: str, body: dto.Investigation):
    return jobs.start(session, InvestigateRequest(question=body.question), session_id).snapshot()


@router.post(
    "/sessions/{session_id}/discoveries", status_code=202, response_model=dto.Job, tags=["Jobs"]
)
def discover(session: Session, session_id: str, body: dto.Discovery):
    return jobs.start(session, DiscoveryRunRequest(**body.model_dump()), session_id).snapshot()


@router.get("/jobs/{job_id}", response_model=dto.Job, tags=["Jobs"])
def status(session: Session, job_id: UUID):
    return session.job(job_id).snapshot()


@router.delete("/jobs/{job_id}", response_model=dto.Job, tags=["Jobs"])
def cancel(session: Session, job_id: UUID):
    """Cancel a running job. Terminal jobs retain their original status."""
    return session.cancel_job(job_id)


@router.get(
    "/jobs/{job_id}/events",
    response_class=StreamingResponse,
    tags=["Jobs"],
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
def events(
    session: Session,
    job_id: UUID,
    after: int = Query(0, ge=0),
    last_event_id: Annotated[int | None, Header(ge=0)] = None,
):
    """Replay SSE step, candidate_start, finding, error and done events after a 1-based ID.
    Last-Event-ID overrides after. Disconnecting does not cancel a job.
    """
    return jobs.stream_events(
        session.job(job_id), after=after if last_event_id is None else last_event_id
    )
