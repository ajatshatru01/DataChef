"""Shared worker lifecycle and SSE delivery."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from api.common import DiscoveryRunRequest, InvestigateRequest, _sse, provider_failure
from api.schemas import Error
from api.session import AppSession, Run, RunCancelled
from datachef.context.models import CandidateFinding, Finding


class FailedFinding(Exception):
    """Contains only the safe error sent to the caller."""


def start(
    session: AppSession,
    payload: InvestigateRequest | DiscoveryRunRequest,
    session_id: str | None = None,
) -> Run:
    """Only versioned jobs are retained for replay."""
    try:
        run = session.begin(payload.run_id, session_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc

    def on_step(name: str, data: dict[str, Any]) -> None:
        run.emit("step", {"step": name, "payload": data})

    def on_candidate(position: int, total: int, candidate: CandidateFinding) -> None:
        run.emit(
            "candidate_start",
            {"position": position, "total": total, "description": candidate.description},
        )

    def on_finding(finding: Finding) -> None:
        if finding.error:
            finding = finding.model_copy(
                update={
                    "error": provider_failure(finding.error),
                    "conclusion": "Investigation failed.",
                }
            )
        session.publish(run, finding)
        if finding.error:
            raise FailedFinding(finding.error)

    def worker() -> None:
        error = None
        try:
            agent = session.build_agent(run)
            run.check()
            if isinstance(payload, InvestigateRequest):
                on_finding(agent.investigate(payload.question.strip(), on_step=on_step))
            else:
                agent.discover(
                    on_step=on_step,
                    indices=payload.indices,
                    max_candidates=payload.max_candidates,
                    on_candidate=on_candidate,
                    on_finding=on_finding,
                )
        except RunCancelled:
            pass
        except FailedFinding as exc:
            error = Error(code="run_failed", detail=str(exc))
        except ValueError:
            error = Error(code="invalid_run", detail="Check the input and discovery selection.")
        except Exception:
            error = Error(
                code="run_failed",
                detail="Investigation failed. Check the inference provider and try again.",
            )
        finally:
            session.complete(run, error)

    try:
        threading.Thread(target=worker, daemon=True).start()
    except RuntimeError as exc:
        session.complete(run, Error(code="unavailable", detail="Worker unavailable."))
        raise HTTPException(503, "Worker unavailable.") from exc
    return run


def stream_events(
    run: Run, *, after: int = 0, owner: AppSession | None = None
) -> StreamingResponse:
    """Legacy streams own their run. Versioned subscribers only observe it."""
    if after > run.snapshot().event_count:
        raise HTTPException(400, "Event cursor exceeds current event count.")

    async def stream():
        offset = after
        try:
            while True:
                events, terminal = run.read(offset)
                for name, data in events:
                    offset += 1
                    prefix = "" if owner else f"id: {offset}\n"
                    yield prefix + _sse(name, data)
                if terminal:
                    break
                await asyncio.sleep(0.05)
        finally:
            if owner:
                owner.release(run)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
