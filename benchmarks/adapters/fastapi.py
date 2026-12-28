"""Bridge a DataChef API client and an independently captured final provider response."""

import io
import json
import re
from collections.abc import Callable
from uuid import uuid4

import httpx
import polars as pl

from datachef.context.models import FindingDraft, ToolCallRecord

from ..evaluators.scoring import SCALAR
from ..schemas.evidence import Answer, Call, Citation, Trace
from ..schemas.task import Task
from .datachef import DataChefAdapter, escape


def _pointer(path: str, record: ToolCallRecord | None) -> str:
    # DataChef uses group_stats[0].mean. Freeze the actual label before replay.
    parts = re.sub(r"\[(\d+)\]", r".\1", path.removeprefix("$.")).split(".")
    if (
        record
        and record.tool_name == "compare_groups"
        and len(parts) == 3
        and parts[0] == "group_stats"
    ):
        groups = record.result_data.get("group_stats", [])
        if not parts[1].isdecimal() or len(parts[1]) > 8 or int(parts[1]) >= len(groups):
            return "/invalid"
        parts[1] = groups[int(parts[1])]["group"]
    return "/" + "/".join(escape(part) for part in parts)


def investigate_api(task: Task, client: httpx.Client, final_response: Callable[[], str]) -> Trace:
    """Use a dedicated instrumented provider. Never infer raw citations from verified claims."""
    run_id = uuid4()
    headers = {"X-DataChef-Browser": str(uuid4()), "X-DataChef-Tab": str(uuid4())}
    data = io.BytesIO()
    pl.DataFrame(task.columns).write_parquet(data)
    uploaded = (
        client.post(
            "/api/dataset/upload",
            headers=headers,
            files={"file": ("task.parquet", data.getvalue())},
        )
        .raise_for_status()
        .json()
    )
    question = (
        task.question
        + " Return only the numeric answer in conclusion and cite one numerical_claims entry."
    )
    response = client.post(
        "/api/investigate", headers=headers, json={"run_id": str(run_id), "question": question}
    ).raise_for_status()
    events = []
    for block in response.text.replace("\r\n", "\n").strip().split("\n\n"):
        name, payload = block.split("\ndata: ", 1)
        events.append((name.removeprefix("event: "), json.loads(payload)))
    for event, data in events:
        if event == "error":
            message = str(data.get("message") or "No error detail")
            # Cloud authentication failures may include a private sign-in URL.
            message = re.sub(r"https?://[^\s\"']+", "[URL removed]", message)
            message = re.sub(r"(?i)bearer\s+\S+", "Bearer [removed]", message)
            raise ValueError(f"Investigation failed: {' '.join(message.split())[:300]}")
    findings = [data for event, data in events if event == "finding"]
    if len(findings) != 1 or events[-1] != ("done", {"ok": True}):
        raise ValueError("Incomplete investigation stream")
    finding = findings[0]
    if finding["session_id"] != uploaded["session_id"] or finding["question"] != question:
        raise ValueError("Mismatched API session or question")
    records = {}
    calls: list[Call] = []
    ids: dict[str, str] = {}
    for item in finding["tool_call_log"]:
        record = ToolCallRecord.model_validate(item)
        if record.call_id in records:
            raise ValueError("Ambiguous API call ID")
        records[record.call_id] = record
        ids[record.call_id] = uuid4().hex
        ok = record.validation_passed and record.execution_succeeded
        calls.append(
            Call(
                call_id=ids[record.call_id],
                completed=len(calls) + 1,
                tool=record.tool_name,
                arguments=record.arguments,
                tool_version=DataChefAdapter.version,
                succeeded=ok,
                outputs=DataChefAdapter.project(record.tool_name, record.result_data) if ok else {},
            )
        )
    displayed = finding["conclusion"]
    answer = Answer(status="malformed", displayed=displayed)
    if finding.get("limit_reason") == "timeout":
        answer = Answer(status="timeout", displayed=displayed)
    else:
        raw = final_response()
        try:
            draft = FindingDraft.model_validate_json(raw)
            if draft.conclusion.strip() != displayed.strip():
                raise RuntimeError("Provider submission differs from API conclusion")
            if len(draft.numerical_claims) == 1:
                claim = draft.numerical_claims[0]
                source = claim.source_call_id
                answer = Answer(
                    status="answered",
                    displayed=displayed,
                    value=claim.value,
                    unit=claim.unit or None,
                    citation=Citation(
                        call_id=ids.get(source, "unobserved"),
                        result_path=_pointer(claim.result_path, records.get(source)),
                    ),
                )
            elif not draft.numerical_claims:
                match = SCALAR.fullmatch(displayed.strip())
                if match:
                    answer = Answer(
                        status="answered", displayed=displayed, value=float(match[1]), unit=match[2]
                    )
        except ValueError:
            pass
    return Trace(
        run_id=run_id.hex,
        task_digest=task.digest(),
        calls=calls,
        submitted=len(calls) + 1,
        answer=answer,
    )
