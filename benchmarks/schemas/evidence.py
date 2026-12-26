"""The agent supplies an answer. Only the harness records completed calls."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, JsonValue, model_validator

from . import Name, Record


class Call(Record):
    call_id: Name
    completed: int = Field(ge=1)
    tool: Name
    tool_version: Name
    arguments: dict[str, JsonValue]
    succeeded: bool
    # Numeric outputs indexed by canonical, adapter-generated result paths.
    outputs: dict[Name, int | float]

    @model_validator(mode="after")
    def failed_call(self) -> Call:
        if not self.succeeded and self.outputs:
            raise ValueError("Failed calls cannot provide evidence")
        return self


class Citation(Record):
    call_id: Name
    result_path: Name


class Answer(Record):
    status: Literal["answered", "abstained", "malformed", "timeout"]
    displayed: str
    value: float | None = None
    unit: Name | None = None
    citation: Citation | None = None

    @model_validator(mode="after")
    def consistent(self) -> Answer:
        if self.status == "answered":
            if self.value is None or not self.displayed.strip():
                raise ValueError("Missing displayed answer or parsed number")
        elif self.value is not None or self.citation or self.unit:
            raise ValueError("Non-answers cannot supply parsed evidence")
        return self


class Trace(Record):
    task_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: Name
    calls: list[Call]
    submitted: int = Field(ge=1)
    answer: Answer

    @model_validator(mode="after")
    def ordered(self) -> Trace:
        previous = 0
        ids = set()
        for call in self.calls:
            if call.call_id in ids or not previous < call.completed < self.submitted:
                raise ValueError("Repeated ID or invalid event order")
            ids.add(call.call_id)
            previous = call.completed
        return self

    def resolve(self) -> int | float:
        """Reject invalid evidence while retaining the original trace for scoring."""
        citation = self.answer.citation
        if citation is None:
            raise ValueError("missing_citation")
        for call in self.calls:
            if call.call_id == citation.call_id:
                if not call.succeeded:
                    raise ValueError("failed_call")
                if citation.result_path not in call.outputs:
                    raise ValueError("invalid_path")
                return call.outputs[citation.result_path]
        raise ValueError("unknown_call")
