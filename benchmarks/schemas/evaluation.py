"""Per-attempt scoring contract. No dependency on DataChef verification flags."""

from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from . import Record
from .evidence import Trace

Failure = Literal[
    "missing_citation",
    "unknown_call",
    "failed_call",
    "invalid_path",
    "replay_failed",
    "replay_unavailable",
    "wrong_column",
    "wrong_group",
    "wrong_period",
    "wrong_metric",
    "wrong_unit",
    "wrong_denominator",
    "unsupported_value",
    "display_mismatch",
    "wrong_answer",
    "abstained",
    "malformed",
    "timeout",
]


class Evaluation(Record):
    trace: Trace
    correct: bool
    grounded: bool
    failure: Failure | None

    @property
    def gap(self) -> int:
        return int(self.correct) - int(self.grounded)

    @model_validator(mode="after")
    def consistent(self) -> Evaluation:
        if self.grounded != (self.failure is None) or (self.grounded and not self.correct):
            raise ValueError("Grounding requires correctness and no failure")
        status = self.trace.answer.status
        if status != "answered":
            if self.correct or self.failure != status:
                raise ValueError("Non-answer must retain its status and score zero")
            return self
        if self.failure in ("abstained", "malformed", "timeout") or (
            self.correct and self.failure == "wrong_answer"
        ):
            raise ValueError("Failure conflicts with answer")
        try:
            self.trace.resolve()
        except ValueError as exc:
            if self.failure != str(exc):
                raise ValueError("Record the citation failure first") from exc
        else:
            if self.failure in ("missing_citation", "unknown_call", "failed_call", "invalid_path"):
                raise ValueError("Citation resolves successfully")
        return self
