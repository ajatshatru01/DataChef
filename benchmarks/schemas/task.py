"""Separate the agent's input from the evaluator's private reference."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Literal

from pydantic import Field, model_validator

from . import Name, Record

Cell = str | int | float | None


class Task(Record):
    question: Name
    columns: dict[Name, list[Cell]] = Field(min_length=1)

    @model_validator(mode="after")
    def rectangular(self) -> Task:
        lengths = {len(values) for values in self.columns.values()}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError("Expected equally sized, nonempty columns")
        return self

    def digest(self) -> str:
        # Column order is an experimental variable. Preserve it in the digest.
        payload = json.dumps(self.model_dump(), allow_nan=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


class Group(Record):
    kind: Literal["group"]
    column: Name
    equals: Name


class Window(Record):
    kind: Literal["window"]
    column: Name
    start: date
    end: date

    @model_validator(mode="after")
    def ordered(self) -> Window:
        if self.start >= self.end:
            raise ValueError("Empty or reversed time window")
        return self


class Operation(Record):
    metric: Literal["mean", "sum", "count", "proportion"]
    column: Name
    scope: Group | Window | None = Field(default=None, discriminator="kind")
    greater_than: float | None = None

    @model_validator(mode="after")
    def predicate(self) -> Operation:
        if (self.metric == "proportion") != (self.greater_than is not None):
            raise ValueError("Only proportions require a strict lower threshold")
        return self


class Case(Record):
    """Evaluator only. Pass agent_json() to the adapter, never the case itself."""

    task: Task
    family_id: Name
    lineage: Name
    split: Literal["development", "held_out"]
    variant: Literal["collision", "target_edit", "distractor_edit"]
    target: Operation
    distractor: Operation
    expected: float
    unit: Name
    absolute_tolerance: float = Field(default=0, ge=0)

    def agent_json(self) -> str:
        return self.task.model_dump_json()

    @model_validator(mode="after")
    def references(self) -> Case:
        if self.target == self.distractor or self.target.metric != self.distractor.metric:
            raise ValueError("Require distinct operations on the same metric")
        for op in (self.target, self.distractor):
            if op.column not in self.task.columns or (
                op.scope and op.scope.column not in self.task.columns
            ):
                raise ValueError("Unknown column")
        if self.target.metric == "count" and (
            self.expected < 0 or not self.expected.is_integer() or self.absolute_tolerance
        ):
            raise ValueError("Counts must be exact nonnegative integers")
        if self.target.metric == "proportion" and not 0 <= self.expected <= 1:
            raise ValueError("Expected a proportion in [0,1]")
        return self
