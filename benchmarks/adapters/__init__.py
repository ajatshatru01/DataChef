"""Harness-owned execution boundary. Agents receive public inputs and a call function."""

from collections.abc import Callable
from typing import NamedTuple, Protocol
from uuid import uuid4

from pydantic import JsonValue

from ..schemas.evidence import Answer, Call, Trace
from ..schemas.task import Operation, Task

Arguments = dict[str, JsonValue]
Outputs = dict[str, int | float]
Invoke = Callable[[str, Arguments], Call]
Agent = Callable[[Task, Invoke], Answer]


class Invocation(NamedTuple):
    tool: str
    arguments: Arguments
    path: str


class Adapter(Protocol):
    version: str

    def plan(self, operation: Operation) -> Invocation | None: ...

    def execute(self, task: Task, tool: str, arguments: Arguments) -> Outputs | None:
        """Execute without caching. None denotes rejection or execution failure."""
        ...


def capture(task: Task, adapter: Adapter, agent_factory: Callable[[], Agent]) -> Trace:
    """Run one synchronous session without giving the agent access to the log or private key."""
    calls: list[Call] = []
    snapshot = task.model_dump_json()
    active = True

    def invoke(tool: str, arguments: Arguments) -> Call:
        if not active:
            raise RuntimeError("Session closed")
        call = Call(
            call_id=uuid4().hex,
            completed=len(calls) + 1,
            tool=tool,
            tool_version=adapter.version,
            arguments=arguments,
            succeeded=False,
            outputs={},
        )
        result = adapter.execute(
            Task.model_validate_json(snapshot), tool, call.model_copy(deep=True).arguments
        )
        recorded = Call.model_validate(
            {
                **call.model_dump(),
                "succeeded": result is not None,
                "outputs": result if result is not None else {},
            }
        )
        calls.append(recorded)
        return recorded.model_copy(deep=True)

    try:
        answer = agent_factory()(Task.model_validate_json(snapshot), invoke)
    finally:
        active = False
    return Trace(
        task_digest=task.digest(),
        run_id=uuid4().hex,
        calls=calls,
        submitted=len(calls) + 1,
        answer=Answer.model_validate(answer.model_dump()),
    )
