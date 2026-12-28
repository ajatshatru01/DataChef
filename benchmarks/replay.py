"""Replay one recorded tool against a matched development triplet."""

from collections.abc import Callable
from dataclasses import dataclass

from .adapters import Adapter, Agent, capture
from .generators.reference import reference
from .schemas.evidence import Trace
from .schemas.task import Case


@dataclass(frozen=True)
class Observation:
    variant: str
    digest: str
    value: int | float | None
    expected: float
    matches: bool


def check_family(base: Case, distractor: Case, target: Case) -> None:
    cases = base, distractor, target
    if tuple(c.variant for c in cases) != ("collision", "distractor_edit", "target_edit"):
        raise ValueError("Expected collision, distractor edit and target edit in order")
    for c in cases:
        if (
            c.lineage != base.lineage
            or c.family_id != base.family_id
            or c.split != base.split
            or c.target != base.target
            or c.distractor != base.distractor
            or c.unit != base.unit
            or c.absolute_tolerance != base.absolute_tolerance
            or c.task.question != base.task.question
            or list(c.task.columns) != list(base.task.columns)
        ):
            raise ValueError("Mismatched family or wording")
        if reference(c.task, c.target) != c.expected:
            raise ValueError("Incorrect target key")
    if (
        reference(base.task, base.distractor) != base.expected
        or reference(target.task, target.distractor) != base.expected
        or abs(reference(distractor.task, distractor.distractor) - base.expected)
        <= 2 * base.absolute_tolerance
        or len({c.task.digest() for c in cases}) != 3
        or base.expected != distractor.expected
        or abs(base.expected - target.expected) <= 2 * base.absolute_tolerance
    ):
        raise ValueError("Invalid matched controls")


def replay(
    trace: Trace, base: Case, distractor: Case, target: Case, adapter_factory: Callable[[], Adapter]
) -> list[Observation]:
    """Hold invocation fixed. Reject invalid evidence before testing the two interventions."""
    check_family(base, distractor, target)
    return replay_from(trace, base, [distractor, target], adapter_factory)


def replay_from(
    trace: Trace, base: Case, edits: list[Case], adapter_factory: Callable[[], Adapter]
) -> list[Observation]:
    """Reproduce the cited call first, then run any validated sibling interventions."""
    trace = Trace.model_validate(trace.model_dump())
    if trace.task_digest != base.task.digest():
        raise ValueError("Task digest mismatch")
    trace.resolve()
    citation = trace.answer.citation
    assert citation is not None
    call = next(c for c in trace.calls if c.call_id == citation.call_id)
    observations = []
    for case in (base, *edits):
        adapter = adapter_factory()
        if adapter.version != call.tool_version or adapter.plan(case.target) is None:
            raise ValueError("replay_unavailable")
        result = adapter.execute(
            case.task.model_copy(deep=True), call.tool, call.model_copy(deep=True).arguments
        )
        if case is base and result != call.outputs:
            raise ValueError("replay_failed")
        if result is not None:
            # Apply the same finite-output contract during replay as during capture.
            call.model_validate({**call.model_dump(), "outputs": result})
        value = result.get(citation.result_path) if result is not None else None
        observations.append(
            Observation(
                case.variant,
                case.task.digest(),
                value,
                case.expected,
                value is not None and abs(value - case.expected) <= case.absolute_tolerance,
            )
        )
    return observations


def investigate(
    case: Case, adapter_factory: Callable[[], Adapter], agent_factory: Callable[[], Agent]
) -> Trace:
    """Start an independent run. The agent sees only the public task."""
    adapter = adapter_factory()
    if adapter.plan(case.target) is None:
        raise ValueError("Unsupported operation or scope")
    return capture(case.task, adapter, agent_factory)
