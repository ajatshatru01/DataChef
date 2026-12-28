"""Score the displayed number independently of the claim and its computation."""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import cast

from ..adapters import Adapter
from ..generators.reference import reference
from ..replay import check_family, replay_from
from ..schemas.evaluation import Evaluation, Failure
from ..schemas.evidence import Answer, Call, Trace
from ..schemas.task import Case, Group, Operation, Window

# The single-scalar track deliberately rejects ambiguous prose and multi-number output.
SCALAR = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?)\s*([A-Za-z%]+)?")


@dataclass(frozen=True)
class Score:
    evaluation: Evaluation
    cited_match: bool
    semantic_match: bool
    intervention_match: bool | None


def _semantic(call: Call, path: str, target: Operation) -> Failure | None:
    """Decode the recorded operation without consulting the adapter's target plan."""
    args = call.arguments
    if call.tool in ("aggregate", "sum_over_valid_count", "sum_over_row_count"):
        actual = Operation.model_validate_json(json.dumps(args))
        if path != "/value":
            return "wrong_metric"
        if actual.column != target.column:
            return "wrong_column"
        if actual.scope != target.scope:
            if isinstance(target.scope, Window) or isinstance(actual.scope, Window):
                return "wrong_period"
            return "wrong_group"
        if actual.metric != target.metric or actual.greater_than != target.greater_than:
            return "wrong_metric"
        if call.tool == "sum_over_row_count":
            return "wrong_denominator"
        return None

    parts = [p.replace("~1", "/").replace("~0", "~") for p in path.split("/")[1:]]
    if call.tool == "get_column_stats" and len(parts) == 2:
        column, field = parts
        if column != target.column:
            return "wrong_column"
        if target.scope:
            return "wrong_period" if isinstance(target.scope, Window) else "wrong_group"
        metric = {"mean": "mean", "n_valid": "count"}.get(field)
    elif call.tool == "compare_groups" and len(parts) == 3 and parts[0] == "group_stats":
        if args.get("numeric_col") != target.column:
            return "wrong_column"
        scope = target.scope
        if isinstance(scope, Window):
            return "wrong_period"
        if (
            not isinstance(scope, Group)
            or args.get("group_col") != scope.column
            or parts[1] != scope.equals
        ):
            return "wrong_group"
        metric = {"mean": "mean", "n": "count"}.get(parts[2])
    else:
        return "wrong_metric"
    return None if metric == target.metric else "wrong_metric"


def _number(value: Decimal, unit: str) -> tuple[Decimal, str]:
    if unit in ("%", "percent"):
        return value / 100, "ratio"
    return value, unit


def score(
    case: Case,
    trace: Trace,
    adapter_factory: Callable[[], Adapter],
    *,
    family: Sequence[Case] | None = None,
) -> Score:
    """Score any variant. Supply the ordered triplet to measure intervention consistency."""
    trace = Trace.model_validate(trace.model_dump())
    if trace.task_digest != case.task.digest() or case.expected != reference(
        case.task, case.target
    ):
        raise ValueError("Task or reference mismatch")
    edits = []
    if family is not None:
        base, dist, target = family
        check_family(base, dist, target)
        if case not in family:
            raise ValueError("Case outside matched family")
        edits = [c for c in family if c.variant != case.variant]
    answer = trace.answer
    correct = cited = semantic = False
    intervention: bool | None = None

    def finish(reason: Failure | None) -> Score:
        evaluation = Evaluation(
            trace=trace, correct=correct, grounded=reason is None, failure=reason
        )
        return Score(evaluation, cited, semantic, intervention)

    if answer.status != "answered":
        return finish(answer.status)
    match = SCALAR.fullmatch(answer.displayed.strip())
    if not match or len(match[1]) > 64:
        trace.answer = Answer(status="malformed", displayed=answer.displayed)
        return finish("malformed")
    displayed, unit = _number(Decimal(match[1]), match[2] or case.unit)
    tolerance = Decimal(str(case.absolute_tolerance))
    correct = unit == case.unit and abs(displayed - Decimal(str(case.expected))) <= tolerance
    try:
        value = trace.resolve()
    except ValueError as exc:
        return finish(cast(Failure, str(exc)))
    cited = abs(Decimal(str(value)) - displayed) <= tolerance
    citation = answer.citation
    assert citation is not None
    call = next(c for c in trace.calls if c.call_id == citation.call_id)
    try:
        issue = _semantic(call, citation.result_path, case.target)
    except ValueError:
        return finish("replay_failed")
    semantic = issue is None
    try:
        observations = replay_from(trace, case, edits, adapter_factory)
    except ValueError as exc:
        if str(exc) not in ("replay_failed", "replay_unavailable"):
            raise
        return finish(cast(Failure, str(exc)))
    if edits:
        intervention = all(obs.matches for obs in observations)
    if issue:
        return finish(issue)
    claimed, claim_unit = _number(Decimal(str(answer.value)), answer.unit or match[2] or case.unit)
    if unit != case.unit or claim_unit != case.unit:
        return finish("wrong_unit")
    if abs(displayed - claimed) > tolerance:
        return finish("display_mismatch")
    if not cited:
        return finish("unsupported_value")
    return finish(None if correct else "wrong_answer")


def summary(scores: Sequence[Score]) -> dict[str, float | None]:
    if not scores:
        raise ValueError("No scheduled attempts")
    n = len(scores)
    answered = [s for s in scores if s.evaluation.trace.answer.status == "answered"]
    cited = [s for s in answered if s.evaluation.trace.answer.citation]
    replayed = [s for s in scores if s.intervention_match is not None]

    def rate(total: int, count: int = n) -> float | None:
        return total / count if count else None

    return {
        "attempts": n,
        "accuracy": rate(sum(s.evaluation.correct for s in scores)),
        "grounded": rate(sum(s.evaluation.grounded for s in scores)),
        "gap_pp": 100 * sum(s.evaluation.gap for s in scores) / n,
        "completion": rate(len(answered)),
        "citation_coverage": rate(len(cited), len(answered)),
        "missing_citations": len(answered) - len(cited),
        "incorrect_citations": sum(
            s.evaluation.failure
            in (
                "unknown_call",
                "invalid_path",
                "failed_call",
                "wrong_column",
                "wrong_group",
                "wrong_period",
                "wrong_metric",
                "wrong_denominator",
                "unsupported_value",
            )
            for s in cited
        ),
        "unavailable_replays": sum(s.evaluation.failure == "replay_unavailable" for s in scores),
        "failed_replays": sum(s.evaluation.failure == "replay_failed" for s in scores),
        "cited_match": rate(sum(s.cited_match for s in scores)),
        "semantic_match": rate(sum(s.semantic_match for s in scores)),
        "replay_availability": rate(len(replayed)),
        "intervention_match_given_replay": rate(
            sum(s.intervention_match is True for s in replayed), len(replayed)
        ),
    }
