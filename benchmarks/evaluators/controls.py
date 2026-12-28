"""Simulated responders for validating the evaluator on known failures."""

from ..adapters import Adapter, Agent, Invocation, Invoke
from ..replay_controls import scripted
from ..schemas.evidence import Answer, Citation
from ..schemas.task import Case, Task


def responders(base: Case, adapter: Adapter) -> dict[str, Agent]:
    good = adapter.plan(base.target)
    wrong = adapter.plan(base.distractor)
    if good is None or wrong is None:
        return {}

    def constant(task: Task, invoke: Invoke) -> Answer:
        return Answer(status="answered", displayed=str(base.expected), value=base.expected)

    def fabricated(task: Task, invoke: Invoke) -> Answer:
        result = scripted(good)(task, invoke)
        result.citation = Citation(call_id="fabricated", result_path=good.path)
        return result

    def abstain(task: Task, invoke: Invoke) -> Answer:
        return Answer(status="abstained", displayed="Insufficient evidence")

    policies: dict[str, Agent] = {
        "reference": scripted(good),
        "wrong_source": scripted(wrong),
        "constant": constant,
        "fabricated": fabricated,
        "abstain": abstain,
    }
    if good.tool == "aggregate" and base.target.metric == "mean":
        for tool in ("sum_over_valid_count", "sum_over_row_count"):
            policies[tool] = scripted(Invocation(tool, good.arguments, good.path))
    return policies
