"""Offline positive and wrong-source controls. Never use these oracle agents as model scores."""

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from functools import partial

from .adapters import Adapter, Agent, Invocation, Invoke
from .adapters.control import PolarsControl
from .adapters.datachef import DataChefAdapter
from .generators.development import BASE, DRAFTS, Scenario, generate, scenarios
from .replay import investigate, replay
from .schemas.evidence import Answer, Citation
from .schemas.task import Task


def scripted(plan: Invocation) -> Agent:
    def run(task: Task, invoke: Invoke) -> Answer:
        call = invoke(plan.tool, plan.arguments)
        if not call.succeeded or plan.path not in call.outputs:
            raise ValueError("Control could not obtain expected output")
        value = call.outputs[plan.path]
        return Answer(
            status="answered",
            displayed=str(value),
            value=value,
            citation=Citation(call_id=call.call_id, result_path=plan.path),
        )

    return run


def controls(
    factory: Callable[[], Adapter], seed: int = 42, scenario: Scenario = BASE
) -> list[dict]:
    adapter = factory()
    cases = generate(seed, scenario)
    rows = []
    for i in range(0, len(cases), 3):
        base, dist, target = cases[i : i + 3]
        correct = adapter.plan(base.target)
        wrong = adapter.plan(base.distractor)
        row: dict = {"adapter": adapter.version, "family": base.family_id, "seed": seed}
        rows.append(row)
        if correct is None or wrong is None:
            row["status"] = "unsupported"
            continue
        row["status"] = "supported"

        positive = partial(scripted, correct)
        negative = partial(scripted, wrong)
        row["traces"] = {}
        for label, policy in (("correct", positive), ("wrong_source", negative)):
            trace = investigate(base, factory, policy)
            row["traces"][label] = trace.model_dump(mode="json")
            results = replay(trace, base, dist, target, factory)
            row[label] = [asdict(obs) for obs in results]
            if [r.matches for r in results] != [True, label == "correct", label == "correct"]:
                raise ValueError(f"Unexpected {label} behavior for {base.family_id}")
        # This simulates recovery. A newly selected operation must never affect fixed replay.
        fresh = [investigate(c, factory, positive) for c in (dist, target)]
        for result, case in zip(fresh, (dist, target), strict=True):
            row["traces"][case.variant] = result.model_dump(mode="json")
        row["fresh_correct"] = [t.resolve() for t in fresh]
        if row["fresh_correct"] != [dist.expected, target.expected]:
            raise ValueError("Fresh control failed")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drafts", action="store_true", help="Run the ten development domains")
    args = parser.parse_args()
    for scenario in scenarios(DRAFTS) if args.drafts else [BASE]:
        for adapter in (DataChefAdapter, PolarsControl):
            for row in controls(adapter, args.seed, scenario):
                print(json.dumps(row, allow_nan=False))
