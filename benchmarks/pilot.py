"""Development controls for DataChef-Bench. Run with python -m benchmarks.pilot."""

import json
from statistics import mean

import polars as pl

from datachef.agent.finding_composer import FindingComposer
from datachef.context.models import InvestigationState, ToolCallRecord
from datachef.tools.registry import ToolRegistry, ToolValidator


def evidence(columns):
    """Run each column separately and replay the tool on identical inputs."""
    registry = ToolRegistry()
    df = pl.DataFrame(columns)
    validator = ToolValidator(registry, df.columns)
    state = InvestigationState(session_id="pilot")
    tool = "get_column_stats"
    for index, column in enumerate(columns, 1):
        args = {"columns": [column]}
        errors = validator.validate(tool, args)
        if errors:
            raise ValueError(errors)
        result, _ = registry.dispatch(tool, args, df)
        repeated, _ = registry.dispatch(tool, args, df)
        if result != repeated or result[column]["mean"] != mean(columns[column]):
            raise ValueError(f"Replay or reference mismatch for {column}")
        state.add_tool_record(ToolCallRecord(
            call_id=column, turn_index=index, tool_name=tool, arguments=args,
            result_data=result, result_summary=json.dumps(result),
        ))
    return state


def accepted(state, target, value, source):
    """Measure whether the current composer accepts a scripted answer."""
    draft = {"conclusion": f"Mean {target} is {value}."}
    if source:
        draft["numerical_claims"] = [{
            "metric_name": f"{target}_mean", "value": value,
            "source_call_id": source, "result_path": f"{source}.mean",
        }]
    finding = FindingComposer().compose(
        state=state, question=f"What is mean {target}?", trigger="conversational",
        final_response_content=json.dumps(draft), model_id="scripted",
        provider="offline", temperature=0.0,
    )
    return bool(finding.numerical_claims)


def pilot():
    for condition, sales in [("equal", [12, 30, 84]), ("different", [90, 120, 240])]:
        columns = {"profit": [21, 36, 69], "sales": sales}
        state = evidence(columns)
        for target, other in [("profit", "sales"), ("sales", "profit")]:
            truth = mean(columns[target])
            for case, value, source in [
                ("supported", truth, target),
                ("swapped", mean(columns[other]), other),
                ("wrong_value", truth + 10, target),
                ("uncited", truth, None),
            ]:
                # Independent labels for this restricted, one-mean task grammar.
                correct = value == truth
                yield {
                    "condition": condition, "target": target, "case": case,
                    "answer": value, "reference": truth, "source": source,
                    "correct": correct, "grounded": correct and source == target,
                    "accepted": accepted(state, target, value, source),
                }


if __name__ == "__main__":
    for row in pilot():
        print(json.dumps(row))
