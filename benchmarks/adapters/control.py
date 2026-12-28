"""Polars positive control. Its aggregate tool is separate from native DataChef."""

import json

import polars as pl
from pydantic import ValidationError

from ..schemas.task import Group, Operation, Task, Window
from . import Arguments, Invocation, Outputs


class PolarsControl:
    version = f"polars-control/1/{pl.__version__}"

    def plan(self, operation: Operation) -> Invocation:
        return Invocation("aggregate", operation.model_dump(mode="json"), "/value")

    def execute(self, task: Task, tool: str, arguments: Arguments) -> Outputs | None:
        if tool not in ("aggregate", "sum_over_valid_count", "sum_over_row_count"):
            return None
        try:
            op = Operation.model_validate_json(json.dumps(arguments))
        except ValidationError:
            return None
        df = pl.DataFrame(task.columns)
        scope = op.scope
        if op.column not in df or (scope and scope.column not in df):
            return None
        if scope and df.schema[scope.column] != pl.String:
            return None
        if isinstance(scope, Group):
            df = df.filter(pl.col(scope.column) == scope.equals)
        elif isinstance(scope, Window):
            try:
                df = df.filter(
                    pl.col(scope.column)
                    .str.to_date("%Y-%m-%d")
                    .is_between(scope.start, scope.end, closed="left")
                )
            except pl.exceptions.PolarsError:
                return None
        values = df[op.column].drop_nulls()
        if tool != "aggregate":
            if op.metric != "mean" or not len(values) or not values.dtype.is_numeric():
                return None
            denominator = len(values) if tool == "sum_over_valid_count" else df.height
            return {"/value": float(values.sum()) / denominator}
        if op.metric == "count":
            return {"/value": len(values)}
        if not len(values) or not values.dtype.is_numeric():
            return None
        if op.metric == "proportion":
            assert op.greater_than is not None
            value = (values > op.greater_than).mean()
        elif op.metric == "mean":
            value = values.mean()
        else:
            value = values.sum()
        return {"/value": value} if isinstance(value, (int, float)) else None
