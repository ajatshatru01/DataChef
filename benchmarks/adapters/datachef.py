"""Native DataChef tool adapter for directly citable benchmark calculations."""

from typing import Any

import polars as pl

from datachef import __version__
from datachef.tools.registry import ToolRegistry, ToolValidator

from ..schemas.task import Group, Operation, Task, Window
from . import Arguments, Invocation, Outputs


def escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


class DataChefAdapter:
    version = f"datachef/{__version__}/stats-v1/polars-{pl.__version__}"

    def plan(self, operation: Operation) -> Invocation | None:
        scope = operation.scope
        if operation.metric not in ("mean", "count") or isinstance(scope, Window):
            return None
        if isinstance(scope, Group):
            field = "mean" if operation.metric == "mean" else "n"
            return Invocation(
                "compare_groups",
                {"numeric_col": operation.column, "group_col": scope.column, "run_kruskal": False},
                f"/group_stats/{escape(scope.equals)}/{field}",
            )
        field = "mean" if operation.metric == "mean" else "n_valid"
        return Invocation(
            "get_column_stats",
            {"columns": [operation.column]},
            f"/{escape(operation.column)}/{field}",
        )

    def execute(self, task: Task, tool: str, arguments: Arguments) -> Outputs | None:
        if tool not in ("get_column_stats", "compare_groups"):
            return None
        registry = ToolRegistry()
        df = pl.DataFrame(task.columns)
        if ToolValidator(registry, df.columns).validate(tool, arguments):
            return None
        data, _ = registry.dispatch(tool, arguments, df)
        if "error" in data:
            return None
        return self.project(tool, data)

    @staticmethod
    def project(tool: str, data: dict[str, Any]) -> Outputs:
        """Map a native result to the stable paths used for replay."""
        outputs: Outputs = {}
        if tool == "compare_groups":
            # Group rank can change on count edits. Bind evidence to the group label.
            for row in data["group_stats"]:
                group = escape(row["group"])
                for field in ("n", "mean"):
                    path = f"/group_stats/{group}/{field}"
                    if path in outputs:
                        raise ValueError("Duplicate group label")
                    outputs[path] = row[field]
        elif tool == "get_column_stats":
            for column, stats in data.items():
                for field in ("n_valid", "mean"):
                    if field in stats:
                        outputs[f"/{escape(column)}/{field}"] = stats[field]
        return outputs
