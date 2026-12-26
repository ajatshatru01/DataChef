"""Independent scalar reference over public rows, without DataChef or generator internals."""

from datetime import date
from fractions import Fraction

from ..schemas.task import Group, Operation, Task, Window


def reference(task: Task, op: Operation) -> float:
    values: list[int | float] = []
    scope = op.scope
    for i, value in enumerate(task.columns[op.column]):
        if scope:
            label = task.columns[scope.column][i]
            if label is None:
                continue
            if not isinstance(label, str):
                raise ValueError("Expected string scope labels")
            if isinstance(scope, Group) and label != scope.equals:
                continue
            if (
                isinstance(scope, Window)
                and not scope.start <= date.fromisoformat(label) < scope.end
            ):
                continue
        if value is not None:
            if not isinstance(value, (int, float)):
                raise ValueError("Expected numeric measurements")
            values.append(value)
    if op.metric == "count":
        return len(values)
    if not values:
        raise ValueError("Empty eligible population")
    if op.metric == "proportion":
        threshold = op.greater_than
        if threshold is None:
            raise ValueError("Missing threshold")
        return sum(v > threshold for v in values) / len(values)
    total = sum(Fraction(v) for v in values)
    return float(total if op.metric == "sum" else total / len(values))
