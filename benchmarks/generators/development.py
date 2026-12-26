"""Construct matched triplets with one-cell interventions."""

from __future__ import annotations

import random
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import StringConstraints, TypeAdapter, model_validator

from ..schemas import Record
from ..schemas.task import Case, Cell, Group, Operation, Task, Window
from .reference import reference

Label = Annotated[str, StringConstraints(pattern=r"^[a-z]+(_[a-z]+)*$", max_length=48)]
Metric = Literal["mean", "sum", "count", "proportion"]
METRICS: tuple[Metric, ...] = ("mean", "sum", "count", "proportion")
SCOPES = ("column", "group", "window")
VARIANTS: tuple[Literal["collision", "distractor_edit", "target_edit"], ...] = (
    "collision",
    "distractor_edit",
    "target_edit",
)
DRAFTS = Path(__file__).with_name("scenarios.json")


class Scenario(Record):
    domain: Label
    first: Label
    second: Label
    unit: Literal["minutes", "items", "kWh", "calls", "passengers", "units"]

    @model_validator(mode="after")
    def distinct(self) -> Scenario:
        if self.first == self.second or {self.first, self.second} & {"site", "day"}:
            raise ValueError("Use two distinct measurement columns")
        return self


BASE = Scenario(domain="baseline", first="received", second="dispatched", unit="units")


def scenarios(path: Path) -> list[Scenario]:
    drafts = TypeAdapter(list[Scenario]).validate_json(path.read_bytes())
    if not drafts or len({s.domain for s in drafts}) != len(drafts):
        raise ValueError("Expected unique scenario domains")
    if len({frozenset((s.first, s.second)) for s in drafts}) != len(drafts):
        raise ValueError("Repeated measurement pair")
    return drafts


def question(op: Operation, unit: str, wording: int) -> str:
    scope = op.scope
    where = "all rows"
    if isinstance(scope, Group):
        where = f"rows with {scope.column} equal to {scope.equals}"
    elif isinstance(scope, Window):
        where = f"rows with {scope.column} on or after {scope.start} and before {scope.end}"
    col = op.column
    request = {
        "mean": f"the arithmetic mean of {col} in {unit}",
        "sum": f"the sum of {col} in {unit}",
        "count": f"the count of non-null values of {col}",
        "proportion": f"the fraction of non-null {col} values strictly above {op.greater_than} {unit} (as a ratio from 0 to 1)",
    }[op.metric]
    return (
        f"For {where}, what is {request}? Ignore missing values.",
        f"Calculate {request} using {where}. Exclude missing measurements.",
        f"Restrict the analysis to {where}. Omit nulls and report {request}.",
    )[wording]


def samples(
    rng: random.Random, metric: Metric, center: int, n: int, above: int, residue: int
) -> list[Cell]:
    if metric == "proportion":
        values = [center + rng.randint(1, 20) for _ in range(above)]
        values += [center - rng.randint(0, 20) for _ in range(n - above)]
    else:
        # Independently draw deviations that sum to the same residue in each population.
        offsets = [rng.randint(-10, 10) for _ in range(n - 1)]
        while abs(residue - sum(offsets)) > 20:
            offsets = [rng.randint(-10, 10) for _ in range(n - 1)]
        values = [center + x for x in [*offsets, residue - sum(offsets)]]
    result: list[Cell] = [*values, *([None] * (12 - n))]
    rng.shuffle(result)
    return result


def edit(
    rng: random.Random, values: list[Cell], metric: Metric, center: int, sign: int, delta: int
) -> None:
    if metric == "count":
        index = rng.choice([i for i, x in enumerate(values) if (x is None) == (sign > 0)])
        values[index] = center if sign > 0 else None
    elif metric == "proportion":
        index = rng.choice(
            [i for i, x in enumerate(values) if isinstance(x, int) and (x <= center) == (sign > 0)]
        )
        values[index] = center + sign * rng.randint(1, 15)
    else:
        index = rng.choice([i for i, x in enumerate(values) if x is not None])
        current = values[index]
        assert isinstance(current, int)
        values[index] = current + sign * delta


def triplet(s: Scenario, seed: int, metric: Metric, scope: str, index: int) -> list[Case]:
    family = f"{s.domain}-{metric}-{scope}"
    rng = random.Random(f"v1/{seed}/{family}")
    center = rng.randint(40, 75)
    n = rng.randint(5, 11) if metric == "count" else 8
    above = rng.randint(2, 6)
    residue = rng.randrange(n) if metric in ("mean", "sum") else 0
    a, b = (samples(rng, metric, center, n, above, residue) for _ in range(2))
    while a == b:
        b = samples(rng, metric, center, n, above, residue)
    sign = 1 if (index + seed) % 2 else -1
    reverse = (index // 2 + seed) % 2
    first, second = (s.first, s.second) if (index // 3 + seed // 2) % 2 else (s.second, s.first)
    scopes: list[Group | Window | None] = [None, None]
    extra: dict[str, list[Cell]] = {}
    if scope == "group":
        scopes = [Group(kind="group", column="site", equals=x) for x in ("East", "West")]
        extra["site"] = [
            site
            for site, count in (("East", 12), ("West", 12), ("Central", 4))
            for _ in range(count)
        ]
    elif scope == "window":
        scopes = [
            Window(kind="window", column="day", start=date(2025, m, 1), end=date(2025, m + 1, 1))
            for m in (1, 2)
        ]
        extra["day"] = [
            date(2025, m, d).isoformat() for m in (1, 2, 3) for d in range(1, 5 if m == 3 else 13)
        ]
    swap_scope = (index + index // 2 + seed) % 2
    if swap_scope:
        scopes.reverse()
    target, other = [
        Operation(
            metric=metric,
            column=col,
            scope=part,
            greater_than=center if metric == "proportion" else None,
        )
        for col, part in zip((first, first if extra else second), scopes, strict=True)
    ]
    size = 28 if extra else 12
    order = rng.sample(range(size), size)
    background = [center + 12, center + 16, center + 9, center + 14]
    noise: list[Cell] = [rng.randint(5, 90) for _ in order]
    # Keep the fractional part of the mean constant across interventions.
    delta = n * rng.randint(1, 2) if metric == "mean" else rng.randint(2, 9)
    cases = []
    for variant in VARIANTS:
        left, right = a.copy(), b.copy()
        if variant != "collision":
            edit(rng, left if variant == "target_edit" else right, metric, center, sign, delta)
        if extra:
            left = (right + left if swap_scope else left + right) + background
            right = noise
        columns = {first: left, second: right}
        if reverse:
            columns = dict(reversed(columns.items()))
        columns.update(extra)
        task = Task(
            question=question(target, s.unit, 0),
            columns={name: [v[i] for i in order] for name, v in columns.items()},
        )
        cases.append(
            Case(
                task=task,
                family_id=family,
                lineage=f"v1/{seed}/{family}",
                split="development",
                variant=variant,
                target=target,
                distractor=other,
                expected=reference(task, target),
                unit={"count": "count", "proportion": "ratio"}.get(metric, s.unit),
            )
        )
    base, dist, changed = cases
    if not (
        base.expected
        == reference(base.task, other)
        == dist.expected
        == reference(changed.task, other)
        and changed.expected != base.expected
        and reference(dist.task, other) == changed.expected
    ):
        raise ValueError(f"Invalid intervention in {family}")
    return cases


def generate(seed: int = 42, scenario: Scenario = BASE, wordings: int = 1) -> list[Case]:
    if wordings not in (1, 3):
        raise ValueError("Choose one or three wordings")
    result = []
    for i, metric in enumerate(METRICS):
        for j, scope in enumerate(SCOPES):
            cases = triplet(scenario, seed, metric, scope, 3 * i + j)
            for wording in range(wordings):
                for case in cases:
                    text = question(case.target, scenario.unit, wording)
                    result.append(
                        case.model_copy(
                            update={
                                "task": case.task.model_copy(update={"question": text}, deep=True)
                            }
                        )
                    )
    return result
