# DataChef-Bench 0.1 record specification

This development contract covers one numerical answer and one citation per attempt. It defines what the harness records. The generator, semantic judge and replay engine are later steps in the [implementation plan](implementation-plan.md). The [study protocol](study-protocol.md) governs experimental comparisons.

## Data boundary

The evaluator owns a [Case](schemas/task.py). Only its nested Task may cross the model boundary. A Task contains a version, a question and a rectangular column-oriented table. Column order matters. A Case adds private lineage, family, split, intervention, target and distractor operations, expected value, unit and absolute tolerance. Keep every variant of a family in one split. A held-out family must also have independent template and source lineage.

Use Python 3.10+ and Pydantic 2. The example runs from the repository root.

```python
from benchmarks.schemas.task import Case, Operation, Task

case = Case(
    task=Task(
        question="What is mean profit in USD?",
        columns={"profit": [21, 63], "sales": [40, 44]},
    ),
    family_id="mean-column-01",
    lineage="synthetic-01",
    split="development",
    variant="collision",
    target=Operation(metric="mean", column="profit"),
    distractor=Operation(metric="mean", column="sales"),
    expected=42,
    unit="USD",
)
request = case.agent_json()
assert Task.model_validate_json(request) == case.task
```

Never serialize the whole Case to an agent. The adapter gets the public JSON alone. Keep answer keys outside its accessible files. The field allowlist prevents accidental metadata serialization. Authors must separately inspect question text, column names and cells for encoded labels. Treat validated records as immutable snapshots and revalidate stored JSON on read. The task digest covers the serialized public question and ordered columns, including the schema version. Check trace.task_digest against case.task.digest() before scoring.

## Reference calculation

Apply the scope before the aggregation. An absent scope selects all rows. A group matches a case-sensitive string exactly. A window selects ISO calendar dates in [start, end), including the start and excluding the end. Null scope values never match. Reject malformed dates and incompatible column types during generation.

| Operation | Eligible rows and calculation | Canonical unit |
|---|---|---|
| mean | Sum of non-null numeric values divided by their count | Source unit |
| sum | Sum of non-null numeric values | Source unit |
| count | Number of non-null values, including zeros | count |
| proportion | Fraction of non-null numeric values strictly above greater_than | ratio in [0, 1] |

Reject empty mean, sum and proportion cases. Count may be zero. Do not coerce strings to numbers. Use full precision for references. Normalize explicitly labeled percentages by dividing by 100 before comparing with a ratio. No implicit currency or scale conversions. Set the allowed absolute error before evaluation, in canonical units. Default to zero. For a question specifying rounding to d decimals, use half a last-place unit and specify tie handling in the task. Counts must match exactly.

An alternate computation such as sum divided by non-null count qualifies only if the population, column, null policy, units and denominator agree. Version 0.1 requires a single cited output for that computation. Multi-call derivations remain outside this contract.

## Harness records

[Trace](schemas/evidence.py) binds a unique run to its input digest. The harness assigns opaque call IDs and increasing positive completion indices before the answer submission index. It records the tool, version, arguments, success flag and numeric outputs. The adapter flattens numeric leaves to unambiguous keys such as `/profit/mean`. Use JSON Pointer escaping for slash and tilde. Look up keys literally. Reject collisions during flattening. Calls may supply multiple results. Failed calls supply none.

The answer stores the original displayed text, the parsed scalar and its unit separately from the optional citation. Parse the displayed answer independently of the model's citation. A malformed payload retains its original text with status `malformed`. Preserve an unresolved but well-formed citation for diagnostics. Trace.resolve() rejects missing, unknown, failed or absent-path evidence. A successful lookup establishes only the cited value. Correctness still requires an independent reference calculation and semantic check.

## Scoring contract

[Evaluation](schemas/evaluation.py) records the judge's two Boolean decisions and primary failure. It enforces consistent labels and reference integrity. It does not calculate semantics or rerun tools. See the [error taxonomy](error-taxonomy.md) for priority.

- A is 1 when the displayed answer meets the task's numerical and unit requirements.
- G is 1 when A is 1 and successful, correctly scoped, reproducible evidence supports the answer.
- The per-attempt gap is A − G. Report its mean in percentage points together with accuracy, grounded success, completion and coverage.

A missing citation may leave A at 1. A timeout, malformed response or abstention scores zero on both. Report replay-unavailable systems separately. Treat corrupted harness records as protocol failures and follow the study plan for rerunning the block.

Run `python -m pytest benchmarks/test_contracts.py` to verify the data boundary, numeric validation, ordering, citation and scoring invariants.
