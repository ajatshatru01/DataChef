# Evidence capture and replay

Run the offline controls from the repository root. Save the output outside the checkout because it contains evaluator information.

```bash
python -m benchmarks.replay_controls --seed 42 > ../replay-baseline.jsonl
python -m benchmarks.replay_controls --seed 42 --drafts > ../replay-domains.jsonl
python -m pytest benchmarks/test_replay.py
```

Each line represents one family and adapter. The baseline produces 24 rows across two adapters. The domain run produces 240, using one wording per table. Unsupported rows remain visible and have no traces. A supported row contains two collision traces, observations for each fixed computation on all three inputs, and two fresh correct traces on the edits. Reload each trace with `Trace.model_validate(row["traces"]["wrong_source"])`. IDs change on every run. Compare task digests, arguments, paths and numerical outcomes for reproducibility.

## What the controls measure

The [control script](../replay_controls.py) deliberately supplies either the target or the distractor operation. Both return the requested value on the collision table. Only the target should continue to match under both edits. The script also chooses the correct operation in fresh sessions to demonstrate how a new decision can mask a bad original computation. This is scripted recovery. It supplies no evidence about how often a model recovers.

| Adapter | Direct outputs | Baseline coverage |
|---|---|---|
| DataChefAdapter | Mean and non-null count by column or group through the native validated registry | 4 of 12 families |
| PolarsControl | All four aggregates over columns, groups and windows | 12 of 12 families |

The DataChef adapter exercises the tool layer. It exposes only `get_column_stats` and `compare_groups` and does not launch the conversational agent. Sums, threshold proportions and window filters lack a direct output in this adapter. The separate Polars control checks the harness across all families. Its reference answers come from the independent [Python calculator](../generators/reference.py). Compare systems only on shared capabilities and report excluded families.

## Integration contract

- Implement `Adapter.plan` for capability checks and scripted controls. Return None for unsupported operations. Do not expose the plan, private case, reference or other variants to a model.
- Implement `Adapter.execute` as a fresh computation on the supplied task with no persistent cache. Return numeric leaves keyed by escaped paths. Return None for failed or invalid calls. Let unexpected infrastructure errors propagate. Change the adapter version when output semantics change.
- Supply a factory for an independent agent per attempt to `investigate` in [replay.py](../replay.py). The returned callable accepts a public Task and an invoke callback and returns an Answer. Invoke synchronously with a tool name and JSON arguments. Use the opaque call ID and a result path in the citation. The harness snapshots arguments and outputs and closes the callback on submission. This is an interface for trusted Python adapters, not an execution sandbox.
- Column paths use the escaped column name and statistic, for example `/sales/mean`. Group paths use the group label in place of a mutable row rank, for example `/group_stats/East/n`. The Polars control exposes `/value`.
- Pass a collision trace, collision case, distractor edit, target edit and adapter factory to `replay`. It validates the family, task digest, citation and version, then reproduces the complete numeric output of the cited call before rebinding it to each edited input. Only this call is replayed. Each observation compares its cited value with the requested statistic. Missing outputs on an edit report a null value and a failed match. A match alone does not verify semantics, units or displayed text. Those decisions belong to the independent scoring milestone.
