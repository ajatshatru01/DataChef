# DataChef-Bench v0.1 implementation plan

**Goal.** Measure how often a data analyst gives the right number while citing a computation that answers a different question. Compare replay of the cited operation with a fresh investigation after the data changes.

**Scope.** This milestone delivers a development benchmark for single numerical answers. It does not establish a population error rate or rank models. The [study protocol](study-protocol.md) governs the research design. The [literature review](literature-review.md) records prior work and unresolved novelty questions.

## Starting point

- [x] Run 16 scripted [pilot controls](pilot.py) using DataChef's statistics tool and finding composer.
- [x] Audit 388 external calibration records and identify 16 matched pairs across 14 tables. Keep original records outside Git. See [aggregate results](reuse-results.json).
- [x] Write preliminary research questions, a source register and a draft analysis plan.
- [ ] Complete full-text comparisons with TrustTable, CRAFT, RSAT, DataPRM and StatABench. Record supporting sections and any conflicting results before claiming novelty.

## Implementation sequence

Each numbered item is a suggested reviewable change. Start with the contracts. Generation and trace capture can then proceed independently. Scoring requires both, and the runner depends on validated scoring.

### 1. Define tasks, evidence and errors

- [x] Write `error-taxonomy.md` and `benchmark-specification.md`. Distinguish unsupported values, wrong columns, groups, periods, operations, units, denominators, missing citations and failed executions. Treat accidental correctness as an outcome that can accompany several errors.
- [x] Add versioned models in `schemas/task.py`, `schemas/evidence.py` and `schemas/evaluation.py`. Separate public questions and input tables from evaluator-only keys, variant labels, lineage and reference computations.
- [x] Specify units, precision, missing-value handling, interval endpoints, acceptable equivalent expressions, abstentions and malformed output. Store the displayed answer separately from the structured citation.

**Acceptance.** Round-trip valid examples. Reject invalid references and nonfinite results. A serialization test proves that model inputs contain no answer keys or intervention labels.

### 2. Generate 36 development tasks

- [x] Cross mean, sum, count and proportion with column, subgroup and time-window selection. Define count as non-null values in scope and proportion as qualifying observations divided by eligible observations. Specify the predicate and eligibility in each question. Reject empty denominators.
- [x] In `generators/`, build one seeded triplet per family. Keep question and schema fixed. Counterbalance column order and edit direction across families. Compute references independently of DataChef and hash inputs for reproducibility.
- [x] Store each development family together by lineage.
- [ ] Before held-out collection, reserve different templates and source tables and check near duplicates across splits.

| Example question asks for mean profit | Profit | Sales | Expected |
|---|---:|---:|---:|
| Equal values | 42 | 42 | 42 |
| Only sales changes | 42 | 57 | 42 |
| Only profit changes | 57 | 42 | 57 |

**Acceptance.** Identical seeds reproduce all 36 inputs and keys. Tests verify exact equality in the first variant and that only the intended statistic changes in each edit. Differences exceed the scoring tolerance.

### 3. Capture and replay evidence

- [x] Implement a shared adapter interface and a DataChef adapter in `adapters/`. Check support for every operation and scope before scheduling a comparison. Record unsupported capabilities explicitly.
- [x] Record opaque call IDs, invocation order, arguments, tool version, input digest, execution outcome and the cited result path in a harness-owned log. Reject references to failed or future calls.
- [x] Implement `replay.py`. First reproduce the original result on unchanged data. Then rebind the same operation to each edited table with caching disabled. Run fresh investigations separately in isolated sessions.

**Acceptance.** A sales calculation can return 42 on the collision table, yet fail the profit task on both edits. The replay test catches this even when a fresh agent run switches to profit. A stale cache cannot pass the unchanged-input check and both edits unnoticed.

### 4. Validate independent scoring

- [x] In `evaluators/`, compare answer-only matching, cited-value matching, trace semantics and intervention replay on the same outputs. Never use DataChef's verification status as the reference label.
- [x] Implement reference, constant-answer and wrong-column responders. Include valid alternative calculations, such as sum divided by non-null count for a mean, and negative controls for wrong scope and fabricated citations.
- [x] Report accuracy A, grounded success G, their gap A − G, completion, citation coverage and replay availability. Enforce G ≤ A per task. Report missing citations separately from incorrect ones.

**Acceptance.** A correct answer citing sales in the example collision receives A=1 and G=0. The reference responder passes all triplets. A constant responder fails target sensitivity. A model that always abstains receives zero grounded success. An undefined conditional rate stays undefined.

### 4.5. Pilot evaluation and inference diagnostics

- [x] Preserve strict metrics and report a versioned sentence parser separately.
- [x] Replay saved local pilots offline and test ambiguous claims, wrong evidence and partial runs.
- [x] Record budgets, model identity, tool settings, latency, throughput and Ollama termination reasons.
- [x] Provide opt-in context, thinking and compact tool settings.
- [ ] Measure live speed and completion under matched settings and independently validate the parser before freezing it.

See the [local pilot instructions](README.md#local-ollama-pilot) and
[development scoring rules](evaluators/README.md).

### 5. Run the development study

- [ ] Build `runner.py` with JSONL records and a run manifest containing code revision, input hashes, model revision, settings, tool and time budgets, seeds, latency and token usage. Redact sensitive information and preserve failures.
- [ ] Run offline controls first. Then compare at least two model configurations under identical task and citation instructions. Three repetitions of 36 tasks across two configurations yield 216 scheduled investigations, excluding controls and replay. Estimate cost before using paid endpoints.
- [ ] Report results by family and variant. Compare the collision gap against the mean gap on the two edits. Report fixed-operation replay and fresh-run recovery separately. Keep the external calibration outside model scores.

**Acceptance.** Every scheduled investigation has a result or failure record. A second analyst can reconstruct all summary metrics from the exported records. Report limitations and unexpected outcomes alongside favorable results.

### 6. Prepare the confirmatory study

- [ ] Use development variability to simulate power and null coverage at the independent-family level. Repeated runs and edited tables stay in their original clusters.
- [ ] Document ambiguous cases, human review procedures and any applicable ethics requirements. Freeze primary model, exclusions, sample size, stopping rule, scoring, prompt and analysis code.
- [ ] Register the protocol before examining held-out outcomes. Record deviations in a dated amendment. If independent families are insufficient, label the findings exploratory.

**Acceptance.** A versioned protocol, independent evaluation split, reproducibility manifest and power report are available before confirmatory collection. Public registration and external releases are separate publication steps.

## Checks from the repository root

Use the development environment. The current pilot was tested with Python 3.12 and tokenizers 0.23.3. Run the benchmark tests explicitly because the default pytest configuration selects only `tests/`.

```bash
python -m pytest tests benchmarks
python -m ruff check datachef tests benchmarks
python -m mypy datachef benchmarks
python -m benchmarks.pilot
```

To verify the external audit independently, follow the [pinned input and checksum instructions](study-protocol.md). Keep source data, hidden keys, private traces and credentials outside the committed files.
