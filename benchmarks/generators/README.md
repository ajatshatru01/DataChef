# Development tables and language drafts

Run from the repository root with development dependencies installed. Choose new output directories outside Git. Each command is an alternative view of the development data.

```bash
python -m benchmarks.generators ../baseline --seed 42
python -m benchmarks.generators ../domains --seed 42 --drafts
python -m benchmarks.generators ../wordings --seed 42 --drafts --wordings 3
python -m pytest benchmarks/test_generation.py
```

| Selection | Families | Tables | Questions with tables |
|---|---:|---:|---:|
| Baseline | 12 | 36 | 36 |
| Draft domains | 120 | 360 | 360 |
| Same draft domains with three phrasings | 120 | 360 | 1,080 |

The last set includes the second. Never pool them as independent data. The drafts share generator logic and question templates with the baseline. These are development stress tests only. No held-out split has been drawn.

## How the controls work

Each metric (mean, sum, non-null count and proportion strictly above a threshold) is applied to two columns, two sites or two monthly windows. For the latter scopes the two operations select different rows from the same measurement. Additional out-of-scope rows help distinguish unfiltered computations. Each pair starts with equal statistics and independent measurements. Each edit changes one cell relative to that starting table. Both edits move the selected statistic by the same signed amount. Position and sign are balanced across the 12 families in each domain.

Means and sums use matched sums of deviations. Mean edits preserve the fractional part. Counts change by inserting or removing one observation. Proportions use eight eligible rows and move one value across the threshold. The fixed sizes, limited vocabulary and templated structure are possible shortcuts. Test generalization on different generators before inferring real-world performance.

The [reference calculator](reference.py) uses Python arithmetic over the public table and the requested operation. Tests recompute both operations with Polars. The [task contract](../benchmark-specification.md) defines missing values and date boundaries.

## Data handling

Give a fresh agent only one record from shuffled `tasks.jsonl` at a time. Never grant it access to the parent folder, sibling tasks or `evaluator/`. Directory separation alone does not sandbox an agent. The private manifest records the seed, Python runtime, generator version, wording count, draft digest and task digests in case order. Match public inputs to private cases via Task.digest(), preserving column order. Each lineage groups the three interventions and their paraphrases. Keep related tables and template variants together. Before any held-out evaluation, reserve new sources and templates and check near-duplicates against development inputs.

## Language provenance and review

[Scenario drafts](scenarios.json) and the three phrasing templates were written by the Codex assistant during implementation. No separate inference service or trained generator was run. Exact model revision and sampling parameters are unavailable. The committed drafts are the reproducible artifact. They have **not undergone independent human review**. They vary names and wording, not the underlying domain distributions. The baseline also uses assistant-written code and templates. It cannot serve as a human-authored comparison cohort.

For additional drafts, pass `--drafts path/to/scenarios.json`. Use this suggested prompt for a future generation run and save the actual prompt, provider, model revision, generation date, settings, raw output and review decisions separately.

> Return a JSON array of objects with exactly domain, first, second and unit. Use distinct lowercase snake_case measurement names and a unique domain per object. Choose two independently variable, additive quantities in the same unit that can plausibly have equal averages, missing observations and values between 4 and 100. Use minutes, items, kWh, calls, passengers or units. Do not supply tables, thresholds, calculations, labels or answers.

The loader rejects extra fields, invalid identifiers, unsupported units, duplicate pairs and reserved columns. It cannot establish semantic plausibility. Review every new pair for unit compatibility, independence, realistic ranges and meaningful sums. Reject accounting identities, cumulative totals, impossible orderings and sensitive attributes. Check sample questions and their phrasings for consistent interpretation across all scopes. Document exclusions before any comparative study.
