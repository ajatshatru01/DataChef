# DataChef-Bench study plan and external-data register

Version 0.2 · 2026-12-26 · Exploratory work in progress. No public preregistration, ethics approval, held-out evaluation or model ranking is claimed. The pilot and audit informed this design. Changes to confirmatory analyses require a dated amendment describing what was already observed.

## Study 0 — External calibration, completed

We selected TrustTable's WikiTableQuestions panel because it supplies contrasting evidence labels and an explicit upstream license. We used the faithful and grounding-error files only. These are deliberately constructed positive and negative examples with correct answers by design. The exercise checks how a scoring rule behaves, not the frequency of errors in the wild.

**Attribution.** [TrustTable authors, ACL 2026](https://aclanthology.org/2026.acl-long.1612/), [diagnostic annotations and data notice](https://github.com/chrischowfy/TrustTable/blob/36a4a6b0cf4ea809661f77c23ff62ba36dc5c28e/LICENSE-DATA), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Underlying [WikiTableQuestions by Pasupat and Liang, 2015](https://github.com/ppasupat/WikiTableQuestions/tree/7d455a5a707b96341ef72aff9428749d443d8aa9), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The license check concerns these releases. No source tables, questions, reasoning samples or derived task files are distributed here. Preserve upstream notices, attribution, modification history and applicable share-alike terms if preparing adapted material. The DataChef code license does not relicense external data.

**Reproduction.** Obtain the two unmodified files from the [pinned panel](https://github.com/chrischowfy/TrustTable/tree/36a4a6b0cf4ea809661f77c23ff62ba36dc5c28e/data/small/panel_c_wtq) in a separate directory. The [offline audit](reuse_audit.py) checks their SHA-256 digests before parsing. Run from the checkout root with the development environment active.

```bash
python -m benchmarks.reuse_audit /path/to/panel_c_wtq > /tmp/dc-reuse.json
diff -u benchmarks/reuse-results.json /tmp/dc-reuse.json
python -m pytest benchmarks
```

Pair on serialized table content (sorted object keys, preserved row and column order), exact question and stringified gold answer. Require one record per class for each key. Predicted answers are excluded from the key. Score exact string equality between supplied answers and gold answers. Use the released class as a reference label without independently adjudicating it. This is a custom diagnostic, not the official TrustTable metric.

| Selection or outcome | Faithful | Grounding error |
|---|---:|---:|
| Input records | 200 | 188 |
| Exact answer matches | 200 | 188 |
| Excluded from paired analysis | 184 | 172 |
| Unique matched records | 16 | 16 |
| Exact answer matches within pairs | 16 | 16 |

[Machine-readable results](reuse-results.json). Of 73 IDs shared across files, 16 have identical question text. IDs alone are unsuitable join keys. Exact matching can exclude paraphrases. The 16 pairs span 14 distinct structured tables. Report selection loss and avoid treating 32 rows as independent observations. No significance test is warranted for this designed control. All these data are development-only. Do not feed filenames, labels, generation fields or gold answers to a model.

## Other sources and reuse boundaries

| Source reviewed | Decision |
|---|---|
| [InfiAgent](https://github.com/InfiAgent/InfiAgent/tree/3d6c4a70198e0a41fadf539f5b43c88b8c1a2d9c) | Its README distinguishes Apache 2.0 code and CC BY-NC 4.0 data. Reference its scoring approach. Exclude the data pending noncommercial scope and underlying source review. |
| [StatValidBench notice](https://github.com/liangyou03/StatValidBench/blob/95068effe1f3dbc4a22c8492fa8e4475802c8f37/DATA_NOTICE.txt) | Archived tables have a limited stated purpose and upstream terms. Exclude them. Independently implement synthetic controls. |
| [StatABench](https://github.com/DingYX0731/StatABench/tree/44f6558d752cf8b243bcda64c985101fdbc4bb11) | GPL-3.0 repository license. Compare its open and closed tracks. No code copied or independent dataset permissions assumed. |
| [DataBench](https://aclanthology.org/2024.lrec-main.1179/) | Candidate real-table transfer set. Verify each source and split before ingestion. |
| Other literature | Methods and citations only until source version, terms, attribution, data sensitivity and permitted transformations are recorded. |

## Study 1 — Proposed confirmatory design

**Hypothesis.** The difference between answer accuracy and grounded accuracy is larger under exact target–distractor equality than under matched changes to a single value. The estimand applies to the defined stress-test distribution. Estimating natural prevalence requires a separately sampled real-world cohort.

1. Use the development families in the [pilot plan](README.md) to measure variance and check feasibility. Construct new held-out families with disjoint question templates and source tables. Group duplicates and near-duplicates by table lineage and template before splitting. Keep all variants of a source together. Record hashes, transformations and split assignments in an evaluator-only manifest. Public releases may be in pretraining data. Report that uncertainty.
2. Use identical citation instructions, tools, time and call budgets across systems. Randomize task order and counterbalance column position and edit direction. Isolate sessions, caches and files. Use opaque call IDs. Capture executed arguments, outputs, timestamps and final citations independently. Never provide scoring keys, future variants or original answers. Use synthetic data locally until hosted processing is separately cleared.
3. For every assigned task, score A for correct displayed answer and G for a correct answer supported by successful, semantically appropriate, reproducible cited evidence. Require G ≤ A. Accept equivalent computations. Record failures, missing citations, replay errors and semantic mismatches separately. Timeouts and invalid answers score zero on both. Count correct uncited answers as A=1, G=0. Retain all attempts. If the harness itself fails, document the fault and rerun the whole matched block under the locked configuration.
4. Define D = A − G. Within a family compute D(collision) − [D(target edit) + D(distractor edit)]/2. Average repeats and tasks within families, then weight independent families equally. Report the mean contrast in percentage points, alongside A, G, completion and citation coverage. Use a paired 95% bootstrap interval resampling independent families with all variants and repeats intact. If families share a generator or source that induces dependence, cluster at that higher level. Report descriptive results only when independent clusters are insufficient.
5. Primary analysis uses a single prespecified model configuration. Separately compare the original operation replayed on edited tables with fresh investigations, following the [review](literature-review.md). Label other model comparisons exploratory unless separately powered and preregistered with Holm adjustment. Never infer a model's internal reasoning from replay alone.
6. Before confirmatory collection, simulate cluster-level power from development variability for a proposed 10 percentage point contrast, two-sided 5% level and 80% power. Justify the effect threshold, validate null coverage, freeze sample size and stopping rule, model revisions, code hashes, seeds, budgets, exact scoring tolerances and exclusions. If power is infeasible, retain exploratory status. Publish a time-stamped registration before seeing held-out outcomes.
7. Before human review, determine applicable institutional ethics and consent requirements. Use two independent blinded reviewers for ambiguous cases, document compensation and instructions, report agreement before adjudication and record unresolved cases. Report sensitivity bounds for ambiguous labels. Restrict raw trace access and redact sensitive information.
8. Archive versioned scripts, environment lock, aggregate results, run manifests, deviations, funding, conflicts, contributor roles and AI assistance disclosures. Report negative results and costs. Review against the [NeurIPS paper checklist](https://neurips.cc/public/guides/PaperChecklist) and prepare a dataset datasheet covering collection, limitations, access and maintenance before release.
