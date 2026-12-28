# DataChef-Bench

[Implementation plan](implementation-plan.md) · [Study protocol](study-protocol.md) · [Literature review](literature-review.md)
[Benchmark specification](benchmark-specification.md) · [Error taxonomy](error-taxonomy.md)
[Generate development tables and review scenario drafts](generators/README.md)
[Run evidence capture and replay controls](adapters/README.md)
[Run the independent scoring controls](evaluators/README.md)



Working paper title — *Right by Coincidence? Testing Evidence Attribution in Data Analysis Agents with Matched Table Interventions*

## Development protocol 0.1

**Primary question.** Among numerically correct responses, how often does the cited computation fail to support the answer? A secondary question asks whether the same agent changes its answer appropriately when only the requested quantity changes.

The unit of analysis is a task on a dataset. Record the question, input table version, final response, executed tool trace and resource use. Keep the scoring key outside agent inputs. The first track uses a fixed tool interface and budget across models. A later framework comparison should report systems without observable traces separately.

## Runnable controls

From the repository root with development dependencies active, run

```sh
python -m benchmarks.pilot > pilot.jsonl
```

The pilot calls DataChef's column statistics tool, checks its means against Python's statistics.mean, repeats each call and passes scripted drafts to FindingComposer. The scorer derives correctness and evidence support independently of the composer. In this restricted task each call covers exactly one column and one mean is cited. General agents will need a mapping from executed arguments and result paths to equivalent computations.

Two datasets share the same profit column. Sales has the same mean in one dataset and a different mean in the other. Ask about both columns and supply four drafts per question. Each row records numerical correctness, grounding and composer acceptance separately.

Observed on main at 3d168ce, with two identical runs of 16 development controls each.

| Scripted answer | Correct value | Supported by citation | Accepted by composer |
|---|---:|---:|---:|
| Correct and cited | 4/4 | 4/4 | 4/4 |
| Other column cited with its value | 2/4 | 0/4 | 4/4 |
| Wrong value with requested column cited | 0/4 | 0/4 | 0/4 |
| Correct without citation | 4/4 | 0/4 | 0/4 |

These cases exercise the evaluator. They do not estimate model behavior or population error rates. The accepted column can change with the DataChef revision. Missing citations are distinguishable from explicit false citations through the source field.

## Proposed first agent study

1. Build 12 development task families crossing mean, count, sum and proportion with column, subgroup and time-window selection. Check tool support before including a family in a comparison. Generate three tables per family with an equal-value distractor, a changed distractor only, and a changed target only. Balance column order and vary names. This yields 36 development tasks per run.
2. Run a reference responder, a deliberately misattributing responder and two model configurations on identical tasks. Keep the prompt, tool permissions, turn cap and timeout fixed. Record model revision, tokenizer, seeds where supported, hardware, prompt version and dataset digest. Run three repetitions per model to estimate variability.
3. Compare answer-only scoring, citation value matching and an independent reference evaluator. Accept equivalent successful calculations. Review ambiguous traces blind to model identity with two raters and adjudicate disagreements. Include a prose check so a correct structured field cannot conceal a contradictory answer.
4. Report correct answers over all assigned tasks, correct and supported answers over all tasks, and incorrect citations among correct answers with citations. Separately report missing citations among correct answers, abstentions, malformed responses and timeouts. Undefined conditional rates stay undefined. Score paired tasks for distractor invariance and correct target changes together so constant answers cannot win.
5. Use the pilot to plan sample size. Freeze scoring, budgets and exclusions before generating held-out tasks. Split by dataset and template family, keeping all variants together. For the main study report paired differences with 95% intervals resampling independent families, keeping repeats together. Never tune prompts on the held-out set.

## Extensions aligned with agents.md section 12

| Dimension | Measurement |
|---|---|
| Numerical correctness | Compare with independently derived values under declared units and rounding rules |
| Tool selection | Accept multiple prevalidated paths for the core analytical step |
| Follow-up quality | Blind human ratings of whether calls add evidence |
| Discovery | Report fraction of null datasets with any false finding, plus signal recovery on planted datasets |
| Replay | Compare stored results with re-execution on identical inputs, separately from model variation |
| Efficiency | Median and p95 latency, prompt tokens and tool calls, including failed attempts |

See the [literature review and novelty assessment](literature-review.md) for the prior work, proposed primary endpoint and outstanding full-text checks.

See the [study plan and data register](study-protocol.md) for the external calibration, reproduction commands and proposed analysis.

## Local Ollama pilot

From the repo root, activate a Python 3.11 virtual environment and start Ollama
on port 11434. The pilot runs FastAPI in process. No separate UI or API server
is required. Use a tool-capable local model and specify its exact installed tag.

```sh
python -m pip install -e ".[dev]"
ollama pull qwen2.5:7b
ollama list
python local_pilot.py qwen2.5:7b
```

Check the three records in the new `pilot-*.jsonl` file. Each investigation
gets a fresh session. Inspect provider responses, tool calls and citations
alongside the scores. An incomplete pilot retains errors and skips the aggregate.
Keep these files private until reviewed.

Run `python local_pilot.py qwen2.5:7b --families 4` for all 12 supported tasks
including the initial triplet. This exploratory pilot uses seed 42 for the data.
It does not implement the full 216-investigation study.

### Rescore a saved pilot without Ollama

From the same virtual environment, run this on one original pilot file at a time.

```powershell
python -m benchmarks.rescore pilot-1798475047865194700.jsonl --output diagnostic.json
```

The command regenerates the development tasks from the dataset seed, checks task
hashes and expected values, then replays the saved citations locally. It creates
a separate report, refuses to overwrite files and leaves the JSONL unchanged.
Omit `--output` to print only. Compare the source SHA-256 and retain the original
code revision and environment. A tool version mismatch can prevent replay.
Invalid rows, duplicate tasks, mixed settings, recorded provider errors and
incomplete triplets suppress aggregate scores. Older files lack a planned
family count, so entirely absent triplets cannot be detected for those runs.

### Measure inference cost

Use the same installed tag and budgets for every comparison. For example, in
PowerShell, try the following exploratory conditions separately.

```powershell
$env:DATACHEF_MAX_WALL_SECONDS="600"
$env:DATACHEF_MAX_TURNS="2"
python local_pilot.py datachef-qwen:latest --context 8192
python local_pilot.py datachef-qwen:latest --context 8192 --compact
python local_pilot.py datachef-qwen:latest --context 8192 --think off
```

Omitting context or thinking overrides preserves Ollama defaults. Check that
the model supports the requested thinking mode. Compact mode restricts the
prompt and dispatcher to get_column_stats and compare_groups. Treat it as a
separate agent configuration. Keep tools and budgets identical across models
in a comparison. Record hardware, Ollama version and cold versus warm starts.
The data seed controls generated tables only.

Each row contains settings, Git revision, model digest, responses with usage,
and an ordered list of inferences. Each inference includes a prompt hash,
native done_reason and observed seconds including retries. Ollama's reported
load, prompt and generation durations and throughput refer to the successful
request. Missing measurements are null. The full row duration also includes
upload, processing and evaluation. Inspect individual calls in PowerShell.

```powershell
Get-Content .\pilot-YOUR_RUN.jsonl | ForEach-Object {
    ($_ | ConvertFrom-Json).inferences
} | Format-Table seconds,load_seconds,prompt_seconds,generation_seconds,generation_tokens_per_second,done_reason
```

See [scoring rules](evaluators/README.md) for the two evaluation tracks.
