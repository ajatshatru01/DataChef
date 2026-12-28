# Independent scoring controls

Run these offline from the repository root with the development dependencies installed.

```sh
python -m benchmarks.evaluators --seed 42 > controls.jsonl
python -m benchmarks.evaluators --drafts --seed 42 > drafts.jsonl
```

Each line reports one adapter's totals and breakdown by variant for each scripted responder.
The default pack has 12 matched families of three tasks each. The drafts use one wording
per domain across ten domains. The native adapter supports column and grouped means
and counts, covering four families per domain. Unsupported families are listed separately
and excluded from rates. The Polars control covers all twelve. Compare adapters only
on shared tasks.

## Reading the scores

- Accuracy (A) checks a single displayed number against the independent reference
  within the case tolerance. Omitted units inherit the requested unit. Percentages
  convert to ratios. Abstentions, malformed answers and timeouts score zero.
- Grounded success (G) additionally requires agreement with the declared claim,
  a resolvable citation, matching computation and scope, and reproduction of the
  recorded outputs on the original table. The gap is 100 × (A − G) percentage points.
- Completion, cited numeric agreement, semantic agreement and triplet replay
  availability also use all scheduled attempts for that responder as the denominator.
  A cited value can agree with the display even when both are wrong.
- Citation coverage uses answered attempts. Missing and incorrect citations have
  separate counts. Replay failures and unavailable replays are reported separately.
  Conditional rates with an empty denominator are JSON null.
- With an ordered family supplied to `score`, the evaluator holds the cited call
  and result path fixed across the original and two sibling tables. Intervention
  agreement requires all three values to match their respective targets and is
  reported among completed triplet replays. This measures the computation's
  behavior. Measuring agent recovery requires fresh investigations.

At seed 42 the Polars wrong-source responder matches the requested number on
12 of 36 tasks and cites its displayed value on all 36. None qualify as grounded.
The reference and the equivalent mean using non-null counts pass. Other controls
repeat the original answer without evidence, fabricate a citation, abstain, or
divide by all rows despite missing values. These are evaluator checks. They
cannot estimate how frequently a model makes these errors.

## FastAPI investigations

Use `benchmarks.adapters.fastapi.investigate_api(task, client, final_response)`
with an HTTPX client configured for the API and a dedicated instrumented provider.
The callback must return the raw final JSON submission for that same request.
The bridge uploads Parquet in a fresh session, reads the investigation event
stream and pairs the execution log with the original citation. The API filters
claims, so the displayed finding alone cannot recover rejected citations.
Score the returned trace with `DataChefAdapter` and the matching case.
See `benchmarks/test_scoring.py` for a scripted integration test. The React UI
and live model providers are outside these controls.
