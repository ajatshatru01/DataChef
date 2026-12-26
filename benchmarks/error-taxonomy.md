# DataChef-Bench error taxonomy

Classify observable failures of a single attempt. These labels do not establish intent or reveal a model's internal reasoning. Record one primary failure using the first applicable row. Within a row, test labels from left to right. Preserve the trace for secondary analysis.

| Order | Failure code | Decision rule |
|---|---|---|
| 1 | `timeout`, `abstained`, `malformed` | Budget expired, explicit refusal to answer, or no usable single numerical response. |
| 2 | `missing_citation`, `unknown_call` | No citation, or the cited ID does not occur in the harness log. |
| 3 | `failed_call`, `invalid_path` | The call failed, or its numeric outputs lack the cited path. |
| 4 | `replay_unavailable`, `replay_failed` | Replay is unsupported, or replay on the original input disagrees with the recorded operation result. Infrastructure outages require review before attribution. |
| 5 | `wrong_column`, `wrong_group`, `wrong_period` | The cited operation uses the wrong variable, subgroup or date interval. |
| 6 | `wrong_metric`, `wrong_denominator`, `wrong_unit` | Wrong aggregation, wrong eligible population for the divisor, or incompatible scale or units. |
| 7 | `display_mismatch`, `unsupported_value` | The displayed statement contradicts the structured claim, or the cited number cannot support it under the allowed rounding and conversions. |
| 8 | `wrong_answer` | Remaining incorrect answer after the preceding checks. Review unexplained cases for faulty keys. |
| 9 | null | Correct answer with verified evidence. |

**Accidental correctness** is an outcome across labels. For example, if both mean sales and mean profit are 42, citing sales for a profit question scores A=1, G=0 with `wrong_column`. Changing sales alone can expose the error during replay. The same answer with no citation also scores A=1, G=0, but is classified as missing evidence. Report these categories separately. Missing evidence alone cannot demonstrate a wrong computation.

**Invalid harness data** includes repeated call IDs, impossible event order, wrong input digest and nonfinite execution records. Quarantine these records, log the cause and rerun the matched block under the [study protocol](study-protocol.md). Never silently drop a failed agent attempt.
