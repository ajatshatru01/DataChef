"""
ContextBuilder — constructs the minimal, sanitized context snapshot sent to the
inference API.

Raw dataset rows, sample values, and local source filesystem paths are NEVER
included. Only structured ASCII-safe JSON metadata, condensed profile summaries,
and token-bounded sanitized tool results cross the model boundary.
"""

from __future__ import annotations

import json
from typing import Any

from datachef.context.models import (
    CategoricalStats,
    DatasetProfile,
    FindingDraft,
    NumericStats,
    ToolCallRecord,
)
from datachef.context.sanitizer import (
    ColumnAliases,
    PromptPrivacyConfig,
    build_sanitized_column_entry,
    sanitize_categorical_value,
    sanitize_tool_arguments,
    sanitize_tool_result,
    sanitize_tool_result_data,
    serialize_profile_as_json,
    wrap_untrusted_block,
    wrap_untrusted_json,
)
from datachef.context.token_budget import count_tokens, truncate_to_tokens


class ContextBuilder:
    """
    Builds per-turn context snapshots for the AI reasoning layer.

    Applies a real ``tokenizers``-backed token budget: if the assembled tool
    results block exceeds the budget, tool result entries are evicted from
    oldest to newest (and the newest entry truncated if still oversized).
    """

    # Budget for tool-results context sent to the model (leaves room for system prompt & response)
    _CONTEXT_TOKEN_BUDGET = 6_000
    # Per-result summary token cap inside per-turn context
    _MAX_RESULT_SUMMARY_TOKENS = 400

    def __init__(
        self,
        profile: DatasetProfile,
        privacy_config: PromptPrivacyConfig | None = None,
    ) -> None:
        self._profile = profile
        self._privacy_config = privacy_config
        self._alias_limit = 0

    @property
    def aliases(self) -> ColumnAliases:
        limit = self.privacy_config.max_column_name_length
        if limit != self._alias_limit:
            self._aliases = ColumnAliases([col.name for col in self._profile.columns], limit)
            self._alias_limit = limit
        return self._aliases

    @property
    def privacy_config(self) -> PromptPrivacyConfig:
        """Return explicit privacy config or live defaults from ``datachef.config``."""
        return (
            self._privacy_config
            if self._privacy_config is not None
            else PromptPrivacyConfig.from_config()
        )

    def set_privacy_config(self, privacy_config: PromptPrivacyConfig | None) -> None:
        """Update the runtime privacy configuration."""
        self._privacy_config = privacy_config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_schema_block(self) -> str:
        """
        Return a compact, sanitized JSON schema wrapped in an untrusted-data boundary.

        Local source paths and filenames are deliberately excluded.
        """
        policy = self.privacy_config
        columns = [
            build_sanitized_column_entry(
                name=col.name,
                dtype=col.dtype,
                role=col.inferred_role,
                null_pct=col.null_pct,
                n_unique=col.n_unique,
                stats=None,
                max_col_name_length=policy.max_column_name_length,
                max_cat_value_length=policy.max_categorical_value_length,
                redact_values=policy.redact_categorical_values,
            )
            for col in self._profile.columns
        ]
        for col, entry in zip(self._profile.columns, columns, strict=True):
            alias = self.aliases.forward[col.name]
            if alias != col.name:
                entry["display_label"] = entry["name"]
                entry["name"] = alias
        schema_json = serialize_profile_as_json(
            columns,
            row_count=self._profile.row_count,
            column_count=self._profile.column_count,
            duplicate_row_count=self._profile.duplicate_row_count,
            source_basename=None,
        )
        return wrap_untrusted_block(schema_json, label="DATASET SCHEMA")

    def build_profile_summary(self) -> str:
        """
        Return a condensed, sanitized JSON profile summary wrapped in a trust boundary.

        Respects configured categorical-value redaction and field-length limits.
        """
        policy = self.privacy_config
        summary: dict[str, Any] = {}

        # Missingness
        null_cols = sorted(
            (
                (self.aliases.forward[c.name], round(c.null_pct, 2))
                for c in self._profile.columns
                if c.null_pct > 0
            ),
            key=lambda x: -x[1],
        )
        if null_cols:
            summary["missing_columns"] = [
                {"column": name, "null_pct": pct} for name, pct in null_cols
            ]

        # Duplicates
        if self._profile.duplicate_row_count > 0:
            dup_pct = self._profile.duplicate_row_count / max(self._profile.row_count, 1) * 100
            summary["duplicate_rows"] = {
                "count": self._profile.duplicate_row_count,
                "pct": round(dup_pct, 2),
            }

        # Numeric summaries (cap at 8 columns to save tokens)
        numeric_entries: list[dict[str, Any]] = []
        for col in self._profile.numeric_columns()[:8]:
            s = col.stats
            if isinstance(s, NumericStats) and s.mean is not None:
                numeric_entries.append({
                    "name": self.aliases.forward[col.name],
                    "mean": round(float(s.mean), 4),
                    "std": round(float(s.std), 4) if s.std is not None else None,
                    "min": round(float(s.min), 4) if s.min is not None else None,
                    "max": round(float(s.max), 4) if s.max is not None else None,
                })
        if numeric_entries:
            summary["numeric_columns"] = numeric_entries

        # Categorical top values (cap at 6 columns, top 3 values each)
        cat_entries: list[dict[str, Any]] = []
        for col in self._profile.categorical_columns()[:6]:
            if isinstance(col.stats, CategoricalStats) and col.stats.top_values:
                top_values = [
                    {
                        "value": sanitize_categorical_value(
                            "" if t.get("value") is None else str(t.get("value", "")),
                            max_length=policy.max_categorical_value_length,
                            redact=policy.redact_categorical_values,
                        ),
                        "pct": round(float(t.get("pct", 0.0)), 2),
                    }
                    for t in col.stats.top_values[:3]
                ]
                cat_entries.append({
                    "name": self.aliases.forward[col.name],
                    "cardinality": col.n_unique,
                    "top_values": top_values,
                })
        if cat_entries:
            summary["categorical_columns"] = cat_entries

        # Correlations (top 5 strongest)
        if self._profile.correlation_matrix:
            corrs = _flatten_correlation_matrix(self._profile.correlation_matrix)
            corrs.sort(key=lambda x: -abs(x[2]))
            if corrs:
                summary["strongest_correlations"] = [
                    {
                        "col_a": self.aliases.forward[col_a],
                        "col_b": self.aliases.forward[col_b],
                        "pearson_r": round(float(r), 3),
                    }
                    for col_a, col_b, r in corrs[:5]
                ]

        if not summary:
            return ""
        return wrap_untrusted_json(summary, label="DATASET PROFILE")

    def build_tool_results_block(self, recent_records: list[ToolCallRecord]) -> str:
        """
        Format recent sanitized tool results as structured JSON inside a trust boundary.

        Evicts oldest entries first if total token count exceeds ``_CONTEXT_TOKEN_BUDGET``.
        """
        if not recent_records:
            return ""

        policy = self.privacy_config
        entries: list[dict[str, Any]] = []
        for record in recent_records:
            safe_args = sanitize_tool_arguments(self.aliases.project(record.arguments), privacy=policy)
            result_payload = self._sanitize_record_result(record, policy)
            entries.append({
                "call_id": sanitize_tool_result(str(record.call_id), max_length=128),
                "tool_name": sanitize_tool_result(str(record.tool_name), max_length=128),
                "arguments": safe_args,
                "result": result_payload,
            })

        def _render(items: list[dict[str, Any]], *, compact: bool = False) -> str:
            if compact:
                body = json.dumps({"results": items}, separators=(",", ":"), ensure_ascii=True, default=str)
                return wrap_untrusted_block(body, label="TOOL RESULTS")
            return wrap_untrusted_json({"results": items}, label="TOOL RESULTS")

        block = _render(entries)
        # Evict oldest entries first until the block fits the token budget
        while len(entries) > 1 and count_tokens(block) > self._CONTEXT_TOKEN_BUDGET:
            entries.pop(0)
            block = _render(entries)

        if count_tokens(block) > self._CONTEXT_TOKEN_BUDGET:
            compact_block = _render(entries, compact=True)
            if count_tokens(compact_block) <= self._CONTEXT_TOKEN_BUDGET:
                return compact_block
            newest = dict(entries[0])
            raw_result = newest.get("result", "")
            raw_text = (
                raw_result
                if isinstance(raw_result, str)
                else json.dumps(raw_result, separators=(",", ":"), ensure_ascii=True, default=str)
            )
            shell = dict(newest)
            shell["result"] = ""
            wrapper_overhead = count_tokens(_render([shell], compact=True))
            available = max(self._CONTEXT_TOKEN_BUDGET - wrapper_overhead, 1)
            suffix = "... [truncated]"
            while available > 0:
                truncated_result, _ = truncate_to_tokens(
                    raw_text,
                    max_tokens=available,
                    suffix=suffix,
                )
                candidate_entry = dict(newest)
                candidate_entry["result"] = truncated_result
                candidate = _render([candidate_entry], compact=True)
                if count_tokens(candidate) <= self._CONTEXT_TOKEN_BUDGET:
                    block = candidate
                    break
                available -= 1
            else:
                empty_block = _render([], compact=True)
                if count_tokens(empty_block) <= self._CONTEXT_TOKEN_BUDGET:
                    block = empty_block
                else:
                    block, _ = truncate_to_tokens(empty_block, max_tokens=self._CONTEXT_TOKEN_BUDGET)

        return block

    def build_turn_instruction(
        self,
        tool_calls_used: int,
        max_tool_calls: int,
        turns_used: int,
        max_turns: int,
        is_final_turn: bool,
    ) -> str:
        """Return the turn-end instruction appended to every user message."""
        if is_final_turn:
            schema = FindingDraft.model_json_schema()
            return (
                "This is your final turn. "
                "Do NOT call any more tools. "
                "Provide your final conclusion as a JSON object matching this schema exactly:\n"
                f"{json.dumps(schema, indent=2)}\n"
                "Populate numerical_claims with every statistic cited in conclusion or "
                "interpretation, referencing exact source_call_id and result_path values "
                "from the tool results above.\n"
                "Return ONLY valid JSON. Do not include any other text."
            )
        remaining_calls = max_tool_calls - tool_calls_used
        remaining_turns = max_turns - turns_used
        return (
            f"You have used {tool_calls_used}/{max_tool_calls} tool calls "
            f"and {turns_used}/{max_turns} turns. "
            f"Remaining budget: {remaining_calls} tool calls, {remaining_turns} turns. "
            "Call a tool if more evidence is needed, or provide your final conclusion."
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sanitize_record_result(
        self,
        record: ToolCallRecord,
        policy: PromptPrivacyConfig,
    ) -> Any:
        """Return a sanitized, token-bounded representation of a tool record's result."""
        if record.result_data:
            sanitized: Any = sanitize_tool_result_data(
                record.tool_name, self.aliases.result(record.tool_name, record.result_data), privacy=policy
            )
        else:
            raw_summary = record.result_summary or ""
            try:
                parsed = json.loads(raw_summary)
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, (dict, list)):
                sanitized = sanitize_tool_result_data(
                    record.tool_name, parsed, privacy=policy
                )
            else:
                sanitized = sanitize_tool_result(raw_summary, max_length=None)

        if isinstance(sanitized, str):
            truncated, _ = truncate_to_tokens(
                sanitized,
                max_tokens=self._MAX_RESULT_SUMMARY_TOKENS,
                suffix=" ... [truncated]",
            )
            return truncated

        serialized = json.dumps(sanitized, ensure_ascii=True, default=str)
        if count_tokens(serialized) <= self._MAX_RESULT_SUMMARY_TOKENS:
            return sanitized
        truncated, _ = truncate_to_tokens(
            serialized,
            max_tokens=self._MAX_RESULT_SUMMARY_TOKENS,
            suffix=" ... [truncated]",
        )
        return truncated


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _flatten_correlation_matrix(
    matrix: dict[str, dict[str, float | None]],
) -> list[tuple[str, str, float]]:
    """Flatten a symmetric correlation matrix to (col_a, col_b, r) triples (upper triangle)."""
    result: list[tuple[str, str, float]] = []
    cols = list(matrix.keys())
    for i, col_a in enumerate(cols):
        for col_b in cols[i + 1 :]:
            r = matrix[col_a].get(col_b)
            if r is not None:
                result.append((col_a, col_b, r))
    return result
