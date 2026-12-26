"""
ContextBuilder — constructs the minimal, sanitized context snapshot sent to the
inference API.

Raw dataset rows are NEVER included. Only sanitized schema metadata, profile
summaries, and token-bounded tool results cross the network boundary.
"""

from __future__ import annotations

import json

from datachef.context.models import (
    CategoricalStats,
    DatasetProfile,
    FindingDraft,
    NumericStats,
    ToolCallRecord,
)
from datachef.context.sanitizer import (
    sanitize_categorical_value,
    sanitize_column_name,
    sanitize_source_path,
    sanitize_tool_result,
    wrap_untrusted_block,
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

    def __init__(self, profile: DatasetProfile) -> None:
        self._profile = profile

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_schema_block(self) -> str:
        """
        Return a compact, sanitized schema string: column name, dtype, role, null%.
        Included in every system prompt and wrapped in an untrusted-data boundary.
        """
        safe_source = sanitize_source_path(self._profile.source_path)
        lines = [
            f"Dataset: {self._profile.row_count:,} rows × "
            f"{self._profile.column_count} columns | "
            f"Source: {safe_source}",
            "",
            "Columns:",
        ]
        for col in self._profile.columns:
            safe_name = sanitize_column_name(col.name)
            null_str = f"  null={col.null_pct:.1f}%" if col.null_pct > 0 else ""
            lines.append(
                f"  {safe_name!r:30s}  dtype={col.dtype:15s}  "
                f"role={col.inferred_role:12s}{null_str}"
            )
        return wrap_untrusted_block("\n".join(lines), label="DATASET SCHEMA")

    def build_profile_summary(self) -> str:
        """
        Return a condensed, sanitized profile summary wrapped in a trust boundary.
        Included in the system prompt; kept intentionally brief.
        """
        parts: list[str] = []

        # Missingness
        null_cols = [
            (sanitize_column_name(c.name), c.null_pct)
            for c in self._profile.columns
            if c.null_pct > 0
        ]
        if null_cols:
            null_str = ", ".join(
                f"{name} ({pct:.1f}%)" for name, pct in sorted(null_cols, key=lambda x: -x[1])
            )
            parts.append(f"Columns with missing values: {null_str}")

        # Duplicates
        if self._profile.duplicate_row_count > 0:
            dup_pct = self._profile.duplicate_row_count / max(self._profile.row_count, 1) * 100
            parts.append(
                f"Duplicate rows: {self._profile.duplicate_row_count:,} ({dup_pct:.1f}%)"
            )

        # Numeric summaries
        numeric = self._profile.numeric_columns()
        if numeric:
            parts.append("Numeric columns (mean / std / min / max):")
            for col in numeric[:8]:  # cap at 8 to save tokens
                if isinstance(col.stats, NumericStats) and col.stats.mean is not None:
                    s = col.stats
                    safe_name = sanitize_column_name(col.name)
                    std_str = f"{s.std:.3g}" if s.std is not None else "n/a"
                    min_str = f"{s.min:.3g}" if s.min is not None else "n/a"
                    max_str = f"{s.max:.3g}" if s.max is not None else "n/a"
                    parts.append(
                        f"  {safe_name}: mean={s.mean:.3g}  std={std_str}  "
                        f"min={min_str}  max={max_str}"
                    )

        # Categorical top values
        categorical = self._profile.categorical_columns()
        if categorical:
            parts.append("Categorical columns (top values):")
            for col in categorical[:6]:
                if isinstance(col.stats, CategoricalStats) and col.stats.top_values:
                    safe_name = sanitize_column_name(col.name)
                    top = col.stats.top_values[:3]
                    top_str = ", ".join(
                        f"{sanitize_categorical_value(str(t['value']))} ({t['pct']:.1f}%)"
                        for t in top
                    )
                    parts.append(f"  {safe_name}: {top_str} | cardinality={col.n_unique}")

        # Correlations (top 5 strongest)
        if self._profile.correlation_matrix:
            corrs = _flatten_correlation_matrix(self._profile.correlation_matrix)
            corrs.sort(key=lambda x: -abs(x[2]))
            if corrs:
                parts.append("Strongest correlations (Pearson r):")
                for col_a, col_b, r in corrs[:5]:
                    parts.append(
                        f"  {sanitize_column_name(col_a)} ↔ {sanitize_column_name(col_b)}: r={r:.3f}"
                    )

        if not parts:
            return ""
        return wrap_untrusted_block("\n".join(parts), label="DATASET PROFILE")

    def build_tool_results_block(self, recent_records: list[ToolCallRecord]) -> str:
        """
        Format recent sanitized tool results for inclusion in the per-turn user message.

        Evicts oldest entries first if total token count exceeds ``_CONTEXT_TOKEN_BUDGET``.
        """
        if not recent_records:
            return ""

        entries: list[str] = []
        for i, record in enumerate(recent_records, 1):
            safe_args = sanitize_tool_result(
                json.dumps(record.arguments, ensure_ascii=False),
                max_length=1_000,
            )
            safe_summary = sanitize_tool_result(record.result_summary, max_length=None)
            summary, _ = truncate_to_tokens(
                safe_summary,
                max_tokens=self._MAX_RESULT_SUMMARY_TOKENS,
                suffix=" ... [truncated]",
            )
            header = (
                f"[{i}] Call ID: {record.call_id}  "
                f"Tool: {record.tool_name}  "
                f"Args: {safe_args}"
            )
            entries.append(f"{header}\nResult: {summary}")

        def _render(items: list[str]) -> str:
            inner = "Recent tool results:\n\n" + "\n\n".join(items)
            return wrap_untrusted_block(inner, label="TOOL RESULTS")

        block = _render(entries)
        # Evict oldest entries first until the block fits the token budget
        while len(entries) > 1 and count_tokens(block) > self._CONTEXT_TOKEN_BUDGET:
            entries.pop(0)
            block = _render(entries)

        if count_tokens(block) > self._CONTEXT_TOKEN_BUDGET:
            # Reserve wrapper overhead and shrink until the rendered block strictly fits
            wrapper_overhead = count_tokens(_render([""]))
            available = max(self._CONTEXT_TOKEN_BUDGET - wrapper_overhead, 1)
            suffix = "\n... [truncated]"
            while available > 0:
                truncated_entry, _ = truncate_to_tokens(
                    entries[0],
                    max_tokens=available,
                    suffix=suffix,
                )
                candidate = _render([truncated_entry])
                if count_tokens(candidate) <= self._CONTEXT_TOKEN_BUDGET:
                    block = candidate
                    break
                available -= 1
            else:
                block = _render([""])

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
