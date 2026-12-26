"""
FindingComposer — synthesizes a completed investigation into a structured Finding.

Separates computed evidence from the model's interpretation, validates structured
NumericalClaim provenance against deterministic tool ``result_data``, and
extracts stated limitations from the final model response.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any

from datachef.context.models import (
    Evidence,
    Finding,
    FindingDraft,
    InvestigationState,
    NumericalClaim,
    ToolCallRecord,
)

# Relative and absolute tolerances when comparing exact claimed vs. computed numbers
_REL_TOL = 1e-4
_ABS_TOL = 1e-6
_PERCENT_UNITS = {"%", "pct", "percent", "percentage"}
_RATIO_UNITS = {"ratio", "proportion", "fraction"}


class FindingComposer:
    """Composes a Finding from an InvestigationState at the end of the loop."""

    def compose(
        self,
        state: InvestigationState,
        question: str,
        trigger: str,
        final_response_content: str,
        model_id: str,
        provider: str,
        temperature: float,
        hit_limit: bool = False,
        limit_reason: str | None = None,
        error: str | None = None,
    ) -> Finding:
        """
        Build a Finding from the accumulated investigation state.

        Parameters
        ----------
        state:
            The current InvestigationState containing tool call records.
        question:
            The original question or discovery candidate description.
        trigger:
            "conversational" or "discovery".
        final_response_content:
            The model's final text response (the conclusion turn).
        model_id, provider, temperature:
            Model configuration metadata for reproducibility.
        hit_limit:
            Whether the loop was terminated by a limit rather than natural conclusion.
        limit_reason:
            Which limit was hit (e.g., "max_tool_calls", "max_turns", "timeout").
        error:
            Set if the investigation failed with a non-recoverable error.
        """
        draft = _parse_finding_draft(final_response_content)
        validated_primary_ids: set[str] = set()

        successful_records = [
            r for r in state.tool_call_log
            if r.validation_passed and r.execution_succeeded
        ]
        record_by_id = {r.call_id: r for r in successful_records}

        if draft is not None:
            conclusion = draft.conclusion
            interpretation = draft.interpretation
            limitations = list(draft.limitations)

            for cid in draft.primary_evidence_call_ids:
                if cid in record_by_id:
                    validated_primary_ids.add(cid)
                else:
                    limitations.append(
                        f"Note: Model referenced an unknown tool call ID '{cid}', "
                        "which was excluded from verified evidence."
                    )
        else:
            conclusion, interpretation, limitations = _parse_conclusion(final_response_content)

        evidence: list[Evidence] = []
        for i, record in enumerate(successful_records):
            is_primary = (
                record.call_id in validated_primary_ids
                if validated_primary_ids
                else (i == len(successful_records) - 1)
            )
            evidence.append(Evidence(
                call_id=record.call_id,
                turn_index=record.turn_index,
                tool_name=record.tool_name,
                arguments=record.arguments,
                result_summary=record.result_summary,
                result_data=record.result_data,
                chart_json=record.chart_json,
                execution_time_ms=record.execution_time_ms,
                execution_succeeded=record.execution_succeeded,
                result_truncated=record.result_truncated,
                timestamp=record.timestamp,
                is_primary=is_primary,
            ))

        verified_claims, unverified_claims, claim_notes = _verify_and_collect_claims(
            prose_text=f"{conclusion}\n{interpretation}",
            declared_claims=draft.numerical_claims if draft is not None else [],
            successful_records=successful_records,
            record_by_id=record_by_id,
        )
        limitations.extend(claim_notes)

        return Finding(
            session_id=state.session_id,
            dataset_fingerprint=(
                state.dataset_profile.dataset_fingerprint if state.dataset_profile else ""
            ),
            trigger=trigger,  # type: ignore[arg-type]
            question=question,
            conclusion=conclusion or final_response_content,
            evidence=evidence,
            tool_call_log=list(state.tool_call_log),
            interpretation=interpretation,
            limitations=limitations,
            unverified_numerical_claims=unverified_claims,
            numerical_claims=verified_claims,
            tool_call_count=state.tool_call_count,
            turn_count=state.turn_count,
            hit_limit=hit_limit,
            limit_reason=limit_reason,
            model_id=model_id,
            provider=provider,
            temperature=temperature,
            error=error,
        )

    def compose_error_finding(
        self,
        state: InvestigationState,
        question: str,
        trigger: str,
        error_message: str,
        model_id: str,
        provider: str,
        temperature: float,
    ) -> Finding:
        """Create a minimal Finding for a failed investigation."""
        return self.compose(
            state=state,
            question=question,
            trigger=trigger,
            final_response_content=(
                f"Investigation could not be completed due to an error: {error_message}"
            ),
            model_id=model_id,
            provider=provider,
            temperature=temperature,
            hit_limit=False,
            error=error_message,
        )


# ---------------------------------------------------------------------------
# FindingDraft & legacy heading parsers
# ---------------------------------------------------------------------------


def _parse_finding_draft(content: str) -> FindingDraft | None:
    """
    Try to parse model output as a FindingDraft JSON object.

    Handles: pure JSON, JSON inside markdown code fences, and JSON embedded in prose.
    Returns None if parsing fails completely. Never raises.
    """
    content = content.strip()
    if not content:
        return None

    # 1. Direct JSON parse
    try:
        return FindingDraft.model_validate_json(content)
    except Exception:
        pass

    # 2. Extract from markdown code fence
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL | re.IGNORECASE)
    if fence_match:
        try:
            return FindingDraft.model_validate_json(fence_match.group(1).strip())
        except Exception:
            pass

    # 3. Extract outermost { ... } block from surrounding prose
    start = content.find("{")
    end = content.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return FindingDraft.model_validate_json(content[start : end + 1])
        except Exception:
            pass

    return None


def _has_conclusion_heading(content: str) -> bool:
    """Return True if content contains an explicit legacy CONCLUSION heading."""
    return bool(
        re.search(
            r"(?:^|\n)(?:#+\s*|\*\*)?CONCLUSION(?:\*\*)?[:\s]*",
            content.strip(),
            re.IGNORECASE,
        )
    )


def _parse_conclusion(
    content: str,
) -> tuple[str, str, list[str]]:
    """
    Extract CONCLUSION, INTERPRETATION, and LIMITATIONS sections from the
    model's final response.

    Falls back gracefully if the model did not follow the structured format.
    """
    content = content.strip()

    conclusion = ""
    interpretation = ""
    limitations: list[str] = []

    conclusion_match = re.search(
        r"(?:^|\n)(?:#+\s*|\*\*)?CONCLUSION(?:\*\*)?[:\s]*\n*(.+?)(?=(?:\n(?:#+\s*|\*\*)?INTERPRETATION)|(?:\n(?:#+\s*|\*\*)?LIMITATIONS)|\Z)",
        content,
        re.IGNORECASE | re.DOTALL,
    )
    interp_match = re.search(
        r"(?:^|\n)(?:#+\s*|\*\*)?INTERPRETATION(?:\*\*)?[:\s]*\n*(.+?)(?=(?:\n(?:#+\s*|\*\*)?LIMITATIONS)|\Z)",
        content,
        re.IGNORECASE | re.DOTALL,
    )
    limits_match = re.search(
        r"(?:^|\n)(?:#+\s*|\*\*)?LIMITATIONS(?:\*\*)?[:\s]*\n*(.+?)\Z",
        content,
        re.IGNORECASE | re.DOTALL,
    )

    if conclusion_match:
        conclusion = conclusion_match.group(1).strip()
    if interp_match:
        interpretation = interp_match.group(1).strip()
    if limits_match:
        raw_limits = limits_match.group(1).strip()
        for line in raw_limits.splitlines():
            cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
            if cleaned:
                limitations.append(cleaned)

    if not conclusion:
        conclusion = content
        caveat_keywords = ["note that", "however", "caveat", "limitation", "important to note"]
        for sentence in re.split(r"[.!?]", content):
            if any(k in sentence.lower() for k in caveat_keywords):
                limitations.append(sentence.strip())

    return conclusion, interpretation, limitations


# ---------------------------------------------------------------------------
# NumericalClaim provenance verification
# ---------------------------------------------------------------------------

_NUMBER_RE = re.compile(
    r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?%?"
)
_BRACKET_INDEX_RE = re.compile(r"\[(\d+)\]")
_NAMED_LIST_KEYS = ("group", "column", "value", "col_a", "row_val")


def _verify_and_collect_claims(
    prose_text: str,
    declared_claims: list[NumericalClaim],
    successful_records: list[ToolCallRecord],
    record_by_id: dict[str, ToolCallRecord],
) -> tuple[list[NumericalClaim], list[str], list[str]]:
    """
    Validate structured ``NumericalClaim`` objects against deterministic
    ``result_data`` and cross-check prose numbers.

    - When ``declared_claims`` is non-empty, each claim must match an existing
      ``source_call_id``, a resolvable numeric ``result_path``, and its stored
      numeric value within tolerance. Prose numbers not covered by a verified
      claim are flagged as unverified (strict provenance mode).
    - When ``declared_claims`` is empty (legacy text or draft omitting claims),
      prose numbers are matched against structured numeric leaves in
      ``result_data`` (with ``result_summary`` fallback only for records that
      carry no ``result_data``) and matching leaves are emitted as verified
      ``NumericalClaim`` records.
    """
    verified_claims: list[NumericalClaim] = []
    unverified: list[str] = []
    notes: list[str] = []
    seen_claim_keys: set[tuple[str, str, float, str]] = set()

    if declared_claims:
        rejected_values: list[float] = []
        for claim in declared_claims:
            error_reason = _validate_single_claim(claim, record_by_id)
            if error_reason is not None:
                label = f"{claim.metric_name}={claim.value:g} ({error_reason})"
                if label not in unverified:
                    unverified.append(label)
                if math.isfinite(claim.value):
                    rejected_values.append(claim.value)
                continue
            key = (
                claim.source_call_id,
                _normalize_path(claim.result_path),
                claim.value,
                (claim.unit or "").strip().lower(),
            )
            if key not in seen_claim_keys:
                seen_claim_keys.add(key)
                verified_claims.append(claim)

        # Ensure conclusion/interpretation don't sneak in undeclared numbers
        undeclared = _find_unmatched_tokens(
            prose_text,
            [(c.value, _resolve_is_int(record_by_id, c)) for c in verified_claims]
            + [(bad_val, False) for bad_val in rejected_values],
        )
        for token in undeclared:
            if token not in unverified:
                unverified.append(token)
        if unverified:
            notes.append(
                "Potential unverified numerical claim(s) failed provenance verification: "
                f"{', '.join(unverified)}."
            )
        return verified_claims, unverified, notes

    # Legacy / undeclared mode: match prose numbers against structured result_data leaves
    leaves: list[tuple[str, str, str, int | float]] = []  # (call_id, path, metric_name, value)
    summary_only_values: list[int | float] = []
    for record in successful_records:
        if record.result_data:
            leaves.extend(_extract_numeric_leaves(record.result_data, record.call_id))
        elif record.result_summary:
            for token in _NUMBER_RE.findall(record.result_summary):
                val = _number_value(token)
                if val is not None:
                    summary_only_values.append(val)

    for token in _NUMBER_RE.findall(prose_text):
        value = _number_value(token)
        if value is None:
            continue
        unit = "%" if token.endswith("%") else None
        raw_decimals = _token_decimal_places(token)
        matched_leaf = next(
            (
                leaf
                for leaf in leaves
                if _numeric_match(
                    claimed=value,
                    resolved=leaf[3],
                    unit=unit,
                    metric_key=leaf[2],
                    claimed_decimals=raw_decimals,
                )
            ),
            None,
        )
        if matched_leaf is not None:
            call_id, path, metric_name, leaf_val = matched_leaf
            key = (call_id, path, float(leaf_val), unit or "")
            if key not in seen_claim_keys:
                seen_claim_keys.add(key)
                verified_claims.append(
                    NumericalClaim(
                        metric_name=metric_name,
                        value=float(leaf_val),
                        unit=unit,
                        source_call_id=call_id,
                        result_path=path,
                    )
                )
            continue
        if any(
            _numeric_match(
                claimed=value,
                resolved=sv,
                unit=unit,
                metric_key="",
                claimed_decimals=raw_decimals,
            )
            for sv in summary_only_values
        ):
            continue
        if token not in unverified:
            unverified.append(token)

    if unverified:
        notes.append(
            "Potential unverified numerical claim(s) were not found in this "
            f"investigation's tool results: {', '.join(unverified)}."
        )
    return verified_claims, unverified, notes


def _resolve_is_int(record_by_id: dict[str, ToolCallRecord], claim: NumericalClaim) -> bool:
    record = record_by_id.get(claim.source_call_id)
    if record is None:
        return False
    found, resolved = _resolve_result_path(record.result_data, claim.result_path)
    return found and isinstance(resolved, int) and not isinstance(resolved, bool)


def _validate_single_claim(
    claim: NumericalClaim,
    record_by_id: dict[str, ToolCallRecord],
) -> str | None:
    """Return an error reason if *claim* fails provenance checks, else None."""
    if not math.isfinite(claim.value):
        return "non-finite value"
    record = record_by_id.get(claim.source_call_id)
    if record is None:
        return f"unknown source_call_id '{claim.source_call_id}'"
    found, resolved = _resolve_result_path(record.result_data, claim.result_path)
    if not found:
        return f"result_path '{claim.result_path}' not found"
    if isinstance(resolved, bool) or not isinstance(resolved, (int, float)):
        return f"result_path '{claim.result_path}' is not numeric"
    resolved_float = float(resolved)
    if not math.isfinite(resolved_float):
        return f"result_path '{claim.result_path}' is non-finite"
    metric_key = _normalize_path(claim.result_path).rsplit(".", 1)[-1]
    if not _numeric_match(
        claimed=claim.value,
        resolved=resolved,
        unit=claim.unit,
        metric_key=metric_key,
    ):
        return f"value mismatch at '{claim.result_path}': expected {resolved_float:g}"
    return None


def _normalize_path(path: str) -> str:
    """Normalize optional leading '$.' and bracket indices into dot notation."""
    cleaned = path.strip()
    if cleaned.startswith("$."):
        cleaned = cleaned[2:]
    elif cleaned == "$":
        cleaned = ""
    cleaned = _BRACKET_INDEX_RE.sub(r".\1", cleaned)
    return cleaned.strip(".")


def _resolve_result_path(data: Any, path: str) -> tuple[bool, Any]:
    """
    Resolve a dot-separated path (e.g. ``groups.East.mean`` or ``groups.0.mean``)
    against a tool's structured ``result_data``.
    """
    normalized = _normalize_path(path)
    if not normalized:
        return False, None

    current: Any = data
    for segment in normalized.split("."):
        if isinstance(current, dict):
            if segment not in current:
                return False, None
            current = current[segment]
        elif isinstance(current, list):
            if segment.isdigit():
                idx = int(segment)
                if 0 <= idx < len(current):
                    current = current[idx]
                    continue
                return False, None
            matched_item = _match_named_list_item(current, segment)
            if matched_item is None:
                return False, None
            current = matched_item
        else:
            return False, None
    return True, current


def _match_named_list_item(items: list[Any], segment: str) -> dict[str, Any] | None:
    """Match a list element dict by common identifier keys (e.g. group/column/value)."""
    for item in items:
        if not isinstance(item, dict):
            continue
        for key in _NAMED_LIST_KEYS:
            if key in item and str(item[key]) == segment:
                return item
    return None


def _extract_numeric_leaves(
    node: Any,
    call_id: str,
    path_parts: tuple[str, ...] = (),
) -> list[tuple[str, str, str, int | float]]:
    """
    Walk *node* and yield ``(call_id, result_path, metric_name, numeric_value)``
    for every finite non-boolean numeric leaf (preserving ``int`` vs ``float``).
    """
    leaves: list[tuple[str, str, str, int | float]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            leaves.extend(_extract_numeric_leaves(value, call_id, (*path_parts, str(key))))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            segment = str(idx)
            if isinstance(item, dict):
                for key in _NAMED_LIST_KEYS:
                    if key in item and item[key] is not None and "." not in str(item[key]):
                        segment = str(item[key])
                        break
            leaves.extend(_extract_numeric_leaves(item, call_id, (*path_parts, segment)))
    elif not isinstance(node, bool) and isinstance(node, (int, float)) and math.isfinite(float(node)) and path_parts:
        path = ".".join(path_parts)
        metric_name = path_parts[-1]
        leaves.append((call_id, path, metric_name, node))
    return leaves


def _find_unmatched_tokens(
    text: str,
    references: list[tuple[float, bool]],
) -> list[str]:
    """
    Return number tokens from *text* not matching any already-scaled verified
    reference ``(value, is_int)`` tuple. No percentage/ratio rescaling is
    applied here because declared claim values are already in claim units.
    """
    unmatched: list[str] = []
    for token in _NUMBER_RE.findall(text):
        value = _number_value(token)
        if value is None:
            continue
        raw_decimals = _token_decimal_places(token)
        matched = any(
            _candidate_matches(value, ref_val, is_int=ref_is_int, claimed_decimals=raw_decimals)
            for ref_val, ref_is_int in references
        )
        if not matched and token not in unmatched:
            unmatched.append(token)
    return unmatched


def _is_percent_key(key: str) -> bool:
    lowered = key.lower()
    return "pct" in lowered or "percent" in lowered


def _numeric_match(
    claimed: float,
    resolved: int | float,
    *,
    unit: str | None = None,
    metric_key: str = "",
    claimed_decimals: int | None = None,
) -> bool:
    """
    Compare *claimed* against *resolved* with source-aware support for:
    - Exact counts/integers (no rounding relaxation when ``resolved`` is ``int``)
    - Decimal-place-aware rounding for float metrics (never rounds ``0.x`` to ``0``)
    - Unit-aware percentage ↔ ratio scaling (skipping double-scaling ``*_pct`` keys)
    """
    is_int = isinstance(resolved, int) and not isinstance(resolved, bool)
    resolved_float = float(resolved)
    if _candidate_matches(claimed, resolved_float, is_int=is_int, claimed_decimals=claimed_decimals):
        return True

    norm_unit = (unit or "").strip().lower()
    key_is_pct = _is_percent_key(metric_key)
    # Ratio (0..1 or growth factor) reported as percentage, unless key is already *_pct
    if norm_unit in _PERCENT_UNITS and not key_is_pct and not is_int and _candidate_matches(
        claimed,
        resolved_float * 100.0,
        is_int=False,
        claimed_decimals=claimed_decimals,
    ):
        return True
    # Already-scaled percentage (*_pct) reported as ratio/proportion
    return (
        norm_unit in _RATIO_UNITS
        and key_is_pct
        and _candidate_matches(
            claimed,
            resolved_float / 100.0,
            is_int=False,
            claimed_decimals=claimed_decimals,
        )
    )


def _candidate_matches(
    claimed: float,
    target: float,
    *,
    is_int: bool,
    claimed_decimals: int | None = None,
) -> bool:
    if _values_close(claimed, target):
        return True
    if is_int:
        return False
    decimals = claimed_decimals if claimed_decimals is not None else _float_decimal_places(claimed)
    if decimals is None:
        return False
    if decimals == 0:
        # Avoid misleading rounding like 0.4 -> 0 or p=0.04 -> 0
        if abs(target) < 1.0:
            return False
        return abs(target - claimed) <= 0.5 + 1e-9
    return abs(target - claimed) <= 0.5 * (10.0 ** (-decimals)) + 1e-9


def _float_decimal_places(value: float) -> int | None:
    if not math.isfinite(value):
        return None
    # JSON integers become Python floats (e.g. 12 -> 12.0), so treat whole floats as 0 dp.
    if value.is_integer():
        return 0
    try:
        dec = Decimal(str(value))
    except InvalidOperation:
        return None
    exp = dec.as_tuple().exponent
    if not isinstance(exp, int):
        return None
    return max(-exp, 0)


def _token_decimal_places(token: str) -> int | None:
    cleaned = token.rstrip("%").replace(",", "")
    if "e" in cleaned.lower():
        val = _number_value(token)
        return _float_decimal_places(val) if val is not None else None
    if "." in cleaned:
        return len(cleaned.split(".", 1)[1])
    return 0


def _values_close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=_REL_TOL, abs_tol=_ABS_TOL)


def _number_value(token: str) -> float | None:
    try:
        return float(token.rstrip("%").replace(",", ""))
    except ValueError:
        return None
