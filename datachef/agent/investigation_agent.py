"""
InvestigationAgent — the core AI orchestration loop.

Manages the bounded iterative investigation state machine:
  IDLE → PLANNING → AWAITING_RESPONSE → VALIDATING → EXECUTING
       → EVALUATING → [loop or COMPOSING] → DONE

Exposes two entry points:
  • investigate(user_message) → Finding   (conversational mode)
  • discover() → list[Finding]            (autonomous discovery mode)
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import polars as pl

from datachef import config
from datachef.agent.finding_composer import (
    FindingComposer,
    _has_conclusion_heading,
    _parse_finding_draft,
)
from datachef.agent.prompt_builder import PromptBuilder
from datachef.agent.tool_call_parser import ToolCallParseError, ToolCallParser
from datachef.analytics.chart_builder import ChartBuilder
from datachef.analytics.discovery_engine import DiscoveryEngine
from datachef.context.models import (
    CandidateFinding,
    Finding,
    FindingDraft,
    InvestigationState,
    ToolCallRecord,
)
from datachef.context.sanitizer import (
    sanitize_error_message,
    sanitize_tool_arguments,
    sanitize_tool_result,
    sanitize_tool_result_data,
    wrap_untrusted_json,
)
from datachef.context.token_budget import truncate_to_tokens
from datachef.providers.base import (
    BaseProvider,
    CreditExhaustedError,
    ProviderError,
)
from datachef.tools.registry import ToolRegistry, ToolValidator


class InvestigationAgent:
    """
    Orchestrates iterative AI investigations over a loaded dataset.

    One agent instance is created per session and reused across multiple
    investigate() calls (each call gets its own InvestigationState).
    """

    def __init__(
        self,
        provider: BaseProvider,
        registry: ToolRegistry,
        prompt_builder: PromptBuilder,
        df: pl.DataFrame,
        state: InvestigationState,
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._prompt_builder = prompt_builder
        self._df = df
        self._state = state
        self._parser = ToolCallParser()
        self._composer = FindingComposer()
        self._chart_builder = ChartBuilder()
        self._discovery_engine = DiscoveryEngine()

    # ------------------------------------------------------------------
    # Entry point: conversational investigation
    # ------------------------------------------------------------------

    def investigate(
        self,
        user_message: str,
        on_step: Any | None = None,
    ) -> Finding:
        """
        Investigate a single user question.

        Runs the bounded loop and returns a structured Finding.
        Thread-safety: each call creates a local sub-state snapshot.
        """
        # Validate tool validator with current column names and privacy policy
        validator = ToolValidator(
            self._registry,
            list(self._prompt_builder.aliases.reverse),
            privacy_config=self._prompt_builder.privacy_config,
        )
        messages = self._prompt_builder.conversation_messages(self._state)

        return self._run_loop(
            question=user_message,
            trigger="conversational",
            messages=messages,
            validator=validator,
            on_step=on_step,
        )

    # ------------------------------------------------------------------
    # Entry point: autonomous discovery
    # ------------------------------------------------------------------

    def discover(
        self,
        on_step: Any | None = None,
        *,
        indices: list[int] | None = None,
        max_candidates: int | None = None,
        on_candidate: Callable[[int, int, CandidateFinding], None] | None = None,
        on_finding: Callable[[Finding], None] | None = None,
    ) -> list[Finding]:
        """
        Run autonomous discovery mode.

        1. Generate candidates via DiscoveryEngine (deterministic, no API).
        2. Ask the model to prioritize candidates unless the user chose them explicitly.
        3. Investigate each selected candidate via the standard loop.
        """
        if self._state.dataset_profile is None:
            return []

        candidates = self._discovery_engine.run(self._state.dataset_profile, df=self._df)
        if not candidates:
            return []

        limit = config.MAX_DISCOVERY_CANDIDATES
        if max_candidates is not None:
            limit = min(limit, max_candidates)
        if indices is None:
            selected = self._prioritize_candidates(candidates)
        else:
            unique = list(dict.fromkeys(indices))
            if any(i < 0 or i >= len(candidates) for i in unique):
                raise ValueError("Invalid discovery selection. Refresh the candidate list.")
            if len(unique) > limit:
                raise ValueError(f"Select at most {limit} candidates.")
            selected = [candidates[i] for i in unique]
        selected = selected[:limit]
        findings: list[Finding] = []
        for position, candidate in enumerate(selected, 1):
            if on_candidate:
                on_candidate(position, len(selected), candidate)
            finding = self._investigate_candidate(candidate, on_step=on_step)
            findings.append(finding)
            if on_finding:
                on_finding(finding)

        return findings

    # ------------------------------------------------------------------
    # Internal: investigation loop
    # ------------------------------------------------------------------

    def _run_loop(
        self,
        question: str,
        trigger: str,
        messages: list[dict[str, Any]],
        validator: ToolValidator,
        suggested_tools: list[str] | None = None,
        on_step: Any | None = None,
        *,
        prompt_question: str | None = None,
        is_untrusted_question: bool = False,
    ) -> Finding:
        """
        Core bounded investigation loop.
        Returns a Finding regardless of outcome (including errors / limit hits).
        """
        # Create a fresh sub-state for this investigation
        sub_state = InvestigationState(
            session_id=self._state.session_id,
            dataset_profile=self._state.dataset_profile,
        )

        tool_schemas = self._registry.get_schemas()
        start_time = time.perf_counter()
        hit_limit = False
        limit_reason: str | None = None
        draft_retry_used = False
        retry_error_instruction: str | None = None

        while True:
            # --- Check limits ---
            elapsed = time.perf_counter() - start_time
            if elapsed >= config.MAX_WALL_SECONDS:
                return self._finish_without_model(
                    sub_state, question, trigger, "timeout", on_step
                )
            if config.MAX_TURNS <= 0:
                return self._finish_without_model(
                    sub_state, question, trigger, "max_turns", on_step
                )

            if sub_state.tool_call_count >= config.MAX_TOOL_CALLS:
                hit_limit, limit_reason = True, "max_tool_calls"
            elif sub_state.turn_count >= config.MAX_TURNS - 1:
                hit_limit, limit_reason = True, "max_turns"

            is_final = hit_limit or draft_retry_used

            # --- Build turn message ---
            turn_msg = self._prompt_builder.build_turn_message(
                question=prompt_question if prompt_question is not None else question,
                state=sub_state,
                is_final_turn=is_final,
                is_untrusted_question=is_untrusted_question,
            )
            if retry_error_instruction:
                turn_msg = f"{retry_error_instruction}\n\n{turn_msg}"
                retry_error_instruction = None
            if suggested_tools and sub_state.turn_count == 0:
                valid_suggestions = [
                    t for t in suggested_tools if isinstance(t, str) and self._registry.has_tool(t)
                ]
                if valid_suggestions:
                    turn_msg += (
                        f"\n\nSuggested starting tools: {', '.join(valid_suggestions)}"
                    )

            messages_copy = list(messages)  # don't mutate shared list
            messages_copy.append({"role": "user", "content": turn_msg})

            if on_step:
                on_step("planning", {"turn": sub_state.turn_count + 1, "question": question})

            # --- API call ---
            tool_choice = "none" if is_final else "auto"
            response_format = (
                {"type": "json_object", "schema": FindingDraft.model_json_schema()}
                if is_final
                else None
            )
            try:
                response = self._provider.chat_completion(
                    messages=messages_copy,
                    tools=tool_schemas if not is_final else [],
                    tool_choice=tool_choice,
                    temperature=config.TEMPERATURE,
                    max_tokens=config.MAX_RESPONSE_TOKENS,
                    response_format=response_format,
                )
            except CreditExhaustedError as exc:
                finding = self._composer.compose_error_finding(
                    state=sub_state,
                    question=question,
                    trigger=trigger,
                    error_message=str(exc),
                    model_id=self._provider.model_id(),
                    provider=self._provider.provider_name(),
                    temperature=config.TEMPERATURE,
                )
                return self._remember_finding(finding, question, trigger)
            except ProviderError as exc:
                finding = self._composer.compose_error_finding(
                    state=sub_state,
                    question=question,
                    trigger=trigger,
                    error_message=f"Inference API error: {exc}",
                    model_id=self._provider.model_id(),
                    provider=self._provider.provider_name(),
                    temperature=config.TEMPERATURE,
                )
                return self._remember_finding(finding, question, trigger)

            sub_state.turn_count += 1

            if time.perf_counter() - start_time >= config.MAX_WALL_SECONDS:
                content = response.content or ""
                if response.tool_calls or not content.strip():
                    return self._finish_without_model(
                        sub_state, question, trigger, "timeout", on_step
                    )
                hit_limit, limit_reason = True, "timeout"

            if response.finish_reason == "content_filter":
                finding = self._composer.compose_error_finding(
                    state=sub_state,
                    question=question,
                    trigger=trigger,
                    error_message="The inference provider filtered the response.",
                    model_id=self._provider.model_id(),
                    provider=self._provider.provider_name(),
                    temperature=config.TEMPERATURE,
                )
                return self._remember_finding(finding, question, trigger)

            # --- Parse response ---
            try:
                tool_calls = self._parser.parse(response)
            except ToolCallParseError as exc:
                safe_parse_error = sanitize_error_message(str(exc), max_length=500)
                messages.append({"role": "assistant", "content": response.content or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": wrap_untrusted_json(
                            {"status": "parse_error", "error": safe_parse_error},
                            label="TOOL PARSE ERROR",
                        ),
                    }
                )
                continue

            # Text conclusion (no tool calls)
            if not tool_calls or is_final:
                content = response.content or ""

                draft = _parse_finding_draft(content)
                is_legacy_text = _has_conclusion_heading(content)
                if (
                    draft is None
                    and not is_legacy_text
                    and not draft_retry_used
                    and sub_state.turn_count < config.MAX_TURNS
                    and response.finish_reason != "length"
                ):
                    draft_retry_used = True
                    schema_str = json.dumps(FindingDraft.model_json_schema(), indent=2)
                    messages.append({"role": "assistant", "content": content})
                    retry_error_instruction = (
                        "Your response could not be parsed as a valid FindingDraft JSON object. "
                        f"Please return ONLY a valid JSON object matching this schema:\n{schema_str}"
                    )
                    continue

                if on_step:
                    on_step("composing", {"turn": sub_state.turn_count})
                if response.finish_reason == "length":
                    content += (
                        "\n\nLIMITATIONS:\n- The provider truncated the final response "
                        "because its response-token limit was reached."
                    )
                if not content.strip():
                    content = _forced_conclusion(sub_state, limit_reason or "empty_response")
                finding = self._composer.compose(
                    aliases=self._prompt_builder.aliases,
                    state=sub_state,
                    question=question,
                    trigger=trigger,
                    final_response_content=content,
                    model_id=self._provider.model_id(),
                    provider=self._provider.provider_name(),
                    temperature=config.TEMPERATURE,
                    hit_limit=hit_limit,
                    limit_reason=limit_reason,
                )
                # Append to shared state
                return self._remember_finding(finding, question, trigger)

            # --- Process tool calls ---
            privacy = self._prompt_builder.privacy_config
            assistant_tool_calls: list[dict[str, Any]] = [
                {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {
                        "name": tc.tool_name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=True),
                    },
                }
                for tc in tool_calls
            ]
            messages.append({
                "role": "assistant",
                "content": response.content,
                "tool_calls": assistant_tool_calls,
            })
            for idx, tc in enumerate(tool_calls):
                if sub_state.tool_call_count >= config.MAX_TOOL_CALLS:
                    error_msg = (
                        "Tool call skipped because the investigation tool-call limit was reached."
                    )
                    assistant_tool_calls[idx]["function"]["arguments"] = json.dumps(
                        sanitize_tool_arguments(tc.arguments, privacy=privacy),
                        ensure_ascii=True,
                    )
                    sub_state.add_tool_record(
                        ToolCallRecord(
                            call_id=tc.call_id,
                            turn_index=sub_state.turn_count,
                            tool_name=tc.tool_name,
                            arguments=tc.arguments,
                            result_summary=error_msg,
                            validation_passed=False,
                            execution_succeeded=False,
                            error_message=error_msg,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.call_id,
                            "content": wrap_untrusted_json(
                                {
                                    "status": "limit_error",
                                    "call_id": tc.call_id,
                                    "message": error_msg,
                                },
                                label="TOOL VALIDATION ERROR",
                            ),
                        }
                    )
                    continue

                if on_step:
                    on_step("validating", {"tool": tc.tool_name, "arguments": tc.arguments})
                validation_error = validator.validate_and_format_error(tc.tool_name, tc.arguments)
                if validation_error:
                    safe_validation_error = sanitize_error_message(validation_error, max_length=1_500)
                    assistant_tool_calls[idx]["function"]["arguments"] = json.dumps(
                        sanitize_tool_arguments(tc.arguments, privacy=privacy),
                        ensure_ascii=True,
                    )
                    record = ToolCallRecord(
                        call_id=tc.call_id,
                        turn_index=sub_state.turn_count,
                        tool_name=tc.tool_name,
                        arguments=tc.arguments,
                        result_summary=safe_validation_error,
                        validation_passed=False,
                        execution_succeeded=False,
                        error_message=safe_validation_error,
                    )
                    sub_state.add_tool_record(record)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.call_id,
                        "content": wrap_untrusted_json(
                            {
                                "status": "validation_error",
                                "call_id": tc.call_id,
                                "message": safe_validation_error,
                            },
                            label="TOOL VALIDATION ERROR",
                        ),
                    })
                    continue

                local_args = self._prompt_builder.aliases.resolve(tc.arguments)
                if on_step:
                    on_step("executing", {"tool": tc.tool_name, "arguments": tc.arguments})
                result_dict, exec_ms = self._registry.dispatch(
                    tc.tool_name, local_args, self._df
                )
                sanitized_result = sanitize_tool_result_data(
                    tc.tool_name,
                    self._prompt_builder.aliases.result(tc.tool_name, result_dict),
                    privacy=privacy,
                )
                full_summary = json.dumps(
                    sanitized_result, indent=2, ensure_ascii=True, default=str
                )
                result_summary, result_truncated = truncate_to_tokens(
                    full_summary,
                    max_tokens=max(config.MAX_RESULT_TOKENS, 1),
                    suffix="\n... [result truncated to fit token budget]",
                )
                execution_succeeded = not isinstance(result_dict.get("error"), str)

                if on_step:
                    on_step("evaluating", {"tool": tc.tool_name, "summary": result_summary, "exec_ms": exec_ms})

                chart_json = None
                if execution_succeeded:
                    chart_json = self._try_build_chart(tc.tool_name, local_args, result_dict)

                record = ToolCallRecord(
                    call_id=tc.call_id,
                    turn_index=sub_state.turn_count,
                    tool_name=tc.tool_name,
                    arguments=local_args,
                    result_summary=result_summary,
                    result_data=result_dict,
                    chart_json=chart_json,
                    execution_time_ms=exec_ms,
                    validation_passed=True,
                    execution_succeeded=execution_succeeded,
                    result_truncated=result_truncated,
                    error_message=None if execution_succeeded else result_dict["error"],
                )
                sub_state.add_tool_record(record)
                tool_msg_payload = {
                    "call_id": tc.call_id,
                    "tool_name": sanitize_tool_result(str(tc.tool_name), max_length=128),
                    "truncated": result_truncated,
                    "result": result_summary if result_truncated else sanitized_result,
                }
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.call_id,
                    "content": wrap_untrusted_json(tool_msg_payload, label="TOOL RESULT"),
                })

    def _finish_without_model(
        self,
        sub_state: InvestigationState,
        question: str,
        trigger: str,
        reason: str,
        on_step: Any | None,
    ) -> Finding:
        """Compose a safe local conclusion when no model round-trip remains."""
        if on_step:
            on_step("composing", {"turn": sub_state.turn_count})
        finding = self._composer.compose(
            state=sub_state,
            question=question,
            trigger=trigger,
            final_response_content=_forced_conclusion(sub_state, reason),
            model_id=self._provider.model_id(),
            provider=self._provider.provider_name(),
            temperature=config.TEMPERATURE,
            hit_limit=True,
            limit_reason=reason,
        )
        return self._remember_finding(finding, question, trigger)

    def _remember_finding(
        self, finding: Finding, question: str, trigger: str
    ) -> Finding:
        """Store a completed finding without polluting chat history from discovery."""
        self._state.findings.append(finding)
        if trigger == "conversational":
            policy = self._prompt_builder.privacy_config.model_dump()
            if self._state.history_privacy is not None and self._state.history_privacy != policy:
                self._state.conversation_history.clear()
            self._state.history_privacy = policy
            self._state.add_message("user", question)
            self._state.add_message("assistant", finding.conclusion)
        return finding

    # ------------------------------------------------------------------
    # Discovery helpers
    # ------------------------------------------------------------------

    def _prioritize_candidates(
        self, candidates: list[CandidateFinding]
    ) -> list[CandidateFinding]:
        """Ask the model to select and order the top candidates."""
        max_n = config.MAX_DISCOVERY_CANDIDATES
        if not candidates:
            return []

        prio_msg = self._prompt_builder.build_discovery_prioritization_message(
            candidates, max_n
        )
        messages = self._prompt_builder.build_initial_messages(discovery_mode=True)
        messages.append({"role": "user", "content": prio_msg})

        try:
            response = self._provider.chat_completion(
                messages=messages,
                tools=[],
                tool_choice="none",
                temperature=0.1,  # Very low temp for deterministic ordering
                max_tokens=128,
            )
            content = response.content or ""
            indices = self._parser.extract_json_array(content)
            if indices:
                selected = []
                for idx in indices[:max_n]:
                    if 0 <= idx < len(candidates):
                        selected.append(candidates[idx])
                if selected:
                    return selected
        except Exception:
            pass

        # Fallback: use top N by heuristic score
        return candidates[:max_n]

    def _investigate_candidate(
        self, candidate: CandidateFinding, on_step: Any | None = None
    ) -> Finding:
        """Run the standard investigation loop for a single discovery candidate."""
        validator = ToolValidator(
            self._registry,
            list(self._prompt_builder.aliases.reverse),
            privacy_config=self._prompt_builder.privacy_config,
        )
        messages = self._prompt_builder.build_initial_messages(discovery_mode=False)
        display_question = self._prompt_builder.build_discovery_candidate_payload(candidate)[
            "description"
        ]
        prompt_question = self._prompt_builder.build_discovery_candidate_question(candidate)
        return self._run_loop(
            question=display_question,
            trigger="discovery",
            messages=messages,
            validator=validator,
            suggested_tools=candidate.suggested_tools,
            on_step=on_step,
            prompt_question=prompt_question,
            is_untrusted_question=True,
        )

    # ------------------------------------------------------------------
    # Chart building
    # ------------------------------------------------------------------

    def _try_build_chart(
        self, tool_name: str, arguments: dict, result: dict
    ) -> str | None:
        """Attempt to build a chart for the tool result. Returns JSON or None."""
        try:
            if tool_name == "get_column_stats":
                columns = arguments.get("columns", [])
                if isinstance(columns, str):
                    columns = [columns]
                numeric_col = next(
                    (
                        col
                        for col in columns
                        if col in self._df.columns and self._df[col].dtype.is_numeric()
                    ),
                    None,
                )
                if numeric_col is not None:
                    return self._chart_builder.histogram(self._df, column=numeric_col)
            if tool_name == "detect_outliers":
                column = arguments.get("column")
                if column and column in self._df.columns and self._df[column].dtype.is_numeric():
                    return self._chart_builder.box_plot(self._df, value_col=column)
            if tool_name == "get_top_correlations":
                pairs = result.get("pairs") or []
                if pairs:
                    top_pair = pairs[0]
                    col_a = top_pair.get("col_a")
                    col_b = top_pair.get("col_b")
                    if (
                        col_a in self._df.columns
                        and col_b in self._df.columns
                        and self._df[col_a].dtype.is_numeric()
                        and self._df[col_b].dtype.is_numeric()
                    ):
                        return self._chart_builder.scatter(
                            self._df, x_col=col_a, y_col=col_b
                        )
            if tool_name == "compare_groups" and "group_stats" in result:
                return self._chart_builder.bar_group_means(
                    result["group_stats"],
                    arguments.get("numeric_col", "value"),
                    arguments.get("group_col", "group"),
                )
            if tool_name == "get_group_distribution" and "groups" in result:
                return self._chart_builder.bar_group_means(
                    result["groups"],
                    arguments.get("numeric_col", "value"),
                    arguments.get("group_col", "group"),
                )
            if tool_name == "analyze_trend" and "chart_data" in result:
                return self._chart_builder.line_trend(
                    result["chart_data"],
                    result.get("value_col", "value"),
                    result.get("time_col", "time"),
                )
            if tool_name == "get_missing_summary":
                return self._chart_builder.missing_bar(result)
            if tool_name == "get_correlation" and "matrix" in result:
                return self._chart_builder.correlation_heatmap(result["matrix"])
        except Exception:
            pass
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _forced_conclusion(state: InvestigationState, reason: str) -> str:
    if state.tool_call_log:
        conclusion = "The investigation stopped at its configured limit; review the computed evidence below."
    else:
        conclusion = "The investigation stopped before deterministic evidence could be collected."
    return (
        f"CONCLUSION: {conclusion}\n\n"
        "INTERPRETATION: No additional model interpretation was generated.\n\n"
        f"LIMITATIONS:\n- Investigation ended because of: {reason}."
    )
