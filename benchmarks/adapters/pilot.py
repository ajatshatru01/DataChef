"""Instrument one pilot investigation without retaining private reasoning or raw payloads."""

import hashlib
import json
import time
from typing import Any

from datachef.providers.base import ProviderResponse
from datachef.providers.ollama import OllamaProvider
from datachef.tools.registry import ToolRegistry

COMPACT_TOOLS = ("get_column_stats", "compare_groups")


class CompactRegistry(ToolRegistry):
    """Use the same restricted menu in the system prompt, request and dispatcher."""

    def __init__(self) -> None:
        super().__init__()
        self._tools = {name: self._tools[name] for name in COMPACT_TOOLS}


def timings(raw: dict) -> dict:
    def seconds(name: str) -> float | None:
        duration = raw.get(name)
        return duration / 1e9 if isinstance(duration, (int, float)) and duration >= 0 else None

    def rate(name: str) -> float | None:
        elapsed = seconds(name + "_duration")
        count = raw.get(name + "_count")
        return count / elapsed if isinstance(count, int) and elapsed else None

    return dict(
        done_reason=raw.get("done_reason"),
        total_seconds=seconds("total_duration"),
        load_seconds=seconds("load_duration"),
        prompt_seconds=seconds("prompt_eval_duration"),
        generation_seconds=seconds("eval_duration"),
        prompt_tokens_per_second=rate("prompt_eval"),
        generation_tokens_per_second=rate("eval"),
    )


class PilotProvider(OllamaProvider):
    def __init__(self, **settings: Any):
        super().__init__(**settings)
        self.responses: list[dict] = []
        self.inferences: list[dict] = []

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str = "auto",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        prompt = json.dumps([messages, tools, tool_choice, response_format], sort_keys=True)
        entry: dict = {
            "tool_schemas": len(tools),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        }
        self.inferences.append(entry)
        start = time.monotonic()
        try:
            response = super().chat_completion(
                messages, tools, tool_choice, temperature, max_tokens, response_format
            )
        except Exception as exc:
            entry["error_type"] = type(exc).__name__
            raise
        finally:
            entry["seconds"] = time.monotonic() - start
        entry.update(timings(response.raw_response))
        self.responses.append(response.model_dump(mode="json", exclude={"raw_response"}))
        return response

    def final(self) -> str:
        if (
            not self.responses
            or self.responses[-1]["tool_calls"]
            or not self.responses[-1]["content"]
        ):
            raise ValueError("No final provider submission")
        return self.responses[-1]["content"]
