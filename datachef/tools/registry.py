"""
ToolRegistry and ToolValidator — the interface between the AI reasoning layer
and the Analytical Execution Layer.

The model can only invoke tools present in this registry. All tool calls are
validated before any analytical function is executed.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import polars as pl

from datachef.context.sanitizer import (
    TOOL_FAILURE,
    PromptPrivacyConfig,
    sanitize_column_name,
    sanitize_tool_result,
)
from datachef.tools.definitions import TOOL_DEFINITIONS


class ValidationError(Exception):
    """Raised when a tool call fails validation."""


class ToolRegistry:
    """
    Central registry that loads tool definitions at startup and routes
    validated tool calls to the appropriate handler function.
    """

    def __init__(self) -> None:
        self._tools = TOOL_DEFINITIONS

    # ------------------------------------------------------------------
    # Schema access (sent to the model)
    # ------------------------------------------------------------------

    def get_schemas(self) -> list[dict[str, Any]]:
        """Return a defensive copy of tool schemas in OpenAI/HF function-calling format."""
        return copy.deepcopy([defn["schema"] for defn in self._tools.values()])

    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def dispatch(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        df: pl.DataFrame,
    ) -> tuple[dict[str, Any], int]:
        """
        Execute the tool identified by *tool_name* with *arguments* on *df*.

        Returns (result_dict, execution_time_ms).
        Raises ValidationError on invalid input (should be caught before calling).
        """
        defn = self._tools.get(tool_name)
        if defn is None:
            raise ValidationError(f"Unknown tool: '{tool_name}'")

        t0 = time.perf_counter()
        try:
            result = defn["handler"](df, **arguments)
        except Exception:
            # Native exceptions can include raw cells, paths and query plans.
            result = {"error": TOOL_FAILURE}
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return result, elapsed_ms


class ToolValidator:
    """
    Validates a model-generated tool call against the registry schemas
    and the loaded dataset's column list.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        column_names: list[str],
        privacy_config: PromptPrivacyConfig | None = None,
    ) -> None:
        self._registry = registry
        self._column_names = set(column_names)
        self._privacy_config = privacy_config

    def _safe_col_list(self, limit: int = 50) -> list[str]:
        policy = (
            self._privacy_config
            if self._privacy_config is not None
            else PromptPrivacyConfig.from_config()
        )
        sorted_cols = sorted(self._column_names)
        safe = [
            sanitize_column_name(c, max_length=policy.max_column_name_length)
            for c in sorted_cols[:limit]
        ]
        if len(sorted_cols) > limit:
            safe.append(f"... (+{len(sorted_cols) - limit} more)")
        return safe

    def _safe_col(self, name: str) -> str:
        policy = (
            self._privacy_config
            if self._privacy_config is not None
            else PromptPrivacyConfig.from_config()
        )
        return sanitize_column_name(name, max_length=policy.max_column_name_length)

    def validate(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> list[str]:
        """
        Validate *tool_name* and *arguments*.

        Returns a list of error strings. An empty list means the call is valid.
        """
        errors: list[str] = []

        # 1. Tool must exist
        if not self._registry.has_tool(tool_name):
            safe_tool = sanitize_tool_result(str(tool_name), max_length=128)
            errors.append(
                f"Tool '{safe_tool}' does not exist. "
                f"Available tools: {self._registry.tool_names()}"
            )
            return errors  # Stop here — no schema to check against

        # 2. Required parameters must be present
        schema = self._registry._tools[tool_name]["schema"]["function"]
        params_schema = schema.get("parameters", {})
        required = params_schema.get("required", [])
        for req in required:
            if req not in arguments:
                errors.append(f"Required parameter '{req}' is missing.")

        properties = params_schema.get("properties", {})

        # Reject arguments that are not part of the public schema. This keeps
        # model-generated data from reaching handlers through **kwargs.
        unknown = sorted(set(arguments) - set(properties))
        if unknown:
            safe_unknown = [sanitize_tool_result(str(k), max_length=64) for k in unknown[:20]]
            errors.append(f"Unexpected parameter(s): {safe_unknown}.")

        # Validate JSON-schema types and numeric/list bounds before doing any
        # semantic validation such as checking column names.
        for param_name, value in arguments.items():
            prop = properties.get(param_name)
            if prop is not None:
                errors.extend(_validate_schema_value(param_name, value, prop))

        if errors:
            return errors

        # 3. Column name validation for known column-type parameters
        column_params = {
            "column", "numeric_col", "group_col", "value_col", "time_col",
            "x_col", "y_col", "col_a", "col_b", "color_col",
        }
        for param_name, value in arguments.items():
            if param_name in column_params and isinstance(value, str):
                if value and value not in self._column_names:
                    errors.append(
                        f"Column '{self._safe_col(value)}' (parameter '{param_name}') "
                        f"does not exist in the dataset. "
                        f"Valid column names are: {self._safe_col_list()}"
                    )
            elif param_name == "columns" and isinstance(value, list):
                invalid = [self._safe_col(c) for c in value if c not in self._column_names][:20]
                if invalid:
                    errors.append(
                        f"The following column names are invalid: {invalid}. "
                        f"Valid column names are: {self._safe_col_list()}"
                    )

        # 4. Enum validation
        for param_name, value in arguments.items():
            prop = properties.get(param_name, {})
            allowed = prop.get("enum")
            if allowed and value not in allowed:
                safe_val = sanitize_tool_result(str(value), max_length=128)
                errors.append(
                    f"Parameter '{param_name}' must be one of {allowed}, got '{safe_val}'."
                )

        return errors

    def validate_and_format_error(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> str | None:
        """
        Convenience wrapper. Returns a formatted error string if invalid,
        or None if the call is valid.
        """
        errors = self.validate(tool_name, arguments)
        if not errors:
            return None
        error_body = "\n".join(f"  • {e}" for e in errors)
        return (
            f"Tool call rejected. The following validation errors were found:\n"
            f"{error_body}\n\n"
            f"Please correct your tool call and try again."
        )


def _validate_schema_value(name: str, value: Any, schema: dict[str, Any]) -> list[str]:
    """Validate the JSON-schema subset used by DataChef tool definitions."""
    errors: list[str] = []
    expected = schema.get("type")
    type_checks = {
        "string": lambda v: isinstance(v, str),
        "array": lambda v: isinstance(v, list),
        "object": lambda v: isinstance(v, dict),
        "boolean": lambda v: isinstance(v, bool),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    }
    if expected in type_checks and not type_checks[expected](value):
        return [f"Parameter '{name}' must be of type {expected}."]

    if expected in {"integer", "number"}:
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"Parameter '{name}' must be >= {schema['minimum']}.")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"Parameter '{name}' must be <= {schema['maximum']}.")

    if expected == "array":
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if min_items is not None and len(value) < min_items:
            errors.append(f"Parameter '{name}' requires at least {min_items} item(s).")
        if max_items is not None and len(value) > max_items:
            errors.append(f"Parameter '{name}' accepts at most {max_items} item(s).")
        if schema.get("uniqueItems") and len({repr(item) for item in value}) != len(value):
            errors.append(f"Parameter '{name}' must not contain duplicate items.")
        item_schema = schema.get("items")
        if item_schema:
            for index, item in enumerate(value):
                errors.extend(
                    _validate_schema_value(f"{name}[{index}]", item, item_schema)
                )
    return errors
