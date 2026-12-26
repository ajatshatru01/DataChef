"""Unit tests for the offline tokenizers-backed token_budget module and eviction."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import polars as pl
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from datachef.analytics.profiler import DatasetProfiler
from datachef.context.context_builder import ContextBuilder
from datachef.context.models import ToolCallRecord
from datachef.context.token_budget import (
    _load_file_tokenizer,
    active_tokenizer_mode,
    count_tokens,
    truncate_to_tokens,
)


def test_offline_token_counting_handles_prose_json_and_hashes() -> None:
    assert count_tokens("") == 0
    assert active_tokenizer_mode("") == "offline-pretokenizer"
    prose_tokens = count_tokens("Average sales in the East region rose by 12.5%.")
    json_tokens = count_tokens('{"mean": 123.45, "std": 6.78, "n": 1000}')
    hash_tokens = count_tokens("abcdefghijklmnopqrstuvwxyz" * 2)
    assert prose_tokens >= 8
    assert json_tokens >= 10
    # Long contiguous identifier is chunked rather than counted as 1 token
    assert hash_tokens >= 8


def test_truncate_to_tokens_respects_budget_and_suffix() -> None:
    text = " ".join(f"word{i}" for i in range(50))
    suffix = " ... [truncated]"
    truncated, was_truncated = truncate_to_tokens(text, max_tokens=15, suffix=suffix)

    assert was_truncated is True
    assert truncated.endswith(suffix)
    assert count_tokens(truncated) <= 15

    unchanged, flag = truncate_to_tokens("short text", max_tokens=50, suffix=suffix)
    assert flag is False
    assert unchanged == "short text"


def test_truncate_to_tokens_zero_budget() -> None:
    result, was_truncated = truncate_to_tokens("hello", max_tokens=0)
    assert result == ""
    assert was_truncated is True


def test_file_tokenizer_loading_from_local_path() -> None:
    work_dir = Path(".pytest-records") / str(uuid.uuid4())
    work_dir.mkdir(parents=True)
    try:
        vocab = {"[UNK]": 0, "alpha": 1, "beta": 2, "gamma": 3}
        tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = Whitespace()
        tok_path = work_dir / "tokenizer.json"
        tok.save(str(tok_path))

        _load_file_tokenizer.cache_clear()
        assert active_tokenizer_mode(str(tok_path)) == "file:tokenizer.json"
        assert count_tokens("alpha beta gamma", tokenizer_path=str(tok_path)) == 3
        truncated, was_truncated = truncate_to_tokens(
            "alpha beta gamma",
            max_tokens=2,
            tokenizer_path=str(tok_path),
        )
        assert was_truncated is True
        assert truncated == "alpha beta"
    finally:
        shutil.rmtree(work_dir)


def test_context_builder_evicts_oldest_tool_results_first(monkeypatch) -> None:
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0]})
    profile = DatasetProfiler().profile(df, source_path="evict.csv")
    builder = ContextBuilder(profile)
    monkeypatch.setattr(builder, "_CONTEXT_TOKEN_BUDGET", 90)
    monkeypatch.setattr(builder, "_MAX_RESULT_SUMMARY_TOKENS", 35)

    records = [
        ToolCallRecord(
            call_id="oldest-call",
            turn_index=1,
            tool_name="get_column_stats",
            arguments={"columns": ["x"]},
            result_summary=" ".join(f"old{i}" for i in range(40)),
        ),
        ToolCallRecord(
            call_id="newest-call",
            turn_index=2,
            tool_name="get_column_stats",
            arguments={"columns": ["x"]},
            result_summary=" ".join(f"new{i}" for i in range(40)),
        ),
    ]
    block = builder.build_tool_results_block(records)
    assert "newest-call" in block
    assert "oldest-call" not in block
    assert count_tokens(block) <= 90
