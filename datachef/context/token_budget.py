"""
Offline-safe token counting and truncation powered by Hugging Face ``tokenizers``.

Never triggers network downloads:
  1. If ``DATACHEF_TOKENIZER_PATH`` (or an explicit path) points to a local
     ``tokenizer.json`` file, loads it with ``tokenizers.Tokenizer.from_file``.
  2. Otherwise, uses a deterministic in-memory ``tokenizers`` Rust pre-tokenizer
     (GPT-style regex split) plus chunking for long contiguous alphanumeric runs
     so hashes/IDs are not underestimated as a single token.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from tokenizers import Regex, Tokenizer
from tokenizers.pre_tokenizers import Split

from datachef import config

logger = logging.getLogger(__name__)

# GPT/cl100k-inspired pre-tokenization regex (runs via Rust `tokenizers` crate)
_OFFLINE_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d"
    r"| ?[A-Za-z]+"
    r"| ?[0-9]{1,3}"
    r"| ?[^\sA-Za-z0-9]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
# Approximate max characters per subword token when falling back to pre-tokenization
_MAX_CHARS_PER_SUBWORD = 6


@lru_cache(maxsize=4)
def _load_file_tokenizer(tokenizer_path: str) -> Tokenizer | None:
    """Load a local tokenizer.json if configured and readable."""
    if not tokenizer_path:
        return None
    path = Path(tokenizer_path)
    if not path.is_file():
        logger.warning("Configured DATACHEF_TOKENIZER_PATH does not exist: %s", tokenizer_path)
        return None
    try:
        return Tokenizer.from_file(str(path))
    except Exception as exc:
        logger.warning("Failed to load tokenizer from %s: %s", tokenizer_path, exc)
        return None


@lru_cache(maxsize=1)
def _get_offline_pre_tokenizer() -> Split:
    """Return a deterministic local Rust pre-tokenizer with zero network access."""
    return Split(Regex(_OFFLINE_PATTERN), behavior="isolated")


def _tokenize_with_offsets(
    text: str, tokenizer_path: str | None = None
) -> list[tuple[int, int]]:
    """Return approximate or exact ``(start_char, end_char)`` token spans for *text*."""
    if not text:
        return []

    path = config.TOKENIZER_PATH if tokenizer_path is None else tokenizer_path
    file_tok = _load_file_tokenizer(path)
    if file_tok is not None:
        encoding = file_tok.encode(text, add_special_tokens=False)
        return list(encoding.offsets)

    pre_tok = _get_offline_pre_tokenizer()
    spans: list[tuple[int, int]] = []
    for piece, (start, end) in pre_tok.pre_tokenize_str(text):
        length = end - start
        stripped = piece.strip()
        if length > _MAX_CHARS_PER_SUBWORD and (stripped.isalpha() or not piece.isascii()):
            for offset in range(start, end, _MAX_CHARS_PER_SUBWORD):
                spans.append((offset, min(offset + _MAX_CHARS_PER_SUBWORD, end)))
        else:
            spans.append((start, end))
    return spans


def active_tokenizer_mode(tokenizer_path: str | None = None) -> str:
    """Describe which tokenizer backend is active (for diagnostics and tests)."""
    path = config.TOKENIZER_PATH if tokenizer_path is None else tokenizer_path
    if _load_file_tokenizer(path) is not None:
        return f"file:{Path(path).name}"
    return "offline-pretokenizer"


def count_tokens(text: str, tokenizer_path: str | None = None) -> int:
    """Return the token count of *text* using the active ``tokenizers`` backend."""
    return len(_tokenize_with_offsets(text, tokenizer_path=tokenizer_path))


def truncate_to_tokens(
    text: str,
    max_tokens: int,
    suffix: str = "",
    tokenizer_path: str | None = None,
) -> tuple[str, bool]:
    """
    Truncate *text* to fit within *max_tokens*, returning ``(result, was_truncated)``.

    If *suffix* is supplied and truncation occurs, reserves room for *suffix*'s
    tokens so the returned string stays within *max_tokens* whenever feasible.
    """
    if max_tokens <= 0:
        return ("", bool(text))
    spans = _tokenize_with_offsets(text, tokenizer_path=tokenizer_path)
    if len(spans) <= max_tokens:
        return (text, False)

    suffix_tokens = count_tokens(suffix, tokenizer_path=tokenizer_path) if suffix else 0
    keep_tokens = max_tokens - suffix_tokens
    if keep_tokens <= 0:
        # Suffix alone fills/exceeds budget; return prefix up to max_tokens cleanly
        cut_end = spans[max_tokens - 1][1]
        return (text[:cut_end], True)

    cut_end = spans[keep_tokens - 1][1]
    candidate = text[:cut_end] + suffix
    while keep_tokens > 0 and count_tokens(candidate, tokenizer_path=tokenizer_path) > max_tokens:
        keep_tokens -= 1
        cut_end = spans[keep_tokens - 1][1] if keep_tokens > 0 else 0
        candidate = text[:cut_end] + suffix
    return (candidate, True)
