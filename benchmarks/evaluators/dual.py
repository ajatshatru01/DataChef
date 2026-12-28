"""Versioned sensitivity analysis. Keep the recorded submission and strict result intact."""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from ..adapters.datachef import DataChefAdapter
from ..schemas.evidence import Trace
from ..schemas.task import Case
from .scoring import Score, score, summary

POLICY = "scalar+sentence-v1"


def extract(case: Case, text: str) -> str | None:
    """Accept only a single affirmative assertion. Never use the expected value or claim."""
    prefixes = [r"the (?:answer|result) is"]
    op = case.target
    if op.scope is None and op.metric in ("mean", "count"):
        metric = r"(?:arithmetic )?mean" if op.metric == "mean" else r"(?:non-null )?count"
        col = re.escape(op.column)
        prefixes.append(
            rf"the {metric} of (?:'{col}'|\"{col}\"|{col})(?:,? ignoring missing values,?)? is"
        )
    prefix = "|".join(prefixes)
    match = re.fullmatch(
        rf"(?i:{prefix}) ([+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?: ?(?:units|count|ratio|percent|%))?)\.?",
        " ".join(text.split()),
    )
    return match[1] if match else None


def category(s: Score) -> str:
    reason = s.evaluation.failure
    if reason is None:
        return "grounded"
    if reason == "malformed":
        return "format"
    if reason in ("timeout", "replay_failed", "replay_unavailable", "failed_call"):
        return "execution"
    if reason == "abstained":
        return "abstention"
    if not s.evaluation.correct:
        return "incorrect_answer"
    return "unsupported_answer"


@dataclass(frozen=True)
class Pair:
    strict: Score
    tolerant: Score
    scalar: str | None = None

    def report(self) -> dict:
        def details(s: Score) -> dict:
            e = s.evaluation
            return dict(
                correct=e.correct,
                grounded=e.grounded,
                failure=e.failure,
                category=category(s),
                cited_match=s.cited_match,
                semantic_match=s.semantic_match,
                intervention=s.intervention_match,
            )

        return dict(
            policy=POLICY,
            strict=details(self.strict),
            tolerant=details(self.tolerant),
            normalized=self.scalar is not None,
            extracted=self.scalar,
        )


def evaluate(case: Case, trace: Trace, family: Sequence[Case]) -> Pair:
    strict = score(case, trace, DataChefAdapter, family=family)
    if strict.evaluation.failure == "malformed" and trace.answer.status == "answered":
        scalar = extract(case, trace.answer.displayed)
        if scalar is not None:
            copy = trace.model_copy(deep=True)
            copy.answer.displayed = scalar
            return Pair(strict, score(case, copy, DataChefAdapter, family=family), scalar)
    return Pair(strict, strict)


def aggregate(pairs: Sequence[Pair], errors: int = 0) -> dict:
    def metrics(scores: list[Score]) -> dict:
        parsed = [s for s in scores if s.evaluation.trace.answer.status == "answered"]
        return {
            **summary(scores),
            "outcomes": dict(Counter(map(category, scores))),
            "accuracy_given_answer": sum(s.evaluation.correct for s in parsed) / len(parsed)
            if parsed
            else None,
        }

    return dict(
        policy=POLICY,
        records=len(pairs) + errors,
        execution_errors=errors,
        normalized=sum(p.scalar is not None for p in pairs),
        strict=metrics([p.strict for p in pairs]) if pairs and not errors else None,
        tolerant=metrics([p.tolerant for p in pairs]) if pairs and not errors else None,
    )
