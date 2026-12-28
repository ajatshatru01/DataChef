"""Exploratory local Ollama pilot for DataChef."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Exact local tag shown by ollama list")
    parser.add_argument("--families", type=int, choices=range(1, 5), default=1)
    parser.add_argument(
        "--fail-fast", action="store_true", help="Stop after the first investigation error"
    )
    args = parser.parse_args()
    host = "http://127.0.0.1:11434"
    os.environ.update(DATACHEF_PROVIDER="ollama", OLLAMA_MODEL=args.model, OLLAMA_HOST=host)
    os.environ.setdefault("DATACHEF_REQUEST_TIMEOUT", "120")
    try:
        response = requests.get(host + "/api/tags", timeout=5)
        response.raise_for_status()
        models = {m["name"]: m["digest"] for m in response.json()["models"]}
    except requests.RequestException:
        raise SystemExit("Start Ollama locally on port 11434 and retry.") from None
    if args.model not in models:
        raise SystemExit("Use an exact local tag from ollama list. Pull the model first.")

    from fastapi.testclient import TestClient

    from api.main import app
    from benchmarks.adapters.datachef import DataChefAdapter
    from benchmarks.adapters.fastapi import investigate_api
    from benchmarks.evaluators.scoring import score, summary
    from benchmarks.generators.development import generate
    from datachef.providers.ollama import OllamaProvider

    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    cases = generate(42)
    adapter = DataChefAdapter()
    families = [
        cases[i : i + 3]
        for i in range(0, len(cases), 3)
        if adapter.plan(cases[i].target) and adapter.plan(cases[i].distractor)
    ]
    path = Path(f"pilot-{time.time_ns()}.jsonl")
    print("Saving", path, flush=True)
    scores = []
    original = OllamaProvider.chat_completion

    def record(self, *a, **kw):
        row["provider_calls"] += 1
        result = original(self, *a, **kw)
        replies.append(result.model_dump(mode="json", exclude={"raw_response"}))
        return result

    def final():
        if not replies or replies[-1]["tool_calls"] or not replies[-1]["content"]:
            raise ValueError("No final provider submission")
        return replies[-1]["content"]

    from unittest.mock import patch

    with (
        patch.object(OllamaProvider, "chat_completion", record),
        path.open("x", encoding="utf-8") as out,
        TestClient(app) as client,
    ):
        for family in families[: args.families]:
            for case in family:
                replies = []
                row = dict(
                    model=args.model,
                    digest=models[args.model],
                    seed=42,
                    family=case.family_id,
                    variant=case.variant,
                    responses=replies,
                    provider_calls=0,
                    task=case.task.digest(),
                    expected=case.expected,
                    revision=revision,
                )
                start = time.monotonic()
                try:
                    trace = investigate_api(case.task, client, final)
                    row["trace"] = trace.model_dump(mode="json")
                    s = score(case, trace, DataChefAdapter, family=family)
                    row.update(
                        correct=s.evaluation.correct,
                        grounded=s.evaluation.grounded,
                        failure=s.evaluation.failure,
                        intervention=s.intervention_match,
                    )
                    scores.append(s)
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                row["seconds"] = time.monotonic() - start
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(
                    case.variant,
                    row["provider_calls"],
                    "provider calls",
                    len(replies),
                    "responses",
                    row.get("error") or row.get("failure") or "grounded",
                    flush=True,
                )
                if args.fail_fast and "error" in row:
                    raise SystemExit("Pilot stopped on error. No aggregate scores produced.")
    if len(scores) != 3 * args.families:
        raise SystemExit("Incomplete pilot. Inspect error records before interpreting scores.")
    print(json.dumps(summary(scores), indent=2))


if __name__ == "__main__":
    main()
