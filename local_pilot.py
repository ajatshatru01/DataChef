"""Exploratory local Ollama pilot for DataChef."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Exact local tag shown by ollama list")
    parser.add_argument("--families", type=int, choices=range(1, 5), default=1)
    parser.add_argument(
        "--fail-fast", action="store_true", help="Stop after the first investigation error"
    )
    parser.add_argument("--context", type=int, help="Ollama num_ctx override")
    parser.add_argument("--think", choices=["on", "off"], help="Use only with compatible models")
    parser.add_argument(
        "--compact", action="store_true", help="Advertise only the two replayable tools"
    )
    parser.add_argument("--seed", type=int, default=42, help="Dataset seed")
    args = parser.parse_args()
    if args.context is not None and args.context <= 0:
        parser.error("--context must be positive")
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
    from benchmarks.adapters.pilot import COMPACT_TOOLS, CompactRegistry, PilotProvider
    from benchmarks.evaluators.dual import aggregate, evaluate
    from benchmarks.generators.development import generate
    from datachef import config
    from datachef.tools.registry import ToolRegistry

    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    cases = generate(args.seed)
    thinking = None if args.think is None else args.think == "on"
    settings = {
        k: getattr(config, k)
        for k in (
            "MAX_TOOL_CALLS",
            "MAX_TURNS",
            "MAX_WALL_SECONDS",
            "MAX_RESULT_TOKENS",
            "TEMPERATURE",
            "MAX_RESPONSE_TOKENS",
            "REQUEST_TIMEOUT",
            "MAX_RETRIES",
        )
    }
    settings.update(
        num_ctx=args.context,
        think=thinking,
        families=args.families,
        advertised_tools=COMPACT_TOOLS if args.compact else "all",
        adapter=DataChefAdapter.version,
        fail_fast=args.fail_fast,
    )
    adapter = DataChefAdapter()
    families = [
        cases[i : i + 3]
        for i in range(0, len(cases), 3)
        if adapter.plan(cases[i].target) and adapter.plan(cases[i].distractor)
    ]
    path = Path(f"pilot-{time.time_ns()}.jsonl")
    print("Saving", path, flush=True)
    scores = []
    errors = 0

    with (
        path.open("x", encoding="utf-8") as out,
        patch("api.session.ToolRegistry", CompactRegistry if args.compact else ToolRegistry),
        TestClient(app) as client,
    ):
        for family in families[: args.families]:
            for case in family:
                provider = PilotProvider(
                    host=host,
                    model_id=args.model,
                    num_ctx=args.context,
                    think=thinking,
                )
                row = dict(
                    model=args.model,
                    digest=models[args.model],
                    seed=args.seed,
                    settings=settings,
                    family=case.family_id,
                    variant=case.variant,
                    responses=provider.responses,
                    inferences=provider.inferences,
                    task=case.task.digest(),
                    expected=case.expected,
                    revision=revision,
                )
                start = time.monotonic()
                try:
                    with patch("api.session.get_provider", return_value=provider):
                        trace = investigate_api(case.task, client, provider.final)
                    row["trace"] = trace.model_dump(mode="json")
                    pair = evaluate(case, trace, family)
                    row["scores"] = pair.report()
                    s = pair.strict
                    row.update(
                        correct=s.evaluation.correct,
                        grounded=s.evaluation.grounded,
                        failure=s.evaluation.failure,
                        intervention=s.intervention_match,
                    )
                    scores.append(pair)
                except Exception as exc:
                    errors += 1
                    row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                row["provider_calls"] = len(provider.inferences)
                row["seconds"] = time.monotonic() - start
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(
                    case.variant,
                    row["provider_calls"],
                    "provider calls",
                    len(provider.responses),
                    "responses",
                    row.get("error")
                    or f"strict={row['failure'] or 'grounded'} "
                    f"tolerant={row['scores']['tolerant']['failure'] or 'grounded'}",
                    flush=True,
                )
                if args.fail_fast and "error" in row:
                    raise SystemExit("Pilot stopped on error. No aggregate scores produced.")
    print(json.dumps(aggregate(scores, errors), indent=2, allow_nan=False))
    if len(scores) != 3 * args.families:
        raise SystemExit("Incomplete pilot. Inspect error records before interpreting scores.")


if __name__ == "__main__":
    main()
