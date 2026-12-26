"""Write development data into a new directory with isolated evaluator artifacts."""

import argparse
import hashlib
import json
import platform
import random
from pathlib import Path

from .development import BASE, DRAFTS, generate, scenarios


def export(folder: Path, seed: int, drafts: Path | None, wordings: int) -> None:
    pack = scenarios(drafts) if drafts else [BASE]
    cases = [case for s in pack for case in generate(seed, s, wordings)]
    keys = {case.task.digest(): case for case in cases}
    if len(keys) != len(cases):
        raise ValueError("Duplicate question and ordered table")
    # Keep siblings together only on the evaluator side.
    tasks = [case.agent_json() for case in cases]
    random.Random(f"order/{seed}").shuffle(tasks)
    manifest = {
        "generator": "development-v1",
        "python": platform.python_version(),
        "seed": seed,
        "wordings": wordings,
        "families": len({case.family_id for case in cases}),
        "tasks": len(tasks),
        "scenario_source": "baseline" if drafts is None else "draft",
        "draft_sha256": hashlib.sha256(drafts.read_bytes()).hexdigest() if drafts else None,
        "task_digests": list(keys),
    }
    folder.mkdir(parents=True, exist_ok=False)
    private = folder / "evaluator"
    private.mkdir(mode=0o700)
    (private / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (private / "cases.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in cases), encoding="utf-8"
    )
    (folder / "tasks.jsonl").write_text("".join(t + "\n" for t in tasks), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--drafts",
        type=Path,
        nargs="?",
        const=DRAFTS,
        help="Use included scenario drafts or a supplied JSON file",
    )
    parser.add_argument("--wordings", type=int, choices=[1, 3], default=1)
    args = parser.parse_args()
    export(args.output, args.seed, args.drafts, args.wordings)
