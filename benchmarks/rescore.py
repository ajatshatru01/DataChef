"""Re-evaluate one local pilot JSONL without contacting a model or modifying the source."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from .evaluators.dual import Pair, aggregate, evaluate
from .generators.development import generate
from .schemas.evidence import Trace
from .schemas.task import Case


@lru_cache(maxsize=4)
def families(seed: int) -> dict[str, list[Case]]:
    cases = generate(seed)
    return {cases[i].family_id: cases[i : i + 3] for i in range(0, len(cases), 3)}


def rescore(row: dict) -> Pair:
    family = families(row["seed"])[row["family"]]
    case = next(c for c in family if c.variant == row["variant"])
    if row["task"] != case.task.digest() or row["expected"] != case.expected:
        raise ValueError("Pilot row does not match generated task")
    trace = Trace.model_validate_json(json.dumps(row["trace"]))
    return evaluate(case, trace, family)


def audit(path: Path) -> dict:
    reports = []
    pairs = []
    errors = 0
    seen: set[tuple[str, str]] = set()
    run = None
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for line, data in enumerate(source, 1):
            digest.update(data)
            record: dict = {"line": line}
            try:
                row = json.loads(data)
                if not isinstance(row, dict):
                    raise ValueError("Expected object")
                record.update(family=row.get("family"), variant=row.get("variant"))
                if "error" in row:
                    record["error"] = "original_execution_error"
                    errors += 1
                else:
                    identity = (row["family"], row["variant"])
                    settings = tuple(
                        row.get(k) for k in ("model", "digest", "seed", "revision", "settings")
                    )
                    if "settings" in row and (
                        not isinstance(row["settings"], dict)
                        or row["settings"].get("families") not in range(1, 5)
                    ):
                        raise ValueError("Invalid run settings")
                    if identity in seen or (run is not None and run != settings):
                        raise ValueError("Duplicate task or mixed runs")
                    pair = rescore(row)
                    seen.add(identity)
                    run = settings
                    record.update(pair.report())
                    pairs.append(pair)
            except (KeyError, TypeError, ValueError, StopIteration) as exc:
                errors += 1
                record["error"] = f"invalid_record ({type(exc).__name__})"
            reports.append(record)
    if not reports:
        raise ValueError("Empty pilot file")
    incomplete = sorted({f for f, _ in seen if sum(a == f for a, _ in seen) != 3})
    summary = aggregate(pairs, errors)
    if incomplete or (run and run[-1] and len(reports) != 3 * run[-1]["families"]):
        summary.update(strict=None, tolerant=None)
    return {
        "analysis": "retrospective",
        "source_sha256": digest.hexdigest(),
        "incomplete_families": incomplete,
        "results": reports,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, help="Create a new report file")
    args = parser.parse_args()
    report = audit(args.source)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["summary"]["strict"] is None:
        raise SystemExit("Incomplete audit. Check the flagged records.")


if __name__ == "__main__":
    main()
