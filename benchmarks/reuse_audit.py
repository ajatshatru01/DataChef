"""Offline TrustTable WTQ development audit. Print aggregates only."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

REVISION = "36a4a6b0cf4ea809661f77c23ff62ba36dc5c28e"
DIGESTS = {
    "type1_correct": "4128e9c26a3feba08eee561b5ea95f5b5fe3404dd6f453a6a5c67aaaffdd846e",
    "type2_grounding_error": "a9ff64f42d221e9aa884281d29bb11a3983e4b4a5fa161335e0ed329a7ab9162",
}


def read_panel(folder: Path, label: str) -> list[dict]:
    data = (folder / f"{label}.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[label]:
        raise ValueError(f"Unexpected file for {label} at {REVISION}")
    rows = json.loads(data)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated ID within panel")
    if any(set(r["generated_samples"]) != {label} for r in rows):
        raise ValueError("Unexpected sample class")
    return rows


def identity(row: dict) -> tuple[str, str, str]:
    table = json.dumps(row["table_content"], sort_keys=True, allow_nan=False)
    return table, row["original_question"], str(row["gold_answer"])


def exact(row: dict, label: str) -> bool:
    return str(row["generated_samples"][label]["answer"]) == str(row["gold_answer"])


def audit(panels: dict[str, list[dict]]) -> dict:
    valid, flawed = DIGESTS
    a, b = panels[valid], panels[flawed]
    by_id = {r["id"]: r for r in a}
    shared = [r for r in b if r["id"] in by_id]
    left, right = Counter(map(identity, a)), Counter(map(identity, b))
    pairs = {k for k in left.keys() & right.keys() if left[k] == right[k] == 1}
    result = {
        "revision": REVISION,
        "shared_ids": len(shared),
        "shared_ids_equal_question": sum(
            r["original_question"] == by_id[r["id"]]["original_question"] for r in shared
        ),
        "shared_tables": len({k[0] for k in left} & {k[0] for k in right}),
        "unique_pairs": len(pairs),
        "paired_tables": len({k[0] for k in pairs}),
    }
    for label, rows in panels.items():
        matched = [r for r in rows if identity(r) in pairs]
        result[label] = {
            "records": len(rows),
            "excluded_from_pairing": len(rows) - len(matched),
            "exact_answer": sum(exact(r, label) for r in rows),
            "paired_exact_answer": sum(exact(r, label) for r in matched),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit({k: read_panel(args.folder, k) for k in DIGESTS}), indent=2))
