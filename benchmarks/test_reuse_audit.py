"""Synthetic tests only. No external benchmark download needed."""

import pytest

from benchmarks.reuse_audit import DIGESTS, audit, read_panel

GOOD, BAD = DIGESTS


def row(label, uid, question="Mean?", value=42, table=1, gold=42):
    return {
        "id": uid,
        "original_question": question,
        "table_content": {"rows": [[table]]},
        "gold_answer": gold,
        "generated_samples": {label: {"answer": value}},
    }


@pytest.mark.parametrize("change", [{"question": "Sum?"}, {"table": 2}, {"gold": 43}])
def test_same_id_is_insufficient(change):
    report = audit({GOOD: [row(GOOD, "a")], BAD: [row(BAD, "a", **change)]})
    assert report["shared_ids"] == 1
    assert report["unique_pairs"] == 0


def test_answer_is_scored_after_pairing():
    report = audit({GOOD: [row(GOOD, "a")], BAD: [row(BAD, "b", value=41)]})
    assert report["unique_pairs"] == 1
    assert report[BAD]["paired_exact_answer"] == 0


def test_ambiguous_duplicates_excluded():
    report = audit({GOOD: [row(GOOD, "a"), row(GOOD, "b")], BAD: [row(BAD, "c")]})
    assert report["unique_pairs"] == 0
    assert report[GOOD]["excluded_from_pairing"] == 2


def test_changed_input_rejected(tmp_path):
    (tmp_path / f"{GOOD}.json").write_text("[]")
    with pytest.raises(ValueError, match="Unexpected file"):
        read_panel(tmp_path, GOOD)
