"""Regression tests for the score-only paths eval.py relies on."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_answers  # noqa: E402
import eval_claims  # noqa: E402


def test_answer_rows_deduplicated_and_compared_on_the_same_questions():
    rows = [{"question_id": "q1", "variant": "a", "x": 1}, {"question_id": "q1", "variant": "a", "x": 2},
            {"question_id": "q1", "variant": "b"}, {"question_id": "q2", "variant": "a"}]
    kept = eval_answers.common_rows(rows)
    assert sorted((r["question_id"], r["variant"]) for r in kept) == [("q1", "a"), ("q1", "b")]
    assert [r["x"] for r in kept if r["variant"] == "a"] == [2]      # the last stored row wins


def test_claim_rows_deduplicated_before_scoring(tmp_path):
    row = {"claim_id": "c1", "pair_id": 1, "variant": "v", "planted": False, "label": "SUPPORTED",
           "verdict": "SUPPORTED", "kind": "table", "perturbation": "number"}
    summary = eval_claims.score_all([row, dict(row)], tmp_path / "no_labels.csv")
    assert summary["v"]["n"] == 1
