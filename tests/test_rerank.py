import json
import sys
from pathlib import Path

from pramaan import patram, rerank

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_rerank  # noqa: E402


class FakeTokenizer:
    VOCAB = {"Yes": [1], "yes": [2], "YES": [3], " Yes": [1], " yes": [2],
             "No": [4], "no": [5], "NO": [6, 7], " No": [4], " no": [5]}

    def encode(self, text, add_special_tokens=False):
        return self.VOCAB[text]


def test_yes_no_ids_take_first_tokens_without_repeats():
    yes, no = patram.yes_no_ids(FakeTokenizer())
    assert yes == [1, 2, 3] and no == [4, 5, 6]


def test_yes_share():
    assert abs(patram.yes_share(0.3, 0.1) - 0.75) < 1e-9
    assert patram.yes_share(0.0, 0.0) == 0.5


def test_prompts_name_the_task():
    q = rerank.build_prompt("Which model is best?", "Table 2: results.")
    c = rerank.build_prompt("Ours beats BERT.", "Table 2: results.", kind="claim")
    assert "Question: Which model is best?" in q and q.endswith("Answer Yes or No.")
    assert 'Claim: "Ours beats BERT."' in c and "Caption: Table 2: results." in c


def test_order_methods():
    cands = ["a", "b", "c"]
    scores = {"a": 0.1, "b": 0.9, "c": 0.5}
    assert rerank.order(cands, scores, "bm25") == ["a", "b", "c"]
    assert rerank.order(cands, scores, "patram") == ["b", "c", "a"]
    # rrf: a is 1st/3rd, b 2nd/1st, c 3rd/2nd -> b first, then a and c tie on total (a keeps first place)
    assert rerank.order(cands, scores, "rrf")[0] == "b"
    assert rerank.order(cands, {"a": 0.5, "b": 0.5}, "patram") == ["a", "b", "c"]   # ties keep search order


def test_cache_round_trip_and_skips_a_cut_line(tmp_path):
    path = tmp_path / "rerank_test.jsonl"
    c = rerank.Cache(path)
    c.put("q1", "a", 0.8, 0.5)
    with path.open("a", encoding="utf-8") as f:
        f.write('{"question_id": "q1", "elem')       # a session stopped mid-write
    again = rerank.Cache(path)
    assert again.get("q1", "a") == 0.8 and again.get("q1", "b") is None
    assert again.for_question("q1", ["a", "b"]) == {"a": 0.8}


def test_score_candidates_computes_only_missing(tmp_path, monkeypatch):
    calls = []

    def fake(model, processor, prompt, images):
        calls.append(prompt)
        return patram.Score(0.9 if "Table 2" in prompt else 0.2, 0.1)

    monkeypatch.setattr(patram, "yes_probability", fake)
    cache = rerank.Cache(tmp_path / "r.jsonl")
    cache.put("q", "x-Figure1", 0.3, 0.1)
    els = {"x-Figure1": {"caption": "Figure 1: loss."}, "x-Table2": {"caption": "Table 2: accuracy."}}
    s = rerank.score_candidates(cache, "q", "best accuracy?", ["x-Figure1", "x-Table2"], els,
                                lambda e: None, None, None)
    assert s == {"x-Figure1": 0.3, "x-Table2": 0.9} and len(calls) == 1


def test_eval_score_counts_top1_ceiling_and_auc(tmp_path):
    cache = rerank.Cache(tmp_path / "r.jsonl")
    questions = [{"question_id": "q1", "reference": "p-T2"}, {"question_id": "q2", "reference": "p-F1"}]
    cands = {"q1": {"within": ["p-F1", "p-T2"], "across": ["p-F1", "o-T1"]},
             "q2": {"within": ["p-F1", "p-T2"], "across": ["p-F1", "p-T2"]}}
    for qid, e, s in [("q1", "p-F1", 0.2), ("q1", "p-T2", 0.9), ("q1", "o-T1", 0.1),
                      ("q2", "p-F1", 0.6), ("q2", "p-T2", 0.4)]:
        cache.put(qid, e, s, 0.5)
    out = eval_rerank.score(questions, cands, cache, {"p-T2": "table", "p-F1": "plot"}, None)
    assert out["n"] == 2
    assert out["methods"]["bm25"]["within_top1"] == 0.5      # q2 only
    assert out["methods"]["patram"]["within_top1"] == 1.0    # both
    assert out["ceiling_within"] == 1.0 and out["ceiling_across"] == 0.5
    assert out["auc"] == 1.0


def test_eval_score_skips_questions_not_fully_scored(tmp_path):
    cache = rerank.Cache(tmp_path / "r.jsonl")
    cache.put("q1", "a", 0.5, 0.1)
    out = eval_rerank.score([{"question_id": "q1", "reference": "a"}],
                            {"q1": {"within": ["a", "b"], "across": ["a"]}}, cache, {}, None)
    assert out == {}
    assert json.dumps(out) == "{}"
