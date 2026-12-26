import math

from pramaan.metrics import bootstrap_ci, paired_bootstrap_diff, recall_at, reciprocal_rank
from pramaan.retrieve import BM25, rank, rrf, tokenize


def test_tokenize_keeps_numbers_and_drops_stopwords():
    assert tokenize("What is the BLEU score of 27.3 in Table 2?") == ["bleu", "score", "27.3", "2"]


def test_bm25_prefers_matching_and_rarer_terms():
    docs = ["accuracy of the lstm model", "bleu score results", "accuracy accuracy everywhere"]
    bm25 = BM25(docs)
    assert rank(bm25.scores("lstm accuracy"))[0] == 0
    assert rank(bm25.scores("bleu"))[0] == 1
    assert bm25.scores("nothing matches")[0] == 0.0


def test_bm25_idf_is_positive_even_for_common_terms():
    bm25 = BM25(["x y", "x z", "x w"])
    assert bm25.idf["x"] > 0


def test_rrf_rewards_documents_ranked_high_by_both():
    fused = rrf([[0, 1, 2], [1, 0, 2]])
    assert set(fused[:2]) == {0, 1} and fused[2] == 2
    assert rrf([[2, 0], [2, 1]])[0] == 2


def test_recall_and_reciprocal_rank():
    ranked = ["a", "b", "c"]
    assert recall_at(ranked, "b", 1) == 0.0 and recall_at(ranked, "b", 2) == 1.0
    assert reciprocal_rank(ranked, "c") == 1 / 3 and reciprocal_rank(ranked, "z") == 0.0


def test_bootstrap_ci_brackets_the_mean():
    values = [1.0] * 30 + [0.0] * 70
    lo, hi = bootstrap_ci(values)
    assert lo < 0.3 < hi and 0.15 < lo and hi < 0.45
    d, (dlo, dhi) = paired_bootstrap_diff([1.0] * 10, [0.0] * 10)
    assert d == 1.0 and dlo == 1.0 and dhi == 1.0
    assert all(math.isfinite(x) for x in (lo, hi))
