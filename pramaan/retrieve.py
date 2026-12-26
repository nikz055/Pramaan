"""Retrieval: BM25 keyword search, dense search, and reciprocal-rank fusion.

BM25 is implemented here (about 30 lines) rather than imported, so its exact
scoring is visible and has no extra dependency. Dense encoders plug in through
any object with an `encode(texts, is_query) -> numpy array` method.
"""
from __future__ import annotations

import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
# A short English stopword list; numbers are kept because questions about
# tables often hinge on them.
STOPWORDS = frozenset("""
a an and are as at be by does do for from has have how in is it its of on or
than that the their there these this to was were what when where which who why
with between both can figure fig table shown show shows
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 over a fixed list of documents."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in docs]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.docs else 0.0
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len) if self.avg_len else self.k1
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
            out.append(s)
        return out


def rank(scores) -> list[int]:
    """Document indices from best to worst score (ties keep document order)."""
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal-rank fusion: each ranking adds 1 / (k + position) to a
    document; the fused order sorts by the total. k=60 is the usual default
    (Cormack et al., 2009)."""
    total: dict[int, float] = {}
    for ranking in rankings:
        for pos, doc in enumerate(ranking, 1):
            total[doc] = total.get(doc, 0.0) + 1.0 / (k + pos)
    return sorted(total, key=lambda d: -total[d])


def cosine_scores(query_vec, doc_matrix) -> list[float]:
    """Cosine similarity of one query vector against every row (numpy)."""
    import numpy as np

    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    d = doc_matrix / (np.linalg.norm(doc_matrix, axis=1, keepdims=True) + 1e-12)
    return (d @ q).tolist()
