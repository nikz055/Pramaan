"""Answer-quality metrics that need no model: ROUGE-L F1 and token F1.

SPIQA's own answer score (L3Score) uses GPT-4o as a judge, which this project
does not use. These lexical scores are cheap and reproducible; a hand-checked
sample measures how far they can be trusted.
"""
from __future__ import annotations

import re
from collections import Counter

WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def token_f1(pred: str, gold: str) -> float:
    p, g = words(pred), words(gold)
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def lcs_len(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, gold: str) -> float:
    p, g = words(pred), words(gold)
    if not p or not g:
        return float(p == g)
    lcs = lcs_len(p, g)
    if not lcs:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(g)
    return 2 * precision * recall / (precision + recall)
