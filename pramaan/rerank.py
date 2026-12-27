"""Patram re-ranks the figures that search found (A6).

Keyword search ranks figures by their caption and evidence card. For the top
few, Patram is shown each image with its caption and asked whether it holds
what the question needs; the share of Yes in its first reply token
(patram.yes_probability) is that figure's score. This follows the SPIQA
paper's finding that models which look at the images pick the right figure far
more often (about 86% top-1 within a paper for GPT-4o and Gemini) than text
search does (62% for our BM25 on captions).

Scores are cached in a JSONL file keyed by (question_id, element_id), so a
stopped run continues and the answering experiment reuses the same scores.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import retrieve

QUESTION_PROMPT = (
    "Caption: {caption}\n(The image shows this figure or table.)\n\n"
    "Question: {text}\n\n"
    "Does this figure or table show the information needed to answer the question? "
    "Answer Yes or No."
)
CLAIM_PROMPT = (
    "Caption: {caption}\n(The image shows this figure or table.)\n\n"
    'Claim: "{text}"\n\n'
    "Does this figure or table show the result the claim is about? Answer Yes or No."
)
METHODS = ("bm25", "patram", "rrf")


def build_prompt(text: str, caption: str, kind: str = "question") -> str:
    template = CLAIM_PROMPT if kind == "claim" else QUESTION_PROMPT
    return template.format(caption=caption.strip(), text=text.strip())


def order(candidates: list[str], scores: dict[str, float], method: str = "patram") -> list[str]:
    """Re-order candidates (given best-first by search).

    bm25    keep the search order
    patram  by Patram's yes-score, ties keep the search order
    rrf     reciprocal-rank fusion of the search order and the Patram order
    """
    if method == "bm25":
        return list(candidates)
    by_patram = sorted(range(len(candidates)), key=lambda i: -scores.get(candidates[i], 0.5))
    if method == "patram":
        return [candidates[i] for i in by_patram]
    if method == "rrf":
        return [candidates[i] for i in retrieve.rrf([list(range(len(candidates))), by_patram])]
    raise ValueError(method)


class Cache:
    """(question_id, element_id) -> yes-score, stored one JSON row per line."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.scores: dict[tuple[str, str], float] = {}
        self.seconds: dict[tuple[str, str], float] = {}
        if self.path.exists():
            for line in self.path.open(encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:   # a line cut off when a session stopped
                    continue
                key = (row["question_id"], row["element_id"])
                self.scores[key] = row["p_yes"]
                self.seconds[key] = row.get("seconds", 0.0)

    def get(self, qid: str, eid: str) -> float | None:
        return self.scores.get((qid, eid))

    def put(self, qid: str, eid: str, p_yes: float, seconds: float) -> None:
        self.scores[(qid, eid)] = p_yes
        self.seconds[(qid, eid)] = seconds
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"question_id": qid, "element_id": eid, "p_yes": round(p_yes, 6),
                                "seconds": round(seconds, 3)}) + "\n")

    def for_question(self, qid: str, candidates: list[str]) -> dict[str, float]:
        return {e: self.scores[(qid, e)] for e in candidates if (qid, e) in self.scores}


def score_candidates(cache: Cache, qid: str, text: str, candidates: list[str], elements: dict[str, dict],
                     image_of, model, processor, kind: str = "question") -> dict[str, float]:
    """Yes-scores for every candidate, computing only the ones not cached.
    `image_of(element)` returns the PIL image."""
    from . import patram

    for eid in candidates:
        if cache.get(qid, eid) is not None:
            continue
        el = elements[eid]
        s = patram.yes_probability(model, processor, build_prompt(text, el["caption"], kind), [image_of(el)])
        cache.put(qid, eid, s.p_yes, s.seconds)
    return cache.for_question(qid, candidates)
