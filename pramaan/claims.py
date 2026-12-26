"""Claims for the claim checker (A5), mined from the papers' own sentences.

A sentence in a paper that points at exactly one of its figures or tables
("... reaches 85.3% on SQuAD (Table 2)") is taken as a SUPPORTED claim about
that element. Each one gets a planted twin, labelled REFUTED:

  number     the first result-like number is changed (85.3% -> 68.2%)
  direction  the first comparison word is flipped (higher -> lower)

This is the MuSciClaims recipe (arXiv 2506.04585) applied to SPIQA's
paragraphs. Two honest limits: a paper sentence may say more than its figure
shows (then UNCLEAR is a fair answer), and a flip can make a sentence that is
still true. Both make the task harder, not easier; the write-up reports a
hand-checked sample.
"""
from __future__ import annotations

import random
import re

ELEMENT_ID = re.compile(r"-(Figure|Table)(\d+)-\d+\.png$")
REFERENCE = re.compile(r"\b(Fig(?:ure)?s?\.?|Tab(?:le)?s?\.?)\s*~?(\d+)", re.I)
# Results-like numbers: decimals and percentages, not "Table 2" or years.
NUMBER = re.compile(r"(?<![\w.])(\d+\.\d+|\d+)(\s?%)?(?![\w.]*\d)")
ABBREVIATIONS = re.compile(r"\b(Figs?|Tabs?|Eqs?|Sec|et al|e\.g|i\.e|vs|resp|approx|cf|No)\.", re.I)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
GLUED = re.compile(r"(?<=[a-z0-9\)%][.!?])(?=[A-Z][a-z])")   # "Table 5.For" -> "Table 5. For"
# A claim should be about a result the figure or table can show.
RESULT_CUE = re.compile(r"\b(accura\w*|F1|BLEU|ROUGE|AUC|precision|recall|error|score\w*|perform\w*|"
                        r"outperform\w*|improv\w*|gain\w*|loss\w*|rate|achiev\w*|reach\w*|obtain\w*|"
                        r"faster|slower|speed\w*|time|higher|lower|increas\w*|decreas\w*|baseline\w*)\b", re.I)
NOT_A_RESULT = re.compile(r"(Sec(?:tion)?s?\.?|Eqs?\.?|Equation|Appendix|Algorithm|Alg\.|Thm\.?|Lemma|v)\s*~?$", re.I)
JUNK = re.compile(r"[\\{}\u0370-\u03ff\U0001d400-\U0001d7ff]")   # LaTeX debris, math italics

# Ordered: the first pair found in a sentence is the one flipped.
FLIPS = [
    ("outperforms", "underperforms"), ("outperform", "underperform"),
    ("highest", "lowest"), ("maximum", "minimum"),
    ("higher", "lower"), ("better", "worse"), ("larger", "smaller"), ("faster", "slower"),
    ("increases", "decreases"), ("increased", "decreased"), ("increase", "decrease"),
    ("improves", "degrades"), ("improved", "degraded"), ("improve", "degrade"),
]
FLIP_MAP = {**{a: b for a, b in FLIPS}, **{b: a for a, b in FLIPS}}
FLIP_WORD = re.compile(r"\b(" + "|".join(sorted(FLIP_MAP, key=len, reverse=True)) + r")\b", re.I)


def element_index(elements: list[dict]) -> dict[tuple[str, str, int], dict]:
    """(paper_id, 'Figure'|'Table', number) -> element."""
    index = {}
    for e in elements:
        m = ELEMENT_ID.search(e["element_id"])
        if m:
            index[(e["paper_id"], m.group(1), int(m.group(2)))] = e
    return index


def sentences(text: str) -> list[str]:
    text = GLUED.sub(" ", text)
    protected = ABBREVIATIONS.sub(lambda m: m.group(0).replace(".", "\u2024"), text)
    return [s.replace("\u2024", ".").strip() for s in SENTENCE_END.split(protected) if s.strip()]


def reference(sentence: str) -> tuple[str, int] | None:
    """The one figure or table a sentence points at, or None (no or several)."""
    refs = {("Table" if kind.lower().startswith("tab") else "Figure", int(n))
            for kind, n in REFERENCE.findall(sentence)}
    return refs.pop() if len(refs) == 1 else None


def strip_references(sentence: str) -> str:
    """The claim as a reader would meet it outside the paper: no 'Table 2'."""
    s = re.sub(r"\s*[\(\[][^()\[\]]*\b(?:Fig|Tab)[^()\[\]]*[\)\]]", "", sentence, flags=re.I)
    s = re.sub(r"\b(?:as\s+)?(?:shown|seen|reported|listed|given|illustrated)\s+in\s+"
               r"(?:Fig(?:ure)?s?\.?|Tab(?:le)?s?\.?)\s*~?\d+[a-z]?,?\s*", "", s, flags=re.I)
    s = REFERENCE.sub("it", s)
    return re.sub(r"\s{2,}", " ", s).strip()


def result_numbers(sentence: str) -> list[re.Match]:
    out = []
    ref_spans = [m.span(2) for m in REFERENCE.finditer(sentence)]
    for m in NUMBER.finditer(sentence):
        value = m.group(1)
        if any(a <= m.start(1) < b for a, b in ref_spans):
            continue
        if "." not in value and not m.group(2):
            continue                      # bare integers: counts, years, section numbers
        if NOT_A_RESULT.search(sentence[max(0, m.start(1) - 14):m.start(1)]):
            continue                      # "Sec. 4.4", "Eq. 2.1", "v1.5"
        out.append(m)
    return out


def perturb_number(sentence: str, rng: random.Random) -> str | None:
    found = result_numbers(sentence)
    if not found:
        return None
    m = found[0]
    text = m.group(1)
    value = float(text)
    decimals = len(text.split(".")[1]) if "." in text else 0
    factors = [0.7, 0.8, 1.25, 1.4]
    if (m.group(2) or value <= 1.0) and value * 1.25 > (100 if m.group(2) else 1.0):
        factors = [0.6, 0.7, 0.8]
    rng.shuffle(factors)
    for f in factors:
        new = f"{value * f:.{decimals}f}"
        if new != text and new not in sentence and float(new) != value:
            return sentence[:m.start(1)] + new + sentence[m.end(1):]
    return None


def _match_case(word: str, like: str) -> str:
    if like.isupper():
        return word.upper()
    if like[0].isupper():
        return word[0].upper() + word[1:]
    return word


def flip_direction(sentence: str) -> str | None:
    m = FLIP_WORD.search(sentence)
    if not m:
        return None
    word = m.group(1)
    new = _match_case(FLIP_MAP[word.lower()], word)
    return sentence[:m.start(1)] + new + sentence[m.end(1):]


def mine(elements: list[dict], chunks: list[dict], min_words: int = 8, max_words: int = 60) -> list[dict]:
    """Every sentence that points at one existing figure or table and carries a
    result number or a comparison word."""
    index = element_index(elements)
    seen, out = set(), []
    for c in chunks:
        for s in sentences(c["text"]):
            words = len(s.split())
            if not (min_words <= words <= max_words) or s in seen or JUNK.search(s):
                continue
            if not RESULT_CUE.search(s):
                continue
            ref = reference(s)
            if not ref:
                continue
            el = index.get((c["paper_id"], *ref))
            if not el:
                continue
            has_number, has_flip = bool(result_numbers(s)), bool(FLIP_WORD.search(s))
            if not (has_number or has_flip):
                continue
            seen.add(s)
            out.append({"paper_id": c["paper_id"], "element_id": el["element_id"], "kind": el["kind"],
                        "sentence": s, "has_number": has_number, "has_flip": has_flip})
    return out


def build(candidates: list[dict], n_pairs: int, seed: int = 0) -> list[dict]:
    """n_pairs sentences, each as a SUPPORTED original and a REFUTED twin.
    Number changes are preferred where a sentence has a number, so both kinds
    are represented; at most 3 sentences per paper keep one paper from
    dominating."""
    rng = random.Random(seed)
    pool = candidates[:]
    rng.shuffle(pool)
    pool.sort(key=lambda c: not c["has_number"])   # number claims first: they are scarce
    per_paper: dict[str, int] = {}
    claims = []
    for cand in pool:
        if len(claims) >= 2 * n_pairs:
            break
        if per_paper.get(cand["paper_id"], 0) >= 3:
            continue
        twin, how = None, None
        if cand["has_number"]:
            twin, how = perturb_number(cand["sentence"], rng), "number"
        if twin is None and cand["has_flip"]:
            twin, how = flip_direction(cand["sentence"]), "direction"
        if twin is None or twin == cand["sentence"]:
            continue
        pair = f"{cand['element_id']}#{len(claims) // 2}"
        base = {"paper_id": cand["paper_id"], "element_id": cand["element_id"], "kind": cand["kind"],
                "pair_id": pair, "perturbation": how}
        claims.append({**base, "claim_id": pair + "/orig", "claim": cand["sentence"],
                       "label": "SUPPORTED", "planted": False})
        claims.append({**base, "claim_id": pair + "/" + how, "claim": twin,
                       "label": "REFUTED", "planted": True})
        per_paper[cand["paper_id"]] = per_paper.get(cand["paper_id"], 0) + 1
    return claims
