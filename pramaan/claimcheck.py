"""Claim checking: does this figure or table support the claim?

Patram is shown the evidence (the image and/or its evidence card, with the
caption) and the claim, and replies with a verdict word and the value or trend
it read. UNCLEAR is the abstention: the evidence does not settle the claim.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .answer import Evidence

SUPPORTED, REFUTED, UNCLEAR = "SUPPORTED", "REFUTED", "UNCLEAR"
VERDICTS = (SUPPORTED, REFUTED, UNCLEAR)
_VERDICT = re.compile(r"\b(support(?:s|ed)?|refut(?:es|ed)?|contradict(?:s|ed)?|unclear|"
                      r"not enough|cannot (?:be )?(?:determine|verif)|insufficient)", re.I)

INSTRUCTION = (
    "Does the evidence support or contradict the claim? Reply with one word first: "
    f"{SUPPORTED}, {REFUTED} or {UNCLEAR}. Then give one short sentence with the value or "
    "trend you read in the evidence. Use UNCLEAR only if the evidence does not show what "
    "the claim is about."
)


@dataclass
class Verdict:
    verdict: str
    reason: str


def build_prompt(claim: str, evidence: list[Evidence], card_chars: int = 2500) -> str:
    parts, image_no = [], 0
    for i, ev in enumerate(evidence, 1):
        lines = [f"[E{i}] Caption: {ev.caption.strip()}"]
        if ev.with_image:
            image_no += 1
            lines.append(f"(Image {image_no} shows this figure or table.)")
        if ev.card:
            card = ev.card.strip()
            lines.append(f"Content: {card[:card_chars] + ' ...' if len(card) > card_chars else card}")
        parts.append("\n".join(lines))
    return "Evidence:\n\n" + "\n\n".join(parts) + f'\n\nClaim: "{claim.strip()}"\n\n{INSTRUCTION}'


def parse(reply: str) -> Verdict:
    """The first verdict word in the reply; UNCLEAR if there is none. A negated
    "support" ("does not support") counts as UNCLEAR: it can mean either that
    the evidence contradicts the claim or that it is silent."""
    text = reply.strip()
    m = _VERDICT.search(text)
    if not m:
        return Verdict(UNCLEAR, text)
    word = m.group(1).lower()
    negated = re.search(r"\b(not|n't|no)\s+(?:\w+\s+)?$", text[:m.start()].lower())
    if word.startswith("support") and negated:
        verdict = UNCLEAR
    elif word.startswith("support"):
        verdict = SUPPORTED
    elif word.startswith(("refut", "contradict")):
        verdict = REFUTED
    else:
        verdict = UNCLEAR
    reason = text[m.end():].lstrip(" .:,-\n")
    return Verdict(verdict, reason)


# --- Read, then judge (two steps) -------------------------------------------
# Asked "is this claim supported?", models lean towards yes (MuSciClaims,
# arXiv 2506.04585). Here Patram never sees the claim's value: the claim's
# result numbers are blanked and its first comparison word is replaced by both
# options ("[higher or lower]"), in one neutral statement. Patram fills the
# blanks and picks the word from the evidence (one short call each),
# and plain code compares its reading with the claim. A true claim and a copy
# with that number or word changed give Patram the same question, so the
# reading cannot lean towards either.
#
# Limit: only numbers and comparison words are checked this way, which are the
# kinds of error A5 plants; a claim with neither falls back to the one-step
# verdict, and a claim wrong in another way (wrong dataset, wrong model) can
# pass.

from . import claims as _claims  # noqa: E402

BLANK = "___"
NUMBER_READ = re.compile(r"-?\d+(?:\.\d+)?")
# Numbers that name a place, not a value: "Table 2", "Fig. 3", "[E1]", "Eq. (4)", "row 2".
NOT_A_VALUE = re.compile(r"\[?\bE\d+\]?|\b(?:table|figure|fig\.?|eq\.?|equation|section|row|column|col\.?)"
                         r"\s*\(?\d+\)?", re.I)
NUMBER_TOLERANCE = 0.05     # relative; A5's planted changes are 20% or more
NUMBER_INSTRUCTION = (
    "Fill each blank ({blank}) with the value the evidence shows, in order. Reply with the values "
    "only, separated by commas, or UNCLEAR if the evidence does not show them."
)
WORD_INSTRUCTION = (
    "Which word in the square brackets makes the statement match the evidence? Reply with that "
    "one word only, or UNCLEAR if the evidence does not show it."
)


@dataclass
class Cloze:
    text: str | None = None             # the claim with numbers blanked and the word as options
    numbers: tuple[str, ...] = ()       # the claim's result numbers, in order
    word: str | None = None             # the claim's comparison word, lower case
    options: tuple[str, str] | None = None

    @property
    def empty(self) -> bool:
        return self.text is None


def cloze(claim: str) -> Cloze:
    """Blank every result number and put the first comparison word as both
    options, in alphabetical order, so a claim and its changed copy give the
    same text."""
    edits = [(m.start(1), m.end(1), BLANK) for m in _claims.result_numbers(claim)]
    out = Cloze(numbers=tuple(claim[a:b] for a, b, _ in edits))
    m = _claims.FLIP_WORD.search(claim)
    if m:
        word = m.group(1).lower()
        out.word, out.options = word, tuple(sorted((word, _claims.FLIP_MAP[word])))
        edits.append((m.start(1), m.end(1), f"[{out.options[0]} or {out.options[1]}]"))
    if not edits:
        return out
    text, last = [], 0
    for a, b, repl in sorted(edits):
        text += [claim[last:a], repl]
        last = b
    out.text = "".join(text) + claim[last:]
    return out


def number_prompt(c: Cloze, evidence: list[Evidence], card_chars: int = 2500) -> str:
    return _evidence_block(evidence, card_chars) + \
        f'\n\nStatement: "{c.text}"\n\n{NUMBER_INSTRUCTION.format(blank=BLANK)}'


def word_prompt(c: Cloze, evidence: list[Evidence], card_chars: int = 2500) -> str:
    return _evidence_block(evidence, card_chars) + f'\n\nStatement: "{c.text}"\n\n{WORD_INSTRUCTION}'


def _evidence_block(evidence: list[Evidence], card_chars: int) -> str:
    prompt = build_prompt("", evidence, card_chars)
    return prompt[:prompt.index('\n\nClaim: ""')]


def same_number(claimed: str, read: float, tolerance: float = NUMBER_TOLERANCE) -> bool:
    """Equal up to rounding to the claim's decimals or `tolerance` relative,
    allowing a percentage written as a fraction or the other way round."""
    c = float(claimed)
    decimals = len(claimed.split(".")[1]) if "." in claimed else 0
    allowed = max(0.5 * 10 ** -decimals, tolerance * abs(c))
    return any(abs(r - c) <= allowed for r in (read, read * 100, read / 100))


def judge_numbers(c: Cloze, reply: str) -> str:
    read = [float(x) for x in NUMBER_READ.findall(NOT_A_VALUE.sub(" ", reply))]
    if not read:
        return UNCLEAR
    for i, claimed in enumerate(c.numbers):
        if i < len(read) and not same_number(claimed, read[i]):
            return REFUTED
    return SUPPORTED if len(read) >= len(c.numbers) else UNCLEAR


def _stem(word: str) -> str:
    return word[:max(4, len(word) - 2)]


def judge_word(c: Cloze, reply: str) -> str:
    text = reply.lower()
    hits = [o for o in c.options if re.search(r"\b" + re.escape(_stem(o)), text)]
    if len(hits) != 1:
        return UNCLEAR
    return SUPPORTED if hits[0] == c.word else REFUTED


def combine(parts: list[str]) -> str:
    """Any part refuted -> REFUTED; every part supported -> SUPPORTED; else UNCLEAR."""
    if REFUTED in parts:
        return REFUTED
    return SUPPORTED if parts and all(p == SUPPORTED for p in parts) else UNCLEAR


def two_step(claim: str, evidence: list[Evidence], read) -> tuple[Verdict, list[str]]:
    """Run read-then-judge. `read(prompt)` returns Patram's reply text for the
    evidence (the caller passes the images). Returns the verdict and the
    readings, or None as the verdict when the claim has nothing to blank."""
    c = cloze(claim)
    if c.empty:
        return None, []
    parts, readings = [], []
    if c.numbers:
        reply = read(number_prompt(c, evidence))
        parts.append(judge_numbers(c, reply))
        readings.append(f"values read: {reply.strip()[:80]} (claim: {', '.join(c.numbers)})")
    if c.word:
        reply = read(word_prompt(c, evidence))
        parts.append(judge_word(c, reply))
        readings.append(f"word read: {reply.strip()[:40]} (claim: {c.word})")
    return Verdict(combine(parts), "; ".join(readings)), readings
