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
