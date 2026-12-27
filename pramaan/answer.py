"""Answering: Patram answers from retrieved evidence, cites it, or abstains.

Evidence is numbered [E1], [E2], ... in the prompt. Patram must cite the
numbers it used, or reply exactly NOT FOUND when the evidence does not answer
the question. The parser turns the reply into (answer, cited evidence,
abstained).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

ABSTAIN = "NOT FOUND"
CITE = re.compile(r"\[E(\d+)\]")

# Answer instructions, chosen on dev questions only (scripts/tune_prompt.py).
# "strict" was the first wording; on a smoke test Patram replied NOT FOUND even
# when given the right figure's image.
STYLES = {
    "strict": (
        "Answer the question using only the evidence above. "
        "Answer in one or two sentences and cite the evidence you used, like [E1]. "
        f"If the evidence does not contain the answer, reply exactly: {ABSTAIN}"
    ),
    "lenient": (
        "Answer the question in one or two sentences, using what the images show as well as the "
        "text, and cite the evidence you used, like [E1]. "
        f"Reply exactly {ABSTAIN} only if none of the evidence is about what the question asks."
    ),
    "direct": (
        "Answer in one or two sentences and cite the evidence, like [E1]. "
        f"If the evidence is about a different topic, reply {ABSTAIN}."
    ),
}
DEFAULT_STYLE = "direct"   # dev tuning, see docs/RESULTS.md
INSTRUCTIONS = STYLES["strict"]


@dataclass
class Evidence:
    element_id: str
    caption: str
    card: str = ""          # Patram's structured reading (empty if not used)
    with_image: bool = False


@dataclass
class Parsed:
    answer: str
    cited: list[str]        # element_ids, in citation order, no repeats
    abstained: bool


def build_prompt(question: str, evidence: list[Evidence], card_chars: int = 2500,
                 style: str = DEFAULT_STYLE) -> str:
    """The text part of the prompt. Images, if any, are passed separately in
    the order of the evidence items that have with_image=True."""
    parts = []
    image_no = 0
    for i, ev in enumerate(evidence, 1):
        lines = [f"[E{i}] Caption: {ev.caption.strip()}"]
        if ev.with_image:
            image_no += 1
            lines.append(f"(Image {image_no} shows this figure or table.)")
        if ev.card:
            card = ev.card.strip()
            if len(card) > card_chars:
                card = card[:card_chars] + " ..."
            lines.append(f"Content: {card}")
        parts.append("\n".join(lines))
    return "Evidence:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question.strip()}\n\n{STYLES[style]}"


def refuses(reply: str) -> bool:
    """A reply that begins with NOT FOUND, however long ("NOT FOUND. The evidence only shows ...").
    Used by the demo; the evaluation scores with parse() as it was when the runs were made."""
    return reply.strip().upper().startswith(ABSTAIN)


def parse(reply: str, evidence: list[Evidence]) -> Parsed:
    text = reply.strip()
    if ABSTAIN.lower() in text.lower() and len(text) < 40:
        return Parsed(answer="", cited=[], abstained=True)
    cited = []
    for m in CITE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= len(evidence) and evidence[n - 1].element_id not in cited:
            cited.append(evidence[n - 1].element_id)
    answer = re.sub(r"\s*\[E\d+\]", "", text).strip()
    return Parsed(answer=answer, cited=cited, abstained=False)
