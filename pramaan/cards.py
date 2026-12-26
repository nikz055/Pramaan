"""Evidence cards: Patram's structured reading of one figure or table.

A card turns an image into text that keyword and dense search can index and
that the answering step can quote: a table becomes Markdown, a chart becomes
JSON with its axes and values, a diagram becomes JSON with its parts, and a
photo gets a short description.

Generation is the slow part (about 10-12 tokens per second on a T4), so each
kind has a token cap, and finished cards are appended to a JSONL file that a
restarted run resumes from.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

# (prompt, max_new_tokens) per element kind. The chart and diagram prompts are
# the official Patram ones; the table prompt is the OCR 3.0 phrasing that
# passed the M1 smoke test (Markdown is shorter than HTML, so it is faster).
# Caps come from a 10-card trial on a T4 (26.5 s mean, 4 of 10 at the old caps):
# the start of a card (title, axes, headers, first rows) carries most of what
# search needs, wide tables can loop on empty cells, and photo descriptions
# ignore a length request, so the caps do the limiting.
CARD_PROMPTS = {
    "table": ("Give me this table as Markdown.", 512),
    "plot": ("Parse this chart image to JSON.", 384),
    "schematic": ("Parse this diagram to JSON.", 320),
    "photo": ("Describe this image in one sentence.", 48),
    "other": ("Describe this image in one sentence.", 48),
}

FENCE = re.compile(r"^```[a-z]*\s*|\s*```$")


def clean_text(text: str) -> str:
    """Card text for indexing and prompts: no code fences, whitespace collapsed
    (pretty-printed JSON is mostly indentation)."""
    return re.sub(r"\s+", " ", FENCE.sub("", text.strip())).strip()


@dataclass
class Card:
    element_id: str
    paper_id: str
    kind: str
    prompt: str
    text: str
    seconds: float
    new_tokens: int
    truncated: bool      # hit the token cap, so the card may be cut short


def prompt_for(kind: str) -> tuple[str, int]:
    return CARD_PROMPTS.get(kind, CARD_PROMPTS["other"])


def order_for_build(elements: list[dict]) -> list[dict]:
    """Dev papers first (so prompts can be checked early), then test papers;
    each paper's elements together, so a partial run covers whole papers."""
    return sorted(elements, key=lambda e: (e.get("split") != "dev", e["paper_id"], e["element_id"]))


def done_ids(path: Path) -> set[str]:
    """element_ids already in a cards file (for resuming)."""
    if not path.exists():
        return set()
    ids = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    ids.add(json.loads(line)["element_id"])
                except (json.JSONDecodeError, KeyError):
                    continue  # a line cut off by a crash; that element is redone
    return ids


def append(path: Path, card: Card) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(card), ensure_ascii=False) + "\n")
        f.flush()


def load_rows(path: Path):
    """Every complete JSON line of an append-only results file."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue   # a line cut off by a crash


def load(path: Path) -> dict[str, dict]:
    """element_id -> card, keeping the last card written for each element."""
    return {row["element_id"]: row for row in load_rows(path)}
