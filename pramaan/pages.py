"""Which PDF page holds each SPIQA figure or table.

SPIQA gives figure crops without page numbers. The papers are on arXiv (the
paper id is the arXiv id with its version), so each element's page is found by
searching the PDF's text layer for its caption:

  caption   the first words of the caption (after any "Figure 3:" label) occur
            on exactly one page, or on several but only one has the label
            right before them
  label     no caption match; the first page where the label appears as a
            caption would ("Figure 3:" / "Table II.") rather than as a mention
            ("Figure 3 shows")

Anything else stays unknown and is shown as "page unknown", never guessed.
"""
from __future__ import annotations

import re
import unicodedata

CAPTION_WORDS = 8          # words of the caption that must match in a row
MIN_CAPTION_WORDS = 4      # shorter captions fall back to the label
LABEL_GAP = 4              # words allowed between the label and the caption words

_ID_LABEL = re.compile(r"-(Figure|Table)([0-9]+|[IVXLC]+)-\d+\.png$")
_CAPTION_LABEL = re.compile(r"^\s*(figure|fig\.?|table)\s*([0-9]+|[ivxlc]+)\s*[:.|]?\s*", re.I)
_WORD = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    """NFKC (ligatures like 'ﬁ' -> 'fi'), lower case, words broken by a hyphen at a line end re-joined."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    return text.lower()


def words(text: str) -> list[str]:
    return _WORD.findall(normalize(text))


def label_of(element_id: str) -> tuple[str, str] | None:
    """('figure', '15') or ('table', 'ii') from an id like 1802.07222v1-Figure15-1.png."""
    m = _ID_LABEL.search(element_id)
    return (m.group(1).lower(), m.group(2).lower()) if m else None


def caption_words(caption: str) -> list[str]:
    return words(_CAPTION_LABEL.sub("", caption, count=1))[:CAPTION_WORDS]


def _find(seq: list[str], page: list[str]) -> list[int]:
    n = len(seq)
    return [i for i in range(len(page) - n + 1) if page[i:i + n] == seq]


def _label_before(page: list[str], at: int, label: tuple[str, str]) -> bool:
    kind, number = label
    names = ("figure", "fig") if kind == "figure" else ("table",)
    window = page[max(0, at - LABEL_GAP - 2):at]
    return any(window[i] in names and window[i + 1] == number for i in range(len(window) - 1))


def _label_as_caption(raw_page: str, label: tuple[str, str]) -> bool:
    kind, number = label
    name = r"(?:figure|fig\.?)" if kind == "figure" else r"table"
    return re.search(rf"(?:^|\n)\s*{name}\s*{re.escape(number)}\s*[:.|]", normalize(raw_page)) is not None


def locate(element_id: str, caption: str, page_texts: list[str]) -> tuple[int | None, str]:
    """(1-based page, method) or (None, reason)."""
    label = label_of(element_id)
    seq = caption_words(caption)
    if len(seq) >= MIN_CAPTION_WORDS:
        pages_words = [words(t) for t in page_texts]
        hits = [(p, at) for p, pw in enumerate(pages_words) for at in _find(seq, pw)]
        found = sorted({p for p, _ in hits})
        if len(found) == 1:
            return found[0] + 1, "caption"
        if len(found) > 1 and label:
            labelled = sorted({p for p, at in hits if _label_before(pages_words[p], at, label)})
            if len(labelled) == 1:
                return labelled[0] + 1, "caption"
            if len(labelled) > 1:
                return None, "ambiguous"
    if label:
        for p, text in enumerate(page_texts):
            if _label_as_caption(text, label):
                return p + 1, "label"
    return None, "not found"


def load(path) -> dict[str, int | None]:
    """element_id -> page (None when unknown), from scripts/locate_pages.py's output."""
    import json
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {r["element_id"]: r["page"] for r in rows}


def cite(el: dict) -> str:
    """'1603.00286v5 · Figure 3 · page 5' (or 'page unknown'), for showing a citation."""
    label = label_of(el["element_id"])
    name = f"{label[0].title()} {label[1].upper() if not label[1].isdigit() else label[1]}" if label else el["element_id"]
    page = el.get("page")
    return f"{el['paper_id']} · {name} · " + (f"page {page}" if page else "page unknown")
