"""Turn a paper's LaTeX-derived text into retrievable prose chunks.

Each chunk keeps the section it came from, so an answer can cite
"paper, section". Figure and table environments are removed from the prose:
SPIQA's text still holds the raw LaTeX of every table, which a real PDF text
layer would not give, and keeping it would let the text baseline read tables
from perfect source instead of from the page. Figures and tables are
represented only by their captions and, later, Patram's evidence cards.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SECTION = re.compile(r"\\(sub)*section\*?\{([^}]*)\}")
FLOAT_ENV = re.compile(
    r"\\begin\{(figure|table|wrapfigure|wraptable|sidewaystable|algorithm|tabular|tabularx)\*?\}"
    r".*?\\end\{\1\*?\}",
    re.DOTALL)
# Most SPIQA texts were extracted from HTML and carry no \section markers; their
# paragraphs get this label and are cited by chunk number instead.
NO_SECTION = "Body"
COMMENT = re.compile(r"(?<!\\)%.*")
CITE = re.compile(r"~?\\(cite|citep|citet|citealp)\w*(\[[^\]]*\])?\{[^}]*\}")
LABEL = re.compile(r"\\label\{[^}]*\}")
REF = re.compile(r"~?\\(eqref|autoref|cref|Cref|ref)\{[^}]*\}")
FOOTNOTE = re.compile(r"\\footnote\{([^{}]*)\}")
SPACES = re.compile(r"[ \t]+")


@dataclass
class Chunk:
    chunk_id: str        # "<paper_id>:t<index>"
    paper_id: str
    section: str
    text: str


def clean(text: str) -> str:
    """Remove float environments, comments, citations and labels; keep math."""
    text = FLOAT_ENV.sub(" ", text)
    text = COMMENT.sub("", text)
    text = CITE.sub(" [cite]", text)
    text = LABEL.sub("", text)
    text = REF.sub(" [ref]", text)
    text = FOOTNOTE.sub(r" (\1)", text)
    return text


def paragraphs(text: str):
    """Yield (section title, paragraph) pairs in reading order."""
    section = NO_SECTION
    for block in re.split(r"\n\s*\n", clean(text)):
        heading = SECTION.search(block)
        if heading:
            section = heading.group(2).strip() or section
            block = SECTION.sub("", block)
        block = SPACES.sub(" ", block.replace("\n", " ")).strip()
        if block:
            yield section, block


def chunk(paper_id: str, text: str, min_words: int = 60, max_words: int = 220) -> list[Chunk]:
    """Group consecutive paragraphs of the same section into chunks of roughly
    min_words..max_words words. A paragraph longer than max_words is kept
    whole rather than cut mid-sentence."""
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_section = None

    def flush():
        if buf:
            chunks.append(Chunk(f"{paper_id}:t{len(chunks)}", paper_id, buf_section, " ".join(buf)))
            buf.clear()

    for section, para in paragraphs(text):
        words = len(para.split())
        current = sum(len(p.split()) for p in buf)
        if buf and (section != buf_section or current >= min_words or current + words > max_words):
            flush()
        if not buf:
            buf_section = section
        buf.append(para)
    flush()
    return chunks
