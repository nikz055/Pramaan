"""Ask a paper you upload (demo only; not part of any evaluation).

The 118 SPIQA papers come with figure crops and evidence cards made in
advance. An uploaded PDF has neither, and making cards for every figure would
take minutes, so this path works on whole pages instead:

  1. pypdfium2 renders each page and reads its text layer (no OCR).
  2. BM25 over the page texts picks a few candidate pages. A page without a
     text layer (a scan) is always a candidate, since search cannot see it.
  3. Patram looks at each candidate page and the share of "Yes" in its first
     reply token re-orders them (the same method as the A6 figure re-ranking).
  4. Patram answers from the best page, then from the best three if it said
     NOT FOUND, citing pages as [E1], [E2], ... Citations that do not name a
     page shown to it are dropped (answer.parse).

Answers cite page numbers. Nothing here has been measured: accuracy on
uploaded papers is unknown.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import answer, retrieve

MAX_PAGES = 40           # pages read from one upload
RENDER_SCALE = 1.4       # 72 dpi x 1.4: about 830 x 1180 pixels for an A4 page
CANDIDATES = 4           # pages Patram re-ranks
CASCADE = (1, 3)         # pages shown to Patram per answering try
PAGE_TEXT_CHARS = 1500   # text-layer characters sent with each page image

SCORE_PROMPT = (
    "(The image shows page {number} of a research paper.)\n\n"
    "Question: {question}\n\n"
    "Does this page show the information needed to answer the question? Answer Yes or No."
)


@dataclass
class Page:
    number: int          # 1-based, as printed by a PDF viewer
    text: str            # the PDF's own text layer; empty for a scanned page
    image: object = None  # PIL image of the rendered page


@dataclass
class Document:
    name: str
    pages: list[Page]
    total_pages: int     # pages in the file; more than len(pages) if it was cut at MAX_PAGES

    @property
    def truncated(self) -> bool:
        return self.total_pages > len(self.pages)


@dataclass
class PageAnswer:
    answer: str                      # empty when abstained
    pages: list[int]                 # cited page numbers, in citation order
    abstained: bool
    steps: list[str] = field(default_factory=list)


def read_pdf(path: str, max_pages: int = MAX_PAGES, scale: float = RENDER_SCALE, name: str = "") -> Document:
    """Render pages and read their text. Raises ValueError for a file that is
    not a readable PDF or has no pages."""
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as exc:
        raise ValueError(f"not a readable PDF ({exc})") from exc
    try:
        total = len(pdf)
        if total == 0:
            raise ValueError("the PDF has no pages")
        pages = []
        for i in range(min(total, max_pages)):
            page = pdf[i]
            text = page.get_textpage().get_text_range()
            image = page.render(scale=scale).to_pil().convert("RGB")
            pages.append(Page(i + 1, " ".join(text.split()), image))
        return Document(name or str(path), pages, total)
    finally:
        pdf.close()


def candidate_pages(doc: Document, question: str, k: int = CANDIDATES) -> list[int]:
    """Indices into doc.pages, best first: BM25 on the text layer; pages with no
    text are added after the matches, up to k pages in all."""
    with_text = [i for i, p in enumerate(doc.pages) if p.text.strip()]
    without = [i for i, p in enumerate(doc.pages) if not p.text.strip()]
    ranked = []
    if with_text:
        scores = retrieve.BM25([doc.pages[i].text for i in with_text]).scores(question)
        ranked = [with_text[j] for j in retrieve.rank(scores) if scores[j] > 0]
    return (ranked + without)[:k] or list(range(min(k, len(doc.pages))))


def score_prompt(page: Page, question: str) -> str:
    return SCORE_PROMPT.format(number=page.number, question=question.strip())


def answer_prompt(pages: list[Page], question: str, text_chars: int = PAGE_TEXT_CHARS) -> str:
    """Pages numbered [E1], [E2], ... in the order their images are passed."""
    parts = []
    for i, p in enumerate(pages, 1):
        lines = [f"[E{i}] Page {p.number} of the paper (image {i} shows this page)."]
        if p.text.strip():
            text = p.text.strip()
            lines.append("Text layer: " + (text[:text_chars] + " ..." if len(text) > text_chars else text))
        parts.append("\n".join(lines))
    return ("Evidence:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question.strip()}\n\n"
            + answer.STYLES[answer.DEFAULT_STYLE])


def ask(doc: Document, question: str, score, generate, k: int = CANDIDATES,
        cascade: tuple[int, ...] = CASCADE) -> PageAnswer:
    """score(prompt, image) -> (p_yes, seconds); generate(prompt, images) -> (text, seconds).
    Both are Patram calls in the app (see Pramaan.ask_pdf) and fakes in the tests."""
    cands = candidate_pages(doc, question, k)
    steps = [f"Search picked pages {', '.join(str(doc.pages[i].number) for i in cands)}"
             + (f" (first {len(doc.pages)} of {doc.total_pages} pages read)" if doc.truncated else "")]
    yes, spent = {}, 0.0
    for i in cands:
        yes[i], seconds = score(score_prompt(doc.pages[i], question), doc.pages[i].image)
        spent += seconds
    order = sorted(cands, key=lambda i: -yes[i])   # stable: ties keep the search order
    steps.append("Patram re-ranked them: " + ", ".join(f"p.{doc.pages[i].number} {yes[i]:.2f}" for i in order)
                 + f" ({spent:.1f} s)")
    parsed = None
    for n in cascade:
        shown = [doc.pages[i] for i in order[:n]]
        evidence = [answer.Evidence(f"page {p.number}", f"Page {p.number}", "", True) for p in shown]
        text, seconds = generate(answer_prompt(shown, question), [p.image for p in shown])
        parsed = answer.parse(text, evidence)
        if answer.refuses(text):
            parsed = answer.Parsed("", [], True)
        steps.append(f"best {len(shown)} page(s): {'NOT FOUND' if parsed.abstained else 'answered'} "
                     f"({seconds:.1f} s)")
        if not parsed.abstained:
            cited = [int(e.split()[1]) for e in parsed.cited]
            if not cited:
                cited = [shown[0].number]
                steps.append(f"no page cited; showing page {cited[0]}, the best page it was shown")
            return PageAnswer(parsed.answer, cited, False, steps)
        if n >= len(order):
            break
    return PageAnswer("", [], True, steps)
