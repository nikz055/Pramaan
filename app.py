"""Pramaan demo, three modes over the 118 SPIQA papers:

  Ask              a question in English, Hindi or Malayalam -> a cited answer, or "not found"
  Check a claim    one sentence -> SUPPORTED / REFUTED / UNCLEAR, with the figure it was checked on
  Audit a summary  a paragraph (an abstract, a reel script, a post) -> every result claim checked
  Your own paper   upload a PDF, ask about it -> an answer citing page numbers (demo only, not evaluated)

    python app.py            # on a GPU (Kaggle 2xT4), after prepare_spiqa.py and build_cards.py

Prints a public gradio.live link (share=True) because Kaggle has no open port.
Gradio is pinned below 6: Patram needs transformers 4.57.6, which needs
huggingface-hub < 1.0, and Gradio 6 needs huggingface-hub >= 1.16.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import gradio as gr
from PIL import Image

from pramaan import claims, uploaded
from pramaan.pages import cite
from pramaan.pipeline import Pramaan

LANGS = {"English": "en", "हिन्दी (Hindi)": "hi", "മലയാളം (Malayalam)": "ml"}
ANY = "Any paper"
MARK = {"SUPPORTED": "✅ Supported", "REFUTED": "❌ Refuted", "UNCLEAR": "❔ Unclear: the figure does not settle it"}
ASK_EXAMPLES = [
    ["Which model has the highest BLEU score on the EN-IT task?", "English"],
    ["What does the ReOrth layer do?", "English"],
    ["संयुक्त प्रशिक्षण से AP कितना बढ़ता है?", "हिन्दी (Hindi)"],
]

system = Pramaan()
if not system.cards:
    raise SystemExit("results/cards.jsonl is missing: put the GPU run's cards there before starting the demo.")
if not any(e["page"] for e in system.elements):
    print("WARNING: results/element_pages.jsonl is missing; every citation will say 'page unknown'.")
system.load_models()
GPU = threading.Lock()   # one Patram call at a time across all tabs and visitors


def cell(text: str) -> str:
    """Safe inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def guarded(fn):
    """Run one request on the GPU at a time; show a failure as a failure."""
    def run(*args):
        import torch

        with GPU:
            try:
                return fn(*args)
            except RuntimeError as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                    msg = "Out of GPU memory on this request. Try again, or ask about fewer pages."
                else:
                    msg = f"Error: {exc}"
                n_out = {"run_ask": 4, "run_check": 3, "run_audit": 2, "run_pdf": 3}[fn.__name__]
                return (msg, *[[] if i == 0 else "" for i in range(n_out - 1)])
    run.__name__ = fn.__name__
    return run
PAPERS = [ANY] + sorted({e["paper_id"] for e in system.elements})


def claim_examples() -> tuple[list[list[str]], list[list[str]]]:
    """From the papers themselves: a true sentence and its planted twin, and a
    two-sentence summary of one paper with one planted error."""
    chunks = [json.loads(line) for line in Path("data/processed/chunks.jsonl").open(encoding="utf-8")]
    built = claims.build(claims.mine(system.elements, chunks), 40, seed=1)
    pairs = [built[i:i + 2] for i in range(0, len(built), 2)]
    pairs.sort(key=lambda p: p[0]["perturbation"] != "number")
    check = [[c["claim"], c["paper_id"]] for c in pairs[0]] if pairs else []
    by_paper: dict[str, list] = {}
    for p in pairs:
        by_paper.setdefault(p[0]["paper_id"], []).append(p)
    audit = [[f"{ps[0][0]['claim']} {ps[1][1]['claim']}", pid]
             for pid, ps in by_paper.items() if len(ps) >= 2][:1]
    return check, audit


CHECK_EXAMPLES, AUDIT_EXAMPLES = claim_examples()


def show(el: dict | None):
    if not el:
        return []
    return [(Image.open(system.data_dir / el["image_path"]), f"{cite(el)} · {el['caption'][:100]}")]


@guarded
def run_ask(question: str, language: str):
    if not question.strip():
        return "Ask a question about the papers.", [], "", ""
    r = system.ask(question, LANGS[language])
    sources = "; ".join(cite(c) for c in r.cited)
    shown = f"{r.answer}\n\n**Source:** {sources}" if sources else r.answer
    gallery = [g for c in r.cited for g in show(c)]
    cards = "\n\n".join(f"**{cite(c)}** ({c['kind']})\n\n```\n{c['card'][:1500]}\n```" for c in r.cited)
    trace = f"Question in English: {r.question_en}\n" + "\n".join(r.steps)
    if r.answer_en and r.answer_en != r.answer:
        trace += f"\nEnglish answer: {r.answer_en}"
    return shown, gallery, cards, trace


@guarded
def run_check(claim: str, paper: str):
    if not claim.strip():
        return "Paste a claim about a result.", [], ""
    c = system.check(claim, None if paper == ANY else paper)
    where = f"\n\n**Checked on:** {cite(c.evidence)}" if c.evidence else ""
    return f"### {MARK[c.verdict]}\n\n{c.reason}{where}", show(c.evidence), "\n".join(c.steps)


@guarded
def run_audit(paragraph: str, paper: str):
    if not paragraph.strip():
        return "Paste a summary, abstract or post about one of the papers.", []
    results = system.audit(paragraph, None if paper == ANY else paper)
    if not results:
        return "No sentence in this text states a result that a figure could show.", []
    rows = [f"| {i} | {cell(r.claim[:160])} | {MARK[r.verdict].split(':')[0]} | {cell(r.reason[:160])} | "
            f"{cite(r.evidence) if r.evidence else '-'} |" for i, r in enumerate(results, 1)]
    counts = {v: sum(r.verdict == v for r in results) for v in MARK}
    head = (f"**{len(results)} claims checked:** {counts['SUPPORTED']} supported, "
            f"{counts['REFUTED']} refuted, {counts['UNCLEAR']} unclear.\n\n")
    table = "| # | Claim | Verdict | What Patram read | Checked on |\n|---|---|---|---|---|\n" + "\n".join(rows)
    gallery = [g for r in results if r.verdict == "REFUTED" for g in show(r.evidence)]
    return head + table, gallery


_uploads: dict[str, uploaded.Document] = {}


@guarded
def run_pdf(path: str | None, question: str, language: str):
    if not path:
        return "Upload a PDF first.", [], ""
    if not question.strip():
        return "Ask a question about the uploaded paper.", [], ""
    if path not in _uploads:
        try:
            _uploads[path] = uploaded.read_pdf(path, name=Path(path).name)
        except ValueError as exc:
            return f"Could not read this file: {exc}", [], ""
    doc = _uploads[path]
    shown, r, q_en = system.ask_pdf(doc, question, LANGS[language])
    by_number = {p.number: p for p in doc.pages}
    pages = ", ".join(str(n) for n in r.pages)
    text = shown if r.abstained else f"{shown}\n\n**Pages cited:** {pages}"
    gallery = [(by_number[n].image, f"{doc.name} · page {n}") for n in r.pages]
    return text, gallery, f"Question in English: {q_en}\n" + "\n".join(r.steps)


with gr.Blocks(title="Pramaan") as demo:
    gr.Markdown("# Pramaan\nResearch answers that show their evidence, and claims checked against the "
                "paper's own figures. Built on BharatGen's Patram 1.5. "
                "Corpus: SPIQA test-A (118 papers, CC-BY-4.0).")
    with gr.Tab("Ask"):
        with gr.Row():
            question = gr.Textbox(label="Question", scale=4)
            language = gr.Dropdown(list(LANGS), value="English", label="Language", scale=1)
        ask = gr.Button("Ask", variant="primary")
        answer_box = gr.Markdown()
        evidence = gr.Gallery(label="Evidence (the figure or table the answer cites)", height=360, object_fit="contain")
        with gr.Accordion("What Patram read (evidence cards)", open=False):
            cards_box = gr.Markdown()
        with gr.Accordion("How the answer was found", open=False):
            trace_box = gr.Textbox(lines=5, show_label=False)
        gr.Examples(ASK_EXAMPLES, [question, language])
        outs = [answer_box, evidence, cards_box, trace_box]
        ask.click(run_ask, [question, language], outs)
        question.submit(run_ask, [question, language], outs)

    with gr.Tab("Check a claim"):
        with gr.Row():
            claim = gr.Textbox(label="Claim (one sentence about a result)", scale=4)
            paper = gr.Dropdown(PAPERS, value=ANY, label="Paper", scale=1)
        check = gr.Button("Check", variant="primary")
        verdict_box = gr.Markdown()
        check_fig = gr.Gallery(label="Checked against", height=360, object_fit="contain")
        with gr.Accordion("Figures tried", open=False):
            check_trace = gr.Textbox(lines=3, show_label=False)
        if CHECK_EXAMPLES:
            gr.Examples(CHECK_EXAMPLES, [claim, paper],
                        label="A sentence from a paper, and the same sentence with one number or word changed")
        check.click(run_check, [claim, paper], [verdict_box, check_fig, check_trace])

    with gr.Tab("Audit a summary"):
        with gr.Row():
            paragraph = gr.Textbox(label="Summary, abstract, reel script or post", lines=5, scale=4)
            audit_paper = gr.Dropdown(PAPERS, value=ANY, label="Paper", scale=1)
        audit = gr.Button("Audit", variant="primary")
        audit_box = gr.Markdown()
        audit_figs = gr.Gallery(label="Figures behind the refuted claims", height=300, object_fit="contain")
        if AUDIT_EXAMPLES:
            gr.Examples(AUDIT_EXAMPLES, [paragraph, audit_paper])
        audit.click(run_audit, [paragraph, audit_paper], [audit_box, audit_figs])

    with gr.Tab("Your own paper"):
        gr.Markdown("Upload a research paper (PDF, text layer read, first 40 pages). Patram looks at the "
                    "pages search picks and answers with page numbers. **Demo only: accuracy on uploaded "
                    "papers has not been measured.**")
        with gr.Row():
            pdf = gr.File(label="Paper (PDF)", file_types=[".pdf"], type="filepath", scale=2)
            with gr.Column(scale=3):
                pdf_question = gr.Textbox(label="Question")
                pdf_language = gr.Dropdown(list(LANGS), value="English", label="Language")
        pdf_ask = gr.Button("Ask", variant="primary")
        pdf_answer = gr.Markdown()
        pdf_pages = gr.Gallery(label="Pages cited", height=420, object_fit="contain")
        with gr.Accordion("How the answer was found", open=False):
            pdf_trace = gr.Textbox(lines=5, show_label=False)
        pdf_outs = [pdf_answer, pdf_pages, pdf_trace]
        pdf_ask.click(run_pdf, [pdf, pdf_question, pdf_language], pdf_outs)
        pdf_question.submit(run_pdf, [pdf, pdf_question, pdf_language], pdf_outs)

if __name__ == "__main__":
    demo.launch(share=True)
