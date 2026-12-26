"""Pramaan demo: ask the 118 SPIQA papers a question, in English, Hindi or
Malayalam, and see the figure or table the answer comes from.

    python app.py            # on a GPU (Kaggle 2xT4), after prepare_spiqa.py and build_cards.py

Prints a public gradio.live link (share=True) because Kaggle has no open port.
Gradio is pinned below 6: Patram needs transformers 4.57.6, which needs
huggingface-hub < 1.0, and Gradio 6 needs huggingface-hub >= 1.16.
"""
from __future__ import annotations

from pathlib import Path

import gradio as gr
from PIL import Image

from pramaan.pipeline import Pramaan

LANGS = {"English": "en", "हिन्दी (Hindi)": "hi", "മലയാളം (Malayalam)": "ml"}
EXAMPLES = [
    ["Which model has the highest BLEU score on the EN-IT task?", "English"],
    ["What does the ReOrth layer do?", "English"],
    ["EN-IT कार्य पर किस मॉडल का BLEU स्कोर सबसे अधिक है?", "हिन्दी (Hindi)"],
]

system = Pramaan()
system.load_models()


def run(question: str, language: str):
    if not question.strip():
        return "Ask a question about the papers.", [], "", ""
    r = system.ask(question, LANGS[language])
    gallery = [(Image.open(system.data_dir / c["image_path"]), f"{c['paper_id']} · {c['caption'][:120]}")
               for c in r.cited]
    cards = "\n\n".join(f"**{c['element_id']}** ({c['kind']})\n\n```\n{c['card'][:1500]}\n```" for c in r.cited)
    trace = f"Question in English: {r.question_en}\n" + "\n".join(r.steps)
    if r.answer_en and r.answer_en != r.answer:
        trace += f"\nEnglish answer: {r.answer_en}"
    return r.answer, gallery, cards, trace


with gr.Blocks(title="Pramaan") as demo:
    gr.Markdown("# Pramaan\nAnswers from research papers that show their evidence. "
                "Built on BharatGen's Patram 1.5. Corpus: SPIQA test-A (118 papers, CC-BY-4.0).")
    with gr.Row():
        question = gr.Textbox(label="Question", scale=4)
        language = gr.Dropdown(list(LANGS), value="English", label="Language", scale=1)
    ask = gr.Button("Ask", variant="primary")
    answer_box = gr.Markdown()
    evidence = gr.Gallery(label="Evidence (the figure or table the answer cites)", height=360)
    with gr.Accordion("What Patram read (evidence cards)", open=False):
        cards_box = gr.Markdown()
    with gr.Accordion("How the answer was found", open=False):
        trace_box = gr.Textbox(lines=5, show_label=False)
    gr.Examples(EXAMPLES, [question, language])
    ask.click(run, [question, language], [answer_box, evidence, cards_box, trace_box])
    question.submit(run, [question, language], [answer_box, evidence, cards_box, trace_box])

if __name__ == "__main__":
    demo.launch(share=True)
