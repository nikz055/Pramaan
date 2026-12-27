from pramaan.answer import ABSTAIN, STYLES, Evidence, build_prompt, parse
from pramaan.textmetrics import rouge_l, token_f1

EV = [Evidence("p-Table1", "Results on MNIST.", "| model | acc |\n| ours | 99.1 |"),
      Evidence("p-Figure2", "Training loss.", "", with_image=True)]


def test_prompt_numbers_evidence_and_marks_images():
    prompt = build_prompt("What accuracy does ours reach?", EV)
    assert "[E1] Caption: Results on MNIST." in prompt and "[E2] Caption: Training loss." in prompt
    assert "(Image 1 shows this figure or table.)" in prompt
    assert "Content: | model | acc |" in prompt and ABSTAIN in prompt


def test_long_cards_are_cut():
    prompt = build_prompt("q", [Evidence("x", "c", "a" * 5000)], card_chars=100)
    assert "a" * 100 + " ..." in prompt and "a" * 101 not in prompt


def test_parse_citations_and_abstention():
    p = parse("Ours reaches 99.1% accuracy [E1], better than the loss curve suggests [E2][E1].", EV)
    assert p.cited == ["p-Table1", "p-Figure2"] and not p.abstained
    assert "[E" not in p.answer
    assert parse("NOT FOUND", EV).abstained
    assert parse("Not found.", EV).abstained
    assert parse("The answer is 5 [E9].", EV).cited == []


def test_text_metrics():
    assert token_f1("the model reaches 99.1", "model reaches 99.1") > 0.8
    assert token_f1("", "x") == 0.0 and token_f1("a b", "c d") == 0.0
    assert rouge_l("a b c d", "a c d") > rouge_l("d c b a", "a c d")
    assert rouge_l("same words", "same words") == 1.0


def test_cascade_stops_at_first_answer():
    import importlib.util
    import pathlib
    spec = importlib.util.spec_from_file_location("ea", pathlib.Path("scripts/eval_answers.py"))
    ea = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ea)
    base = {"question_id": "q1", "answer": "", "cited": [], "gold_answer": "x", "reference": "r"}
    rows = [{**base, "variant": "top1/image+card", "abstained": True},
            {**base, "variant": "top3/cards+image1", "abstained": False, "answer": "x"},
            {**base, "variant": "top6/cards", "abstained": False, "answer": "y"},
            {**base, "question_id": "q2", "variant": "top1/image+card", "abstained": False}]
    out = ea.cascade_rows(rows)
    assert len(out) == 1 and out[0]["calls"] == 2 and out[0]["answer"] == "x"


def test_every_style_offers_abstention():
    for style, text in STYLES.items():
        assert ABSTAIN in text and ABSTAIN in build_prompt("q", EV, style=style)
