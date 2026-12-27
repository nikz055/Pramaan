import json

from pramaan.pipeline import Pramaan


def write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_search_uses_captions_and_cards_and_can_stay_in_one_paper(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    write(processed / "elements.jsonl", [
        {"element_id": "a-Table1", "paper_id": "a", "caption": "Translation results.", "kind": "table", "image_path": "x"},
        {"element_id": "b-Figure1", "paper_id": "b", "caption": "Loss curves.", "kind": "plot", "image_path": "y"},
        {"element_id": "b-Table2", "paper_id": "b", "caption": "Ablation.", "kind": "table", "image_path": "z"},
    ])
    cards = tmp_path / "cards.jsonl"
    write(cards, [{"element_id": "b-Table2", "text": "```markdown\n| Nematus | BLEU 23.8 |\n```"}])
    system = Pramaan(processed=processed, cards_path=cards, translate_questions=False)
    assert system.search("Nematus BLEU")[0] == "b-Table2"         # found through the card only
    assert system.search("translation results")[0] == "a-Table1"  # found through the caption
    assert all(e.startswith("b-") for e in system.search("results", paper_id="b"))
    assert system.card("b-Table2") == "| Nematus | BLEU 23.8 |"


def test_check_widens_on_unclear_and_audit_keeps_result_sentences(tmp_path, monkeypatch):
    from PIL import Image

    from pramaan import patram

    processed = tmp_path / "processed"
    processed.mkdir()
    write(processed / "elements.jsonl", [
        {"element_id": "b-Figure1", "paper_id": "b", "caption": "Accuracy curves over epochs.", "kind": "plot",
         "image_path": "f.png"},
        {"element_id": "b-Table2", "paper_id": "b", "caption": "Accuracy of all models.", "kind": "table",
         "image_path": "t.png"},
    ])
    for name in ("f.png", "t.png"):
        Image.new("RGB", (4, 4)).save(tmp_path / name)
    replies = iter(["UNCLEAR. This plot shows loss.", "REFUTED. The table shows 68.2."])

    class Reply:
        def __init__(self, text):
            self.text, self.seconds = text, 0.1

    monkeypatch.setattr(patram, "ask", lambda *a, **k: Reply(next(replies)))
    system = Pramaan(data_dir=tmp_path, processed=processed, cards_path=tmp_path / "none.jsonl",
                     translate_questions=False)
    c = system.check("Accuracy of our model reaches 85.3% (Table 2).", paper_id="b", method="onestep")
    assert c.verdict == "REFUTED" and c.reason == "The table shows 68.2."
    assert len(c.steps) == 2 and c.evidence["element_id"] in {"b-Figure1", "b-Table2"}

    replies = iter(["UNCLEAR", "68.2"])               # read, then judge: blanked number read as 68.2
    monkeypatch.setattr(patram, "ask", lambda *a, **k: Reply(next(replies)))
    c = system.check("Accuracy of our model reaches 85.3% (Table 2).", paper_id="b")
    assert c.verdict == "REFUTED" and "68.2" in c.reason and "85.3" in c.reason and len(c.steps) == 2

    monkeypatch.setattr(patram, "ask", lambda *a, **k: Reply("higher"))
    out = system.audit("We study ranking. Our model has higher accuracy than BERT. Thanks to all.", paper_id="b")
    assert [r.claim for r in out] == ["Our model has higher accuracy than BERT."]


def test_ask_pdf_translates_in_and_out_and_uses_patram(tmp_path, monkeypatch):
    from pramaan import patram, uploaded

    processed = tmp_path / "processed"
    processed.mkdir()
    write(processed / "elements.jsonl", [{"element_id": "a-T1", "paper_id": "a", "caption": "c", "kind": "table",
                                          "image_path": "x"}])
    system = Pramaan(processed=processed, cards_path=tmp_path / "none.jsonl", translate_questions=False)

    class Translator:
        def translate(self, texts, src, tgt):
            return [f"{tgt}:{t}" for t in texts]

    class Reply:
        text, seconds = "Page two says 5 [E1].", 0.1

    class Score:
        p_yes, seconds = 0.8, 0.1

    system.translator = Translator()
    monkeypatch.setattr(patram, "ask", lambda *a, **k: Reply())
    monkeypatch.setattr(patram, "yes_probability", lambda *a, **k: Score())
    doc = uploaded.Document("d", [uploaded.Page(1, "intro", "i1"), uploaded.Page(2, "en:Frage results", "i2")], 2)
    shown, result, q_en = system.ask_pdf(doc, "Frage", "hi")
    assert q_en == "en:Frage" and result.pages == [2] and shown == "hi:Page two says 5."


def test_long_not_found_is_an_abstention_and_missing_translator_is_an_error(tmp_path, monkeypatch):
    import pytest
    from PIL import Image

    from pramaan import answer, patram

    assert answer.refuses("NOT FOUND. The evidence only shows loss curves.") and not answer.refuses("It is 3.")
    processed = tmp_path / "processed"
    processed.mkdir()
    write(processed / "elements.jsonl", [{"element_id": "a-Table1-1.png", "paper_id": "a", "caption": "BLEU scores",
                                          "kind": "table", "image_path": "t.png"}])
    Image.new("RGB", (4, 4)).save(tmp_path / "t.png")

    class Reply:
        text, seconds = "NOT FOUND. The evidence only shows loss curves for training.", 0.1

    monkeypatch.setattr(patram, "ask", lambda *a, **k: Reply())
    system = Pramaan(data_dir=tmp_path, processed=processed, cards_path=tmp_path / "none.jsonl",
                     translate_questions=False, rerank_k=0)
    r = system.ask("BLEU score?")
    assert r.abstained and r.cited == [] and r.answer == "Not found in these papers."
    with pytest.raises(RuntimeError):
        system.ask("BLEU स्कोर?", "hi")
