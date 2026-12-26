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
