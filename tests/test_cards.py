from pramaan.cards import CARD_PROMPTS, Card, append, done_ids, load, order_for_build, prompt_for
from pramaan.spiqa import KINDS


def test_every_kind_has_a_prompt():
    for kind in KINDS:
        prompt, cap = prompt_for(kind)
        assert prompt and cap > 0
    assert prompt_for("unknown") == CARD_PROMPTS["other"]


def test_build_order_puts_dev_first_and_keeps_papers_together():
    elements = [
        {"element_id": "b-2", "paper_id": "b", "split": "test"},
        {"element_id": "a-1", "paper_id": "a", "split": "test"},
        {"element_id": "c-1", "paper_id": "c", "split": "dev"},
        {"element_id": "b-1", "paper_id": "b", "split": "test"},
    ]
    assert [e["element_id"] for e in order_for_build(elements)] == ["c-1", "a-1", "b-1", "b-2"]


def card(eid, text="x"):
    return Card(eid, "p", "table", "prompt", text, 1.0, 5, False)


def test_resume_skips_done_and_survives_a_cut_off_line(tmp_path):
    path = tmp_path / "cards.jsonl"
    assert done_ids(path) == set()
    append(path, card("e1"))
    append(path, card("e2"))
    with path.open("a", encoding="utf-8") as f:
        f.write('{"element_id": "e3", "text": "cut of')   # crash mid-write
    assert done_ids(path) == {"e1", "e2"}


def test_load_keeps_last_card_per_element(tmp_path):
    path = tmp_path / "cards.jsonl"
    append(path, card("e1", "old"))
    append(path, card("e1", "new"))
    assert load(path)["e1"]["text"] == "new"


def test_clean_text_strips_fences_and_indentation():
    from pramaan.cards import clean_text
    assert clean_text('```json\n{\n  "a": 1,\n  "b": [2, 3]\n}\n```') == '{ "a": 1, "b": [2, 3] }'
    assert clean_text("| a | b |\n|---|---|") == "| a | b | |---|---|"
