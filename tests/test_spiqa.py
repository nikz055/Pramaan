from pramaan.spiqa import normalize_kind, parse, split_of

RAW = {
    "2001.00001v1": {
        "paper_id": "2001.00001v1",
        "all_figures": {
            "2001.00001v1-Table1-1.png": {"caption": " Results ", "content_type": "table", "figure_type": "N/A"},
            "2001.00001v1-Figure1-1.png": {"caption": "Model", "content_type": "figure",
                                            "figure_type": "** Schematic."},
        },
        "qa": [{"question": "Which is best?", "answer": "Ours", "explanation": "...",
                "reference": "2001.00001v1-Table1-1.png"}],
    }
}


def test_normalize_kind_handles_noisy_labels():
    assert normalize_kind("table", "plot") == "table"
    assert normalize_kind("figure", "** Schematic.") == "schematic"
    assert normalize_kind("figure", '"plot"') == "plot"
    assert normalize_kind("figure", "photograph(s) and plot") == "plot"
    assert normalize_kind("figure", "** photograph(s)") == "photo"
    assert normalize_kind("figure", "Map.") == "other"
    assert normalize_kind("figure", "") == "other"


def test_split_is_deterministic_and_roughly_twenty_percent():
    ids = [f"{2000 + i}.0000{i % 10}v1" for i in range(500)]
    assert [split_of(i) for i in ids] == [split_of(i) for i in ids]
    dev = sum(split_of(i) == "dev" for i in ids)
    assert 60 <= dev <= 140


def test_parse_builds_elements_and_questions():
    elements, questions = parse(RAW)
    assert [e.element_id for e in elements] == ["2001.00001v1-Figure1-1.png", "2001.00001v1-Table1-1.png"]
    table = elements[1]
    assert table.caption == "Results" and table.kind == "table"
    assert table.image_path == "SPIQA_testA_Images/2001.00001v1/2001.00001v1-Table1-1.png"
    (q,) = questions
    assert q.question_id == "2001.00001v1#0" and q.reference == table.element_id
    assert q.split in {"dev", "test"}
