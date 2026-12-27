from pramaan import pages


def test_label_of_element_ids():
    assert pages.label_of("1802.07222v1-Figure15-1.png") == ("figure", "15")
    assert pages.label_of("1709.1-TableII-1.png") == ("table", "ii")
    assert pages.label_of("odd-name.png") is None


def test_caption_words_drop_the_label_and_fix_ligatures_and_hyphens():
    assert pages.caption_words("Fig. 3 Solid boxes represent the value") == ["solid", "boxes", "represent", "the",
                                                                         "value"]
    assert pages.words("de\ufb01ned allo-\ncation") == ["defined", "allocation"]


def test_locate_by_caption_on_one_page():
    texts = ["Intro text.", "Figure 2: Overview of the 007 architecture with agents and a central analysis."]
    assert pages.locate("p-Figure2-1.png", "Overview of the 007 architecture with agents", texts) == (2, "caption")


def test_repeated_caption_words_resolved_by_the_label():
    cap = "Accuracy of all models on the test set"
    texts = ["As Table 1 reports, accuracy of all models on the test set improves.",
             "Table 3: Accuracy of all models on the test set (higher is better).",
             "Table 1: Accuracy of all models on the test set."]
    assert pages.locate("p-Table3-1.png", cap, texts) == (2, "caption")


def test_short_caption_falls_back_to_the_label_as_a_caption_not_a_mention():
    texts = ["Figure 4 shows the loss.", "results\nFigure 4: Loss.\nmore text"]
    assert pages.locate("p-Figure4-1.png", "Loss.", texts) == (2, "label")


def test_unknown_stays_unknown():
    assert pages.locate("p-Figure9-1.png", "Something that is nowhere at all here", ["a b c"]) == (None, "not found")
    texts = ["Figure 1: same words appear here twice", "Figure 1: same words appear here twice"]
    assert pages.locate("p-Figure1-1.png", "same words appear here twice", texts) == (None, "ambiguous")


def test_load_and_cite(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text('{"element_id": "a-Figure3-1.png", "page": 5, "method": "caption"}\n'
                    '{"element_id": "a-TableII-1.png", "page": null, "method": "not found"}\n', encoding="utf-8")
    got = pages.load(path)
    assert got == {"a-Figure3-1.png": 5, "a-TableII-1.png": None} and pages.load(tmp_path / "none") == {}
    assert pages.cite({"element_id": "a-Figure3-1.png", "paper_id": "a", "page": 5}) == "a · Figure 3 · page 5"
    assert pages.cite({"element_id": "a-TableII-1.png", "paper_id": "a", "page": None}) == "a · Table II · page unknown"
