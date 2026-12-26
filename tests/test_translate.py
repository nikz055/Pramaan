from pramaan.translate import mask, preserved, protected_spans, unmask


def test_mask_round_trip_keeps_numbers_terms_and_citations():
    text = "ResNet-50 reaches 76.1% top-1 on ImageNet, 2.3 BLEU above $\\alpha=0.5$ [E1]."
    masked, slots = mask(text)
    assert "76.1%" not in masked and "ResNet-50" not in masked and "[E1]" not in masked
    assert "BLEU" in slots and "76.1%" in slots and "$\\alpha=0.5$" in slots
    assert unmask(masked, slots) == text


def test_unmask_tolerates_spacing_changes_and_unknown_ids():
    masked, slots = mask("Accuracy is 91.2")
    mangled = masked.replace("<ID100>", "< ID 100 >")
    assert unmask(mangled, slots) == "Accuracy is 91.2"
    assert unmask("keep <ID3> as is", slots) == "keep <ID3> as is"


def test_preserved_counts_spans_found_verbatim():
    src = "BLEU rises from 27.3 to 29.1"
    assert protected_spans(src) == ["BLEU", "27.3", "29.1"]
    assert preserved(src, "BLEU 27.3 से 29.1 तक बढ़ता है") == (3, 3)
    assert preserved(src, "बीएलईयू 27.3 से 29 तक") == (1, 3)
