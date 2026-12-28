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


def test_translator_generates_without_the_cache():
    """IndicTrans2's remote code crashes with use_cache=True under transformers 4.57 (regression)."""
    import types

    import torch

    from pramaan import translate

    seen = {}

    class Batch(dict):
        def to(self, device):
            return self

    class Tok:
        def __call__(self, batch, **kw):
            return Batch(input_ids=torch.zeros(1, 2, dtype=torch.long))

        def batch_decode(self, gen, **kw):
            return ["नमस्ते"]

    class Model:
        def generate(self, **kw):
            seen.update(kw)
            return torch.zeros(1, 2, dtype=torch.long)

    tr = translate.Translator.__new__(translate.Translator)
    tr.models = {translate.EN_INDIC: (Tok(), Model())}
    tr.ip = types.SimpleNamespace(preprocess_batch=lambda xs, **k: xs, postprocess_batch=lambda xs, **k: xs)
    tr.device, tr.beams, tr.max_length = "cpu", 1, 16
    assert tr.translate(["hello"], "en", "hi") == ["नमस्ते"]
    assert seen["use_cache"] is False
