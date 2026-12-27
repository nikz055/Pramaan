import random
from pathlib import Path

from pramaan import claimcheck as cc
from pramaan import claims, spiqa
from pramaan.answer import Evidence

EV = [Evidence("p-Table2", "Table 2: accuracy.", "| Ours | 85.3 |", True)]


def test_a_claim_and_its_changed_copy_give_the_same_reading_question():
    rng = random.Random(0)
    s = "Ours reaches 85.3% accuracy and is better than BERT (Table 2)."
    for twin in (claims.perturb_number(s, rng), claims.flip_direction(s)):
        a, b = cc.cloze(s), cc.cloze(twin)
        assert a.text == b.text and cc.number_prompt(a, EV) == cc.number_prompt(b, EV)
        assert cc.word_prompt(a, EV) == cc.word_prompt(b, EV)
    c = cc.cloze(s)
    assert c.text == "Ours reaches ___% accuracy and is [better or worse] than BERT (Table 2)."
    assert c.numbers == ("85.3",) and c.word == "better"
    assert "85.3" not in cc.number_prompt(c, EV).split("Statement:")[1]


def test_every_mined_a5_pair_is_blanked_identically():
    root = Path(__file__).resolve().parents[1] / "data/processed"
    if not (root / "elements.jsonl").exists():
        return
    built = claims.build(claims.mine(spiqa.read_jsonl(root / "elements.jsonl"),
                                     spiqa.read_jsonl(root / "chunks.jsonl")), 85, 0)
    for orig, twin in zip(built[::2], built[1::2]):
        assert cc.cloze(orig["claim"]).text == cc.cloze(twin["claim"]).text is not None


def test_numbers_match_within_rounding_tolerance_and_percent_scale():
    assert cc.same_number("85.3", 85.3) and cc.same_number("85.3", 0.853)
    assert cc.same_number("0.65", 0.66)               # a small misreading is not a refutation
    assert not cc.same_number("85.3", 68.2)           # planted changes are 20% or more
    c = cc.cloze("AP rises from 28.1 to 30.7 (Table 7).")
    assert cc.judge_numbers(c, "28.1, 30.7") == cc.SUPPORTED
    assert cc.judge_numbers(c, "22.5, 30.7") == cc.REFUTED
    assert cc.judge_numbers(c, "28.1") == cc.UNCLEAR   # one value missing, none wrong
    assert cc.judge_numbers(c, "UNCLEAR") == cc.UNCLEAR


def test_word_judged_by_stem_and_unclear_when_both_or_neither():
    c = cc.cloze("Our model has lower error than BERT.")
    assert c.options == ("higher", "lower")
    assert cc.judge_word(c, "Lower.") == cc.SUPPORTED
    assert cc.judge_word(c, "highest") == cc.REFUTED
    assert cc.judge_word(c, "higher or lower") == cc.UNCLEAR
    assert cc.judge_word(c, "UNCLEAR") == cc.UNCLEAR
    c = cc.cloze("It underperforms the baseline.")
    assert cc.judge_word(c, "outperform") == cc.REFUTED


def test_combine_and_two_step_end_to_end():
    assert cc.combine([cc.SUPPORTED, cc.REFUTED]) == cc.REFUTED
    assert cc.combine([cc.SUPPORTED, cc.UNCLEAR]) == cc.UNCLEAR
    assert cc.combine([cc.SUPPORTED, cc.SUPPORTED]) == cc.SUPPORTED
    asked = []

    def read(prompt):
        asked.append(prompt)
        return "85.3" if "Fill each blank" in prompt else "better"
    v, readings = cc.two_step("Ours reaches 85.3% and is better than BERT.", EV, read)
    assert v.verdict == cc.SUPPORTED and len(asked) == 2 and len(readings) == 2
    v, _ = cc.two_step("Ours reaches 61.2% and is better than BERT.", EV, read)
    assert v.verdict == cc.REFUTED and "61.2" in v.reason
    assert cc.two_step("We describe the dataset.", EV, read) == (None, [])


def test_numbers_that_name_a_table_or_citation_are_not_read_as_values():
    c = cc.cloze("Our model reaches 85.3% accuracy, higher than the baseline.")
    assert cc.judge_numbers(c, "Table 2 shows 85.3") == cc.SUPPORTED
    assert cc.judge_numbers(c, "85.3 [E1]") == cc.SUPPORTED
    assert cc.judge_numbers(c, "In Fig. 3 the value is 68.2") == cc.REFUTED
    assert cc.judge_numbers(c, "See [E1].") == cc.UNCLEAR   # no value read: never refuted
