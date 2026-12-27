import random

from pramaan import claimcheck, claims
from pramaan.answer import Evidence

ELEMENTS = [
    {"element_id": "p1-Table2-1.png", "paper_id": "p1", "kind": "table", "caption": "Table 2: Results."},
    {"element_id": "p1-Figure3-1.png", "paper_id": "p1", "kind": "plot", "caption": "Figure 3: Loss."},
]


def test_sentences_keep_abbreviations_and_unglue():
    text = "As shown in Fig. 3, loss falls.It then rises. See Table 2 et al. for more."
    assert claims.sentences(text) == ["As shown in Fig. 3, loss falls.", "It then rises.",
                                      "See Table 2 et al. for more."]


def test_reference_needs_exactly_one_element():
    assert claims.reference("Our model reaches 85.3% (Table 2).") == ("Table", 2)
    assert claims.reference("See Fig. 3 and Figure 3a.") == ("Figure", 3)
    assert claims.reference("Compare Table 2 with Table 3.") is None
    assert claims.reference("No pointer here.") is None


def test_result_numbers_skip_references_and_bare_integers():
    s = "In Table 2, our model gets 85.3% with 12 layers in 2019, versus 0.71 F1 (Sec. 4.4)."
    assert [m.group(0).strip() for m in claims.result_numbers(s)] == ["85.3%", "0.71"]


def test_perturb_number_changes_value_and_keeps_format():
    s = "Our model reaches 85.3% accuracy (Table 2)."
    out = claims.perturb_number(s, random.Random(0))
    assert out and out != s and "85.3" not in out
    new = out.split("reaches ")[1].split("%")[0]
    assert len(new.split(".")[1]) == 1 and 0 < float(new) <= 100


def test_perturb_number_keeps_fractions_below_one():
    out = claims.perturb_number("F1 is 0.92 in Table 2.", random.Random(1))
    value = float(out.split("is ")[1].split(" ")[0])
    assert value < 0.92


def test_flip_direction_keeps_case():
    assert claims.flip_direction("Higher is better in Fig. 3.") == "Lower is better in Fig. 3."
    assert claims.flip_direction("Ours outperforms BERT (Table 2).") == "Ours underperforms BERT (Table 2)."
    assert claims.flip_direction("Nothing to flip in Table 2.") is None


def test_strip_references():
    assert claims.strip_references("As shown in Table 2, ours reaches 85.3%.") == "ours reaches 85.3%."
    assert claims.strip_references("Ours reaches 85.3% (see Table 2).") == "Ours reaches 85.3%."


def test_mine_and_build_pairs():
    chunks = [{"paper_id": "p1", "text": (
        "Our model reaches 85.3% accuracy on the test set, as shown in Table 2. "
        "The training loss is higher for the baseline at every step in Figure 3. "
        "Table 4 has nothing that exists in this paper at 90.1% accuracy overall.")}]
    cands = claims.mine(ELEMENTS, chunks)
    assert [c["element_id"] for c in cands] == ["p1-Table2-1.png", "p1-Figure3-1.png"]
    built = claims.build(cands, n_pairs=5, seed=0)
    assert len(built) == 4
    assert [c["label"] for c in built] == ["SUPPORTED", "REFUTED"] * 2
    assert {c["perturbation"] for c in built} == {"number", "direction"}
    assert all(c["pair_id"] == built[i - i % 2]["pair_id"] for i, c in enumerate(built))


def test_check_prompt_and_parse():
    ev = [Evidence("p1-Table2-1.png", "Table 2: Results.", card="| model | acc |", with_image=True)]
    prompt = claimcheck.build_prompt("Ours reaches 85.3%.", ev)
    assert "(Image 1 shows" in prompt and "Content: | model | acc |" in prompt
    assert 'Claim: "Ours reaches 85.3%."' in prompt
    assert claimcheck.parse("SUPPORTED. The table shows 85.3.").verdict == "SUPPORTED"
    assert claimcheck.parse("Refuted: the table shows 68.2").verdict == "REFUTED"
    assert claimcheck.parse("The evidence contradicts this.").verdict == "REFUTED"
    assert claimcheck.parse("UNCLEAR - the figure shows loss only").verdict == "UNCLEAR"
    assert claimcheck.parse("The evidence does not support the claim.").verdict == "UNCLEAR"
    assert claimcheck.parse("Hmm.").verdict == "UNCLEAR"
    assert claimcheck.parse("SUPPORTED. The table shows 85.3.").reason == "The table shows 85.3."


def test_a5_labels_cover_the_test_pairs_and_filter_scoring(tmp_path):
    import csv
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_claims

    root = Path(__file__).resolve().parents[1]
    labels = root / "annotations/a5_twin_check.csv"
    rows = list(csv.DictReader(labels.open(encoding="utf-8")))
    assert len(rows) == 70 and all(r["verified"] in ("yes", "no") for r in rows)
    processed = root / "data/processed"
    if processed.exists():   # the labels name the pairs the run builds
        from pramaan import spiqa
        split = {q["paper_id"]: q["split"] for q in spiqa.read_jsonl(processed / "questions.jsonl")}
        built = claims.build([c for c in claims.mine(spiqa.read_jsonl(processed / "elements.jsonl"),
                                                     spiqa.read_jsonl(processed / "chunks.jsonl"))
                              if split.get(c["paper_id"], "test") == "test"], 70, 0)
        assert {c["pair_id"] for c in built} == {r["pair_id"] for r in rows}

    keep = next(r["pair_id"] for r in rows if r["verified"] == "yes")
    drop = next(r["pair_id"] for r in rows if r["verified"] == "no")
    stored = [{"pair_id": p, "planted": planted, "label": "REFUTED" if planted else "SUPPORTED",
               "verdict": "REFUTED", "variant": "oracle/image+card", "perturbation": "direction",
               "kind": "table", "evidence": [], "steps": []}
              for p in (keep, drop) for planted in (False, True)]
    out = eval_claims.score_all(stored, labels)
    assert out["verified_pairs"] == 1
    assert out["verified"]["oracle/image+card"]["n"] == 2 and out["all"]["oracle/image+card"]["n"] == 4
