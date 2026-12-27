"""A5: can Patram catch a wrong claim about a paper's own figure or table?

Claims come from the papers' own sentences that point at one figure or table
(SUPPORTED), each with a planted twin whose number or comparison word is
changed (REFUTED); see pramaan/claims.py. Patram answers SUPPORTED, REFUTED or
UNCLEAR. Settings:

  oracle/image+card   the cited figure's image and its evidence card
  oracle/image        the image only (with caption)
  oracle/card         the evidence card only, no image
  paper/cascade       as a user would meet the claim: "Table 2" references
                      removed, the paper's figures searched with BM25, and the
                      top match checked; on UNCLEAR the next, up to 3
  twostep/image+card  read, then judge (pramaan/claimcheck.py): Patram fills in the
                      claim's blanked numbers and picks its comparison word from
                      the cited figure (image + card); code compares
  paper/twostep       the same, on the paper/cascade search

Scores: accuracy; detection (planted errors called REFUTED); false alarms
(true claims called REFUTED); "supported bias" (planted errors called
SUPPORTED, the failure MuSciClaims reports for most models); UNCLEAR rate.

    python scripts/eval_claims.py --split dev --pairs 15   # check the prompt on dev papers first
    python scripts/eval_claims.py                          # test papers, 70 pairs (GPU)
    python scripts/eval_claims.py --score-only             # re-score stored replies, no GPU

Claims are written once to results/claims_<split>.jsonl and replies appended
to results/a5_claims_<split>.jsonl, so a stopped run continues.

annotations/a5_twin_check.csv labels every test pair: is the planted twin really
wrong, and can the figure settle the claim? (Labelled by Claude from the
sentence text, for the user to spot-check.) When it exists, every table is also
printed for the verified pairs only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan import cards as cards_mod  # noqa: E402
from pramaan import claimcheck, claims, metrics, retrieve, spiqa  # noqa: E402
from pramaan.answer import Evidence  # noqa: E402
from pramaan.checkpoint import Checkpoint  # noqa: E402

VARIANTS = ["oracle/image+card", "oracle/image", "oracle/card", "paper/cascade",
            "twostep/image+card", "paper/twostep"]
FIGURE_KINDS = {"plot", "schematic", "photo", "other"}


def build_or_load(args) -> list[dict]:
    path = args.out_dir / f"claims_{args.split}.jsonl"
    if path.exists():
        return spiqa.read_jsonl(path)
    elements = spiqa.read_jsonl(args.processed / "elements.jsonl")
    chunks = spiqa.read_jsonl(args.processed / "chunks.jsonl")
    split = {q["paper_id"]: q["split"] for q in spiqa.read_jsonl(args.processed / "questions.jsonl")}
    cands = [c for c in claims.mine(elements, chunks) if split.get(c["paper_id"], "test") == args.split]
    built = claims.build(cands, args.pairs, args.seed)
    spiqa.write_jsonl(path, built)
    kinds = Counter(c["perturbation"] for c in built if c["planted"])
    print(f"{len(cands)} candidate sentences -> {len(built)} claims ({dict(kinds)}) -> {path}")
    return built


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def verified_pairs(path: Path) -> set[str] | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return {r["pair_id"] for r in csv.DictReader(f) if r["verified"] == "yes"}


def score_all(rows: list[dict], labels: Path) -> dict:
    """The tables on every claim, then on the verified pairs only."""
    rows = list({(r.get("claim_id") or (r["pair_id"], r["planted"]), r["variant"]): r
                 for r in rows}.values())   # one row per claim and setting, the last stored
    summary = score(rows)
    keep = verified_pairs(labels)
    if keep is None or not rows:
        return summary
    stored = {r["pair_id"] for r in rows}
    sub = [r for r in rows if r["pair_id"] in keep]
    print(f"\nVerified pairs only: {len(stored & keep)} of {len(stored)} stored pairs are labelled verified in "
          f"{labels} (twin really wrong, and the figure can settle the claim).\n")
    if sub:
        summary = {"all": summary, "verified": score(sub), "verified_pairs": len(stored & keep)}
    return summary


def score(rows: list[dict]) -> dict:
    by_variant = defaultdict(list)
    for r in rows:
        by_variant[r["variant"]].append(r)
    summary = {}
    print("| Setting | claims | accuracy (95% CI) | detection | false alarms | supported bias | "
          "UNCLEAR | both of pair right |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for v in [x for x in VARIANTS if x in by_variant] + sorted(set(by_variant) - set(VARIANTS)):
        rs = by_variant[v]
        planted = [r for r in rs if r["planted"]]
        true = [r for r in rs if not r["planted"]]
        correct = [float(r["verdict"] == r["label"]) for r in rs]
        lo, hi = metrics.bootstrap_ci(correct)
        pairs = defaultdict(list)
        for r in rs:
            pairs[r["pair_id"]].append(r["verdict"] == r["label"])
        both = [float(all(p)) for p in pairs.values() if len(p) == 2]
        s = {
            "n": len(rs), "accuracy": metrics.mean(correct), "accuracy_ci": [lo, hi],
            "detection": metrics.mean([r["verdict"] == "REFUTED" for r in planted]),
            "false_alarm": metrics.mean([r["verdict"] == "REFUTED" for r in true]),
            "supported_bias": metrics.mean([r["verdict"] == "SUPPORTED" for r in planted]),
            "unclear": metrics.mean([r["verdict"] == "UNCLEAR" for r in rs]),
            "pair_both": metrics.mean(both),
        }
        if v.startswith("paper/"):
            s["evidence_hit"] = metrics.mean([r["evidence"][-1] == r["element_id"] for r in rs if r["evidence"]])
            s["calls"] = metrics.mean([len(r["steps"]) for r in rs])
        summary[v] = s
        print(f"| {v} | {s['n']} | {pct(s['accuracy'])} ({pct(lo)}-{pct(hi)}) | {pct(s['detection'])} | "
              f"{pct(s['false_alarm'])} | {pct(s['supported_bias'])} | {pct(s['unclear'])} | {pct(s['pair_both'])} |")

    print("\nDetection by kind of planted error and of evidence (main setting first):")
    print("| Setting | number changed | direction flipped | on tables | on figures |\n|---|---:|---:|---:|---:|")
    for v, rs in by_variant.items():
        planted = [r for r in rs if r["planted"]]

        def det(sel):
            got = [r["verdict"] == "REFUTED" for r in planted if sel(r)]  # noqa: B023 (called in this iteration)
            return f"{pct(metrics.mean(got))} (n={len(got)})" if got else "-"
        print(f"| {v} | {det(lambda r: r['perturbation'] == 'number')} | "
              f"{det(lambda r: r['perturbation'] == 'direction')} | {det(lambda r: r['kind'] == 'table')} | "
              f"{det(lambda r: r['kind'] in FIGURE_KINDS)} |")
    for v in ("paper/cascade", "paper/twostep"):
        if v in summary:
            s = summary[v]
            print(f"\n{v}: the deciding figure was the cited one for {pct(s['evidence_hit'])}% of claims; "
                  f"{s['calls']:.2f} figures tried per claim on average.")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/spiqa"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--cards", type=Path, default=Path("results/cards.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--pairs", type=int, default=70)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--labels", type=Path, default=Path("annotations/a5_twin_check.csv"))
    args = parser.parse_args()
    if args.split != "test":
        args.labels = Path("__none__")
    rows_path = args.out_dir / f"a5_claims_{args.split}.jsonl"

    if args.score_only:
        if not rows_path.exists():
            print(f"no replies stored at {rows_path}")
            return 0
        score_all(list(cards_mod.load_rows(rows_path)), args.labels)
        return 0

    from PIL import Image

    from pramaan import patram

    claim_set = build_or_load(args)
    elements = spiqa.read_jsonl(args.processed / "elements.jsonl")
    el = {e["element_id"]: e for e in elements}
    cards = cards_mod.load(args.cards) if args.cards.exists() else {}
    if not cards:
        print("warning: no evidence cards found; card settings will see captions only")
    ids = [e["element_id"] for e in elements]
    bm25 = retrieve.BM25([f"{e['caption']}\n{cards_mod.clean_text(cards.get(e['element_id'], {}).get('text', ''))}"
                          for e in elements])
    variants = [v for v in args.variants.split(",") if v]
    done = {(r["claim_id"], r["variant"]) for r in cards_mod.load_rows(rows_path)} if rows_path.exists() else set()
    print(f"{len(claim_set)} claims x {len(variants)} settings, {len(done)} replies already stored, {len(cards)} cards")

    model, processor = patram.load(token=os.environ.get("HF_TOKEN"))
    saver = Checkpoint(args.out_dir, every=10)

    def card(eid: str) -> str:
        return cards_mod.clean_text(cards.get(eid, {}).get("text", ""))

    def check(text: str, eid: str, image: bool, with_card: bool):
        ev = [Evidence(eid, el[eid]["caption"], card(eid) if with_card else "", image)]
        images = [Image.open(args.data_dir / el[eid]["image_path"]).convert("RGB")] if image else []
        reply = patram.ask(model, processor, claimcheck.build_prompt(text, ev), images, max_new_tokens=64)
        return claimcheck.parse(reply.text), reply

    readings: dict[tuple[str, str], tuple[str, float]] = {}

    def two_step(text: str, eid: str):
        """Read-then-judge on one figure (image + card). Identical prompts (a
        claim and its changed copy) are read once: decoding is greedy."""
        ev = [Evidence(eid, el[eid]["caption"], card(eid), True)]
        spent = [0.0]

        def read(prompt: str) -> str:
            if (eid, prompt) not in readings:
                image = Image.open(args.data_dir / el[eid]["image_path"]).convert("RGB")
                reply = patram.ask(model, processor, prompt, [image], max_new_tokens=32)
                readings[(eid, prompt)] = (reply.text, reply.seconds)
                spent[0] += reply.seconds
            return readings[(eid, prompt)][0]

        verdict, _ = claimcheck.two_step(text, ev, read)
        if verdict is None:        # nothing to blank: the one-step check
            verdict, reply = check(text, eid, True, True)
            return verdict, reply.text, reply.seconds
        return verdict, verdict.reason, spent[0]

    for i, c in enumerate(claim_set, 1):
        for v in variants:
            if (c["claim_id"], v) in done:
                continue
            steps, evidence = [], []
            if v == "twostep/image+card":
                verdict, text, seconds = two_step(c["claim"], c["element_id"])
                steps.append(f"{c['element_id']}: {verdict.verdict}")
                evidence = [c["element_id"]]
            elif v == "paper/twostep":
                query = claims.strip_references(c["claim"])
                ranked = [e for e in (ids[j] for j in retrieve.rank(bm25.scores(query)))
                          if el[e]["paper_id"] == c["paper_id"]][:3]
                seconds, text = 0.0, ""
                verdict = claimcheck.Verdict(claimcheck.UNCLEAR, "no figures in this paper")
                for eid in ranked:
                    verdict, text, spent = two_step(query, eid)
                    seconds += spent
                    steps.append(f"{eid}: {verdict.verdict}")
                    evidence.append(eid)
                    if verdict.verdict != claimcheck.UNCLEAR:
                        break
            elif v.startswith("oracle/"):
                image, with_card = "image" in v, "card" in v
                verdict, reply = check(c["claim"], c["element_id"], image, with_card)
                steps.append(f"{c['element_id']}: {verdict.verdict}")
                evidence = [c["element_id"]]
                text, seconds = reply.text, reply.seconds
            else:
                query = claims.strip_references(c["claim"])
                ranked = [e for e in (ids[j] for j in retrieve.rank(bm25.scores(query)))
                          if el[e]["paper_id"] == c["paper_id"]][:3]
                seconds, text = 0.0, ""
                verdict = claimcheck.Verdict(claimcheck.UNCLEAR, "no figures in this paper")
                for eid in ranked:
                    verdict, reply = check(query, eid, True, True)
                    seconds += reply.seconds
                    text = reply.text
                    steps.append(f"{eid}: {verdict.verdict}")
                    evidence.append(eid)
                    if verdict.verdict != claimcheck.UNCLEAR:
                        break
            row = {**{k: c[k] for k in ("claim_id", "pair_id", "paper_id", "element_id", "kind",
                                        "perturbation", "label", "planted", "claim")},
                   "variant": v, "verdict": verdict.verdict, "reason": verdict.reason, "reply": text,
                   "evidence": evidence, "steps": steps, "seconds": round(seconds, 2)}
            with rows_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        saver.tick(message=f"claims {args.split}: {i}")
        if i % 10 == 0:
            print(f"{i}/{len(claim_set)} claims", flush=True)

    saver.push(message=f"claims {args.split}: done")
    summary = score_all(list(cards_mod.load_rows(rows_path)), args.labels)
    (args.out_dir / f"a5_claims_{args.split}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
