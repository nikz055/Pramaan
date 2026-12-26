"""A1: what should represent a figure or table in the search index?

Each question is matched against the pool of all 1,115 figures and tables of
the 118 papers (search across many documents, not within one known paper). A
hit is the figure or table SPIQA marks as holding the answer.

Representations: caption only; Patram card only; caption + card.
Methods: BM25, dense (optional, --dense), and their reciprocal-rank fusion.

    python scripts/eval_retrieval.py                       # BM25, test split
    python scripts/eval_retrieval.py --dense bm25-only     # same
    python scripts/eval_retrieval.py --dense param2        # adds dense + fusion (GPU advised)

Card configurations are scored only on questions whose answering element has a
card, and the caption baseline is scored on the same questions, so every row
in one table uses the same questions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan import cards as cards_mod  # noqa: E402
from pramaan import metrics, retrieve, spiqa  # noqa: E402

KS = (1, 5, 10)


def represent(element: dict, card: dict | None, how: str) -> str:
    caption = element["caption"]
    card_text = cards_mod.clean_text(card["text"]) if card else ""
    if how == "caption":
        return caption
    if how == "card":
        return card_text
    return f"{caption}\n{card_text}"


def score_rankings(name: str, rankings: list[list[int]], questions: list[dict], elements: list[dict]) -> dict:
    ids = [e["element_id"] for e in elements]
    kind_of = {e["element_id"]: e["kind"] for e in elements}
    per_q = []
    for q, ranking in zip(questions, rankings):
        ranked = [ids[i] for i in ranking[:50]]
        row = {"question_id": q["question_id"], "kind": kind_of.get(q["reference"], "missing"),
               "rr": metrics.reciprocal_rank(ranked, q["reference"]),
               "paper_hit@1": 1.0 if ranked and ranked[0].startswith(q["paper_id"]) else 0.0}
        for k in KS:
            row[f"r@{k}"] = metrics.recall_at(ranked, q["reference"], k)
        per_q.append(row)
    summary = {f"r@{k}": metrics.mean(r[f"r@{k}"] for r in per_q) for k in KS}
    summary["mrr"] = metrics.mean(r["rr"] for r in per_q)
    summary["paper_hit@1"] = metrics.mean(r["paper_hit@1"] for r in per_q)
    summary["r@5_ci"] = metrics.bootstrap_ci([r["r@5"] for r in per_q])
    by_kind = {}
    for kind in sorted({r["kind"] for r in per_q}):
        rows = [r for r in per_q if r["kind"] == kind]
        by_kind[kind] = {"n": len(rows), "r@5": metrics.mean(r["r@5"] for r in rows)}
    return {"name": name, "n": len(per_q), "summary": summary, "by_kind": by_kind, "per_question": per_q}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--cards", type=Path, default=Path("results/cards.jsonl"))
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--dense", default="bm25-only", help="bm25-only, or an encoder name from pramaan.encoders")
    parser.add_argument("--out", type=Path, default=Path("results/a1_retrieval.json"))
    args = parser.parse_args()

    elements = spiqa.read_jsonl(args.processed / "elements.jsonl")
    questions = spiqa.read_jsonl(args.processed / "questions.jsonl")
    if args.split != "all":
        questions = [q for q in questions if q["split"] == args.split]
    cards = cards_mod.load(args.cards) if args.cards.exists() else {}

    reps = ["caption"]
    if cards:
        reps += ["card", "caption+card"]
        questions = [q for q in questions if q["reference"] in cards]
    print(f"{len(questions)} questions ({args.split}), pool {len(elements)} elements, {len(cards)} cards")

    encoder = None
    if args.dense != "bm25-only":
        from pramaan import encoders
        encoder = encoders.get(args.dense)

    results = []
    for rep in reps:
        docs = [represent(e, cards.get(e["element_id"]), rep) for e in elements]
        bm25 = retrieve.BM25(docs)
        bm25_rankings = [retrieve.rank(bm25.scores(q["question"])) for q in questions]
        results.append(score_rankings(f"bm25 on {rep}", bm25_rankings, questions, elements))
        if encoder is not None:
            doc_vecs = encoder.encode(docs, is_query=False)
            q_vecs = encoder.encode([q["question"] for q in questions], is_query=True)
            dense_rankings = [retrieve.rank(retrieve.cosine_scores(v, doc_vecs)) for v in q_vecs]
            results.append(score_rankings(f"{args.dense} on {rep}", dense_rankings, questions, elements))
            fused = [retrieve.rrf([a, b]) for a, b in zip(bm25_rankings, dense_rankings)]
            results.append(score_rankings(f"rrf(bm25+{args.dense}) on {rep}", fused, questions, elements))

    base = results[0]
    print(f"\n| Setup | n | R@1 | R@5 (95% CI) | R@10 | MRR | right paper @1 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in results:
        s = r["summary"]
        lo, hi = s["r@5_ci"]
        print(f"| {r['name']} | {r['n']} | {s['r@1']:.3f} | {s['r@5']:.3f} ({lo:.3f}-{hi:.3f}) | "
              f"{s['r@10']:.3f} | {s['mrr']:.3f} | {s['paper_hit@1']:.3f} |")
    kinds = sorted(base["by_kind"])
    print("\nR@5 by kind of answering element:")
    print("| Setup | " + " | ".join(f"{k} (n={base['by_kind'][k]['n']})" for k in kinds) + " |")
    print("|---|" + "---:|" * len(kinds))
    for r in results:
        print(f"| {r['name']} | " + " | ".join(f"{r['by_kind'].get(k, {}).get('r@5', float('nan')):.3f}"
                                             for k in kinds) + " |")
    if len(results) > 1:
        print("\nPaired difference in R@5 against the caption-only BM25 baseline:")
        for r in results[1:]:
            d, (lo, hi) = metrics.paired_bootstrap_diff([x["r@5"] for x in r["per_question"]],
                                                         [x["r@5"] for x in base["per_question"]])
            print(f"  {r['name']}: {d:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"split": args.split, "pool": len(elements), "results": results},
                                   indent=1), encoding="utf-8")
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
