"""A6: does letting Patram look at the top figures pick the right one?

Search (BM25 over caption + evidence card) proposes the top K figures; Patram
scores each image with its caption (pramaan/rerank.py) and the K are
re-ordered. Two settings, both over the same scored candidates:

  within paper   the K best figures of the question's own paper: the SPIQA
                 paper's retrieval setting, where GPT-4o picks the right one
                 about 86% of the time and our BM25 on captions 62%
  across papers  the K best of all 1,115 figures, as the Ask demo searches

Orders compared: bm25 (search alone), patram (Patram's score alone), rrf
(fusion of the two). The order to report is chosen on the dev split and
applied unchanged to test.

    python scripts/eval_rerank.py --split dev          # choose the order (GPU)
    python scripts/eval_rerank.py --split test         # report (GPU)
    python scripts/eval_rerank.py --split test --score-only   # re-score stored scores, no GPU

Scores are appended to results/rerank_<split>.jsonl; questions are taken in a
fixed shuffled order, so a run stopped early still scores a random sample.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan import cards as cards_mod  # noqa: E402
from pramaan import metrics, rerank, retrieve, spiqa  # noqa: E402
from pramaan.checkpoint import Checkpoint  # noqa: E402


def candidates(questions: list[dict], elements: list[dict], cards: dict, k: int) -> dict[str, dict]:
    """question_id -> {"within": top k of its paper, "across": top k of the pool}."""
    ids = [e["element_id"] for e in elements]
    paper = {e["element_id"]: e["paper_id"] for e in elements}
    bm25 = retrieve.BM25([f"{e['caption']}\n{cards_mod.clean_text(cards.get(e['element_id'], {}).get('text', ''))}"
                          for e in elements])
    out = {}
    for q in questions:
        ranked = [ids[i] for i in retrieve.rank(bm25.scores(q["question"]))]
        out[q["question_id"]] = {"within": [e for e in ranked if paper[e] == q["paper_id"]][:k],
                                 "across": ranked[:k]}
    return out


def auc(pos: list[float], neg: list[float]) -> float:
    """Chance that a right figure scores above a wrong one (ties count half)."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def score(questions: list[dict], cands: dict, cache: rerank.Cache, kind_of: dict, dev_choice: str | None) -> dict:
    rows = []
    for q in questions:
        c = cands[q["question_id"]]
        pool = list(dict.fromkeys(c["within"] + c["across"]))
        s = cache.for_question(q["question_id"], pool)
        if len(s) < len(pool):
            continue                       # not fully scored yet
        row = {"question_id": q["question_id"], "kind": kind_of.get(q["reference"], "missing"),
               "ceiling_within": float(q["reference"] in c["within"]),
               "ceiling_across": float(q["reference"] in c["across"]),
               "seconds": sum(cache.seconds.get((q["question_id"], e), 0.0) for e in pool),
               "calls": len(pool),
               "gold_scores": [s[e] for e in pool if e == q["reference"]],
               "other_scores": [s[e] for e in pool if e != q["reference"]]}
        for m in rerank.METHODS:
            w = rerank.order(c["within"], s, m)
            a = rerank.order(c["across"], s, m)
            row[f"within_{m}"] = float(bool(w) and w[0] == q["reference"])
            row[f"across_{m}"] = float(bool(a) and a[0] == q["reference"])
            row[f"mrr_{m}"] = metrics.reciprocal_rank(a, q["reference"])
        rows.append(row)
    if not rows:
        print("no question is fully scored yet")
        return {}

    summary = {"n": len(rows), "methods": {}}
    print(f"{len(rows)} questions, {metrics.mean(r['calls'] for r in rows):.1f} Patram scores and "
          f"{metrics.mean(r['seconds'] for r in rows):.1f} s per question")
    print("\n| Order | top-1 within paper (95% CI) | top-1 across papers | MRR across (top K) |")
    print("|---|---:|---:|---:|")
    for m in rerank.METHODS:
        w = [r[f"within_{m}"] for r in rows]
        lo, hi = metrics.bootstrap_ci(w)
        s = {"within_top1": metrics.mean(w), "within_ci": [lo, hi],
             "across_top1": metrics.mean(r[f"across_{m}"] for r in rows),
             "across_mrr": metrics.mean(r[f"mrr_{m}"] for r in rows)}
        summary["methods"][m] = s
        mark = " (chosen on dev)" if m == dev_choice else ""
        print(f"| {m}{mark} | {100 * s['within_top1']:.1f} ({100 * lo:.1f}-{100 * hi:.1f}) | "
              f"{100 * s['across_top1']:.1f} | {s['across_mrr']:.3f} |")
    ceil_w = metrics.mean(r["ceiling_within"] for r in rows)
    ceil_a = metrics.mean(r["ceiling_across"] for r in rows)
    print(f"| best possible (right figure among the K) | {100 * ceil_w:.1f} | {100 * ceil_a:.1f} | - |")
    summary.update(ceiling_within=ceil_w, ceiling_across=ceil_a,
                   seconds_per_question=metrics.mean(r["seconds"] for r in rows))

    a = auc([x for r in rows for x in r["gold_scores"]], [x for r in rows for x in r["other_scores"]])
    summary["auc"] = a
    print(f"\nPatram's score ranks the right figure above a wrong one {100 * a:.1f}% of the time (AUC).")

    print("\nPaired difference in top-1 within paper against bm25:")
    for m in ("patram", "rrf"):
        d, (lo, hi) = metrics.paired_bootstrap_diff([r[f"within_{m}"] for r in rows],
                                                     [r["within_bm25"] for r in rows])
        summary["methods"][m]["within_diff"] = [d, lo, hi]
        print(f"  {m}: {100 * d:+.1f} points (95% CI {100 * lo:+.1f} to {100 * hi:+.1f})")

    kinds = sorted({r["kind"] for r in rows})
    print("\nTop-1 within paper by kind of answering element:")
    print("| Order | " + " | ".join(f"{k} (n={sum(r['kind'] == k for r in rows)})" for k in kinds) + " |")
    print("|---|" + "---:|" * len(kinds))
    for m in rerank.METHODS:
        print(f"| {m} | " + " | ".join(f"{100 * metrics.mean(r[f'within_{m}'] for r in rows if r['kind'] == k):.1f}"
                                     for k in kinds) + " |")
    summary["by_kind"] = {k: {m: metrics.mean(r[f"within_{m}"] for r in rows if r["kind"] == k)
                              for m in rerank.METHODS} for k in kinds}
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/spiqa"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--cards", type=Path, default=Path("results/cards.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--n", type=int, default=0, help="questions to score (0 = all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    elements = spiqa.read_jsonl(args.processed / "elements.jsonl")
    el = {e["element_id"]: e for e in elements}
    questions = [q for q in spiqa.read_jsonl(args.processed / "questions.jsonl") if q["split"] == args.split]
    random.Random(args.seed).shuffle(questions)
    if args.n:
        questions = questions[:args.n]
    cards = cards_mod.load(args.cards) if args.cards.exists() else {}
    cands = candidates(questions, elements, cards, args.k)
    cache = rerank.Cache(args.out_dir / f"rerank_{args.split}.jsonl")
    dev_file = args.out_dir / "a6_rerank_dev.json"
    dev_choice = json.loads(dev_file.read_text(encoding="utf-8")).get("chosen") if dev_file.exists() else None

    if not args.score_only:
        from PIL import Image

        from pramaan import patram

        todo = sum(1 for q in questions for e in dict.fromkeys(cands[q["question_id"]]["within"] +
                                                                cands[q["question_id"]]["across"])
                   if cache.get(q["question_id"], e) is None)
        print(f"{len(questions)} {args.split} questions, K={args.k}, {len(cards)} cards, "
              f"{todo} Patram scores to compute")
        model, processor = patram.load(token=os.environ.get("HF_TOKEN"))
        saver = Checkpoint(args.out_dir, every=25)

        def image_of(e):
            return Image.open(args.data_dir / e["image_path"]).convert("RGB")

        for i, q in enumerate(questions, 1):
            c = cands[q["question_id"]]
            rerank.score_candidates(cache, q["question_id"], q["question"],
                                    list(dict.fromkeys(c["within"] + c["across"])), el, image_of,
                                    model, processor)
            saver.tick(message=f"rerank {args.split}: {i} questions")
            if i % 25 == 0:
                print(f"{i}/{len(questions)} questions", flush=True)
        saver.push(message=f"rerank {args.split}: done")

    summary = score(questions, cands, cache, {e["element_id"]: e["kind"] for e in elements}, dev_choice)
    if summary:
        summary["n_questions"] = len(questions)
        done = summary.get("n", 0)
        print(f"\n{done} of {len(questions)} {args.split} questions fully scored"
              + ("" if done == len(questions) else " -- INCOMPLETE: not a result for the whole split"))
    if summary and args.split == "dev":
        best = max(rerank.METHODS, key=lambda m: (summary["methods"][m]["within_top1"], m == "patram"))
        summary["chosen"] = best
        print(f"\nchosen on dev for test: {best}")
    if summary and not args.score_only:   # only the GPU run writes the summary (run_gpu.sh's step_once checks it)
        (args.out_dir / f"a6_rerank_{args.split}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
