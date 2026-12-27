"""A2: what should Patram read when it answers?

For a fixed sample of test questions, Patram answers under several settings
and every reply is stored in results/answers.jsonl (resumable):

  oracle/card         the right figure's caption + card text, no image
  oracle/image        the right figure's caption + its image
  oracle/image+card   caption + image + card
  top3/cards          the top 3 retrieved figures (BM25 on caption + card), text only
  top3/cards+image1   the same, plus the image of the top-ranked figure
  top1/image+card     A3: only the top-ranked figure, with its image and card
  top6/cards          A3: the top 6 retrieved figures, text only
  probe/other-paper   the top 3 figures from a different paper: the right reply is NOT FOUND
  rerank1/image+card  A6: the top 5 re-ordered by Patram's yes-score (pramaan/rerank.py),
                      then the first one, with its image and card

A3 (abstention-driven search) is computed from the stored replies: answer from
top1/image+card; if Patram replies NOT FOUND, use top3/cards+image1; if that
abstains too, top6/cards. Decoding is greedy, so this equals running the
cascade live, and its cost is the number of calls it would make.

"oracle" isolates reading from retrieval; "top3" is the real pipeline; the
probe measures how often Patram answers when it should abstain.

    python scripts/eval_answers.py --n 150            # run (GPU)
    python scripts/eval_answers.py --score-only       # score an existing file (no GPU)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan import answer, metrics, rerank, retrieve, spiqa, textmetrics  # noqa: E402
from pramaan import cards as cards_mod  # noqa: E402
from pramaan.checkpoint import Checkpoint  # noqa: E402

VARIANTS = ["oracle/card", "oracle/image", "oracle/image+card",
            "top3/cards", "top3/cards+image1", "top1/image+card", "top6/cards", "probe/other-paper",
            "rerank1/image+card"]
CASCADE = ["top1/image+card", "top3/cards+image1", "top6/cards"]


def sample_questions(questions: list[dict], n: int, seed: int) -> list[dict]:
    """A fixed sample of test questions, spread across papers (round-robin)."""
    rng = random.Random(seed)
    by_paper: dict[str, list[dict]] = {}
    for q in questions:
        by_paper.setdefault(q["paper_id"], []).append(q)
    papers = sorted(by_paper)
    rng.shuffle(papers)
    for p in papers:
        rng.shuffle(by_paper[p])
    out = []
    while len(out) < n and any(by_paper.values()):
        for p in papers:
            if by_paper[p] and len(out) < n:
                out.append(by_paper[p].pop())
    return out


def evidence_for(variant: str, q: dict, el: dict, cards: dict, ranked_ids: list[str],
                 probe_ids: list[str], reranked_ids: list[str] | None = None) -> list[answer.Evidence]:
    def ev(eid, card=True, image=False):
        return answer.Evidence(eid, el[eid]["caption"], cards_mod.clean_text(cards.get(eid, {}).get("text", "")) if card else "", image)

    gold = q["reference"]
    if variant == "oracle/card":
        return [ev(gold)]
    if variant == "oracle/image":
        return [ev(gold, card=False, image=True)]
    if variant == "oracle/image+card":
        return [ev(gold, image=True)]
    if variant == "top3/cards":
        return [ev(e) for e in ranked_ids[:3]]
    if variant == "top3/cards+image1":
        return [ev(e, image=(i == 0)) for i, e in enumerate(ranked_ids[:3])]
    if variant == "top1/image+card":
        return [ev(ranked_ids[0], image=True)]
    if variant == "top6/cards":
        return [ev(e) for e in ranked_ids[:6]]
    if variant == "probe/other-paper":
        return [ev(e) for e in probe_ids[:3]]
    if variant == "rerank1/image+card":
        return [ev((reranked_ids or ranked_ids)[0], image=True)]
    raise ValueError(variant)


def cascade_rows(rows: list[dict]) -> list[dict]:
    """A3: the reply the abstention-driven cascade would give per question,
    with the number of Patram calls it would make (only questions that have
    all cascade steps stored)."""
    by_q: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_q.setdefault(r["question_id"], {})[r["variant"]] = r
    out = []
    for steps in by_q.values():
        if not all(v in steps for v in CASCADE):
            continue
        for calls, v in enumerate(CASCADE, 1):
            if not steps[v]["abstained"] or calls == len(CASCADE):
                out.append({**steps[v], "variant": "adaptive (A3)", "calls": calls})
                break
    return out


def common_rows(rows: list[dict]) -> list[dict]:
    """One row per (question, setting), the last one stored, and only questions that have every
    setting, so all settings are compared on the same questions."""
    rows = list({(r["question_id"], r["variant"]): r for r in rows}.values())
    have = defaultdict(set)
    for r in rows:
        have[r["question_id"]].add(r["variant"])
    every = {r["variant"] for r in rows}
    kept = [r for r in rows if have[r["question_id"]] >= every]
    print(f"{len({r['question_id'] for r in kept})} questions with every setting "
          f"({len(have)} questions stored)\n")
    return kept


def score(rows: list[dict]) -> None:
    rows = common_rows(rows)
    print("| Setting | n | ROUGE-L | token F1 | answered | cites right figure | Patram calls |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    adaptive = cascade_rows(rows)
    rows = rows + adaptive
    for v in VARIANTS + ["adaptive (A3)"]:
        rs = [r for r in rows if r["variant"] == v]
        if not rs:
            continue
        if v.startswith("probe"):
            abst = metrics.mean(1.0 if r["abstained"] else 0.0 for r in rs)
            print(f"| {v} (should abstain) | {len(rs)} | - | - | {1 - abst:.3f} | - | 1 |")
            continue
        rl = [0.0 if r["abstained"] else textmetrics.rouge_l(r["answer"], r["gold_answer"]) for r in rs]
        f1 = [0.0 if r["abstained"] else textmetrics.token_f1(r["answer"], r["gold_answer"]) for r in rs]
        answered = metrics.mean(0.0 if r["abstained"] else 1.0 for r in rs)
        cites = metrics.mean(1.0 if r["reference"] in r["cited"] else 0.0 for r in rs)
        lo, hi = metrics.bootstrap_ci(rl)
        calls = metrics.mean(r.get("calls", 1) for r in rs)
        print(f"| {v} | {len(rs)} | {metrics.mean(rl):.3f} ({lo:.3f}-{hi:.3f}) | {metrics.mean(f1):.3f} | "
              f"{answered:.3f} | {cites:.3f} | {calls:.2f} |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/spiqa"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--cards", type=Path, default=Path("results/cards.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/answers.jsonl"))
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    if args.score_only:
        score(list(cards_mod.load_rows(args.out)))
        return 0

    from PIL import Image

    from pramaan import patram

    elements = spiqa.read_jsonl(args.processed / "elements.jsonl")
    el = {e["element_id"]: e for e in elements}
    questions = [q for q in spiqa.read_jsonl(args.processed / "questions.jsonl") if q["split"] == "test"]
    cards = cards_mod.load(args.cards) if args.cards.exists() else {}
    sample = sample_questions(questions, args.n, args.seed)
    variants = [v for v in args.variants.split(",") if v]

    ids = [e["element_id"] for e in elements]
    bm25 = retrieve.BM25([f"{e['caption']}\n{cards_mod.clean_text(cards.get(e['element_id'], {}).get('text', ''))}" for e in elements])
    papers = sorted({e["paper_id"] for e in elements})
    rng = random.Random(args.seed + 1)

    done = {(r["question_id"], r["variant"]) for r in cards_mod.load_rows(args.out)} if args.out.exists() else set()
    print(f"{len(sample)} questions x {len(variants)} settings, {len(done)} replies already stored, "
          f"{len(cards)} cards")
    model, processor = patram.load(token=os.environ.get("HF_TOKEN"))
    saver = Checkpoint(args.out.parent, every=5)
    cache = rerank.Cache(args.out.parent / "rerank_test.jsonl")
    dev_file = args.out.parent / "a6_rerank_dev.json"
    method = (json.loads(dev_file.read_text(encoding="utf-8")).get("chosen") if dev_file.exists() else None) or "patram"

    def image_of(e):
        return Image.open(args.data_dir / e["image_path"]).convert("RGB")

    for i, q in enumerate(sample, 1):
        ranked = [ids[j] for j in retrieve.rank(bm25.scores(q["question"]))[:6]]
        other = rng.choice([p for p in papers if p != q["paper_id"]])
        # The probe uses the best matches inside another paper, so its evidence looks relevant.
        probe = [e for e in (ids[j] for j in retrieve.rank(bm25.scores(q["question"]))) if e.startswith(other)][:3]
        reranked = None
        if "rerank1/image+card" in variants and (q["question_id"], "rerank1/image+card") not in done:
            s = rerank.score_candidates(cache, q["question_id"], q["question"], ranked[:5], el, image_of,
                                        model, processor)
            reranked = rerank.order(ranked[:5], s, method)
        for v in variants:
            if (q["question_id"], v) in done:
                continue
            evidence = evidence_for(v, q, el, cards, ranked, probe, reranked)
            images = [Image.open(args.data_dir / el[ev.element_id]["image_path"]).convert("RGB")
                      for ev in evidence if ev.with_image]
            reply = patram.ask(model, processor, answer.build_prompt(q["question"], evidence), images,
                               max_new_tokens=160)
            parsed = answer.parse(reply.text, evidence)
            row = {"question_id": q["question_id"], "variant": v, "question": q["question"],
                   "gold_answer": q["answer"], "reference": q["reference"],
                   "evidence": [ev.element_id for ev in evidence], "reply": reply.text,
                   "answer": parsed.answer, "cited": parsed.cited, "abstained": parsed.abstained,
                   "seconds": round(reply.seconds, 2), "rerank_method": method}
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        saver.tick(message=f"answers: {i} questions")
        if i % 10 == 0:
            print(f"{i}/{len(sample)} questions", flush=True)

    saver.push(message="answers: done")
    score(list(cards_mod.load_rows(args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
