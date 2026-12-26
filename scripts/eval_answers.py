"""A2: what should Patram read when it answers?

For a fixed sample of test questions, Patram answers under several settings
and every reply is stored in results/answers.jsonl (resumable):

  oracle/card         the right figure's caption + card text, no image
  oracle/image        the right figure's caption + its image
  oracle/image+card   caption + image + card
  top3/cards          the top 3 retrieved figures (BM25 on caption + card), text only
  top3/cards+image1   the same, plus the image of the top-ranked figure
  probe/other-paper   the top 3 figures from a different paper: the right reply is NOT FOUND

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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan import answer, metrics, retrieve, spiqa, textmetrics  # noqa: E402
from pramaan import cards as cards_mod  # noqa: E402

VARIANTS = ["oracle/card", "oracle/image", "oracle/image+card",
            "top3/cards", "top3/cards+image1", "probe/other-paper"]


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
                 probe_ids: list[str]) -> list[answer.Evidence]:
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
    if variant == "probe/other-paper":
        return [ev(e) for e in probe_ids[:3]]
    raise ValueError(variant)


def score(rows: list[dict]) -> None:
    print("| Setting | n | ROUGE-L | token F1 | answered | cites right figure |")
    print("|---|---:|---:|---:|---:|---:|")
    for v in VARIANTS:
        rs = [r for r in rows if r["variant"] == v]
        if not rs:
            continue
        if v.startswith("probe"):
            abst = metrics.mean(1.0 if r["abstained"] else 0.0 for r in rs)
            print(f"| {v} (should abstain) | {len(rs)} | - | - | {1 - abst:.3f} | - |")
            continue
        rl = [0.0 if r["abstained"] else textmetrics.rouge_l(r["answer"], r["gold_answer"]) for r in rs]
        f1 = [0.0 if r["abstained"] else textmetrics.token_f1(r["answer"], r["gold_answer"]) for r in rs]
        answered = metrics.mean(0.0 if r["abstained"] else 1.0 for r in rs)
        cites = metrics.mean(1.0 if r["reference"] in r["cited"] else 0.0 for r in rs)
        lo, hi = metrics.bootstrap_ci(rl)
        print(f"| {v} | {len(rs)} | {metrics.mean(rl):.3f} ({lo:.3f}-{hi:.3f}) | {metrics.mean(f1):.3f} | "
              f"{answered:.3f} | {cites:.3f} |")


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

    for i, q in enumerate(sample, 1):
        ranked = [ids[j] for j in retrieve.rank(bm25.scores(q["question"]))[:3]]
        other = rng.choice([p for p in papers if p != q["paper_id"]])
        # The probe uses the best matches inside another paper, so its evidence looks relevant.
        probe = [e for e in (ids[j] for j in retrieve.rank(bm25.scores(q["question"]))) if e.startswith(other)][:3]
        for v in variants:
            if (q["question_id"], v) in done:
                continue
            evidence = evidence_for(v, q, el, cards, ranked, probe)
            images = [Image.open(args.data_dir / el[ev.element_id]["image_path"]).convert("RGB")
                      for ev in evidence if ev.with_image]
            reply = patram.ask(model, processor, answer.build_prompt(q["question"], evidence), images,
                               max_new_tokens=160)
            parsed = answer.parse(reply.text, evidence)
            row = {"question_id": q["question_id"], "variant": v, "question": q["question"],
                   "gold_answer": q["answer"], "reference": q["reference"],
                   "evidence": [ev.element_id for ev in evidence], "reply": reply.text,
                   "answer": parsed.answer, "cited": parsed.cited, "abstained": parsed.abstained,
                   "seconds": round(reply.seconds, 2)}
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if i % 10 == 0:
            print(f"{i}/{len(sample)} questions", flush=True)

    score(list(cards_mod.load_rows(args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
