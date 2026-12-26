"""A4: does the system still find the right figure when the question is in
Hindi or Malayalam, and do numbers and terms survive translation?

Retrieval (the same 150 test questions as A2, pool of 1,115 figures and tables,
documents = caption + Patram card):

  en  bm25                      original English question (reference)
  en  param2                    Param2-Embedding on the English question
  xx  param2-direct             Param2-Embedding on the Hindi/Malayalam question, English documents
  xx  translate+bm25            IndicTrans2 to English, then BM25
  xx  rrf(translate+bm25, param2-direct)

Questions in Hindi and Malayalam are machine-translated from English with
IndicTrans2 ("mt"). Questions written by a person in
annotations/questions_human.csv (columns question_hi, question_ml; empty
cells are skipped) are scored too ("human"). Machine-translated questions
alone are an optimistic test, since the same model translates them back.

Translation preservation: every SPIQA gold answer in the sample is translated
to Hindi and Malayalam with and without masking; we count how many numbers,
units, equations and technical terms appear verbatim in the output.

    python scripts/eval_language.py            # GPU advised (Param2 1.4B + IndicTrans2 2 x 200M)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan import cards as cards_mod  # noqa: E402
from pramaan import metrics, retrieve, spiqa, translate  # noqa: E402

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("eval_answers", Path(__file__).with_name("eval_answers.py"))
eval_answers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_answers)


def recall_rows(name: str, rankings: list[list[int]], qs: list[dict], ids: list[str]) -> dict:
    r1 = [metrics.recall_at([ids[i] for i in r[:10]], q["reference"], 1) for r, q in zip(rankings, qs)]
    r5 = [metrics.recall_at([ids[i] for i in r[:10]], q["reference"], 5) for r, q in zip(rankings, qs)]
    lo, hi = metrics.bootstrap_ci(r5)
    print(f"| {name} | {len(qs)} | {metrics.mean(r1):.3f} | {metrics.mean(r5):.3f} ({lo:.3f}-{hi:.3f}) |", flush=True)
    return {"name": name, "n": len(qs), "r@1": metrics.mean(r1), "r@5": metrics.mean(r5), "r@5_ci": [lo, hi],
            "per_question_r@5": r5}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--cards", type=Path, default=Path("results/cards.jsonl"))
    parser.add_argument("--human", type=Path, default=Path("annotations/questions_human.csv"))
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--langs", default="hi,ml")
    parser.add_argument("--out", type=Path, default=Path("results/a4_language.json"))
    args = parser.parse_args()

    from pramaan import encoders

    elements = spiqa.read_jsonl(args.processed / "elements.jsonl")
    ids = [e["element_id"] for e in elements]
    cards = cards_mod.load(args.cards) if args.cards.exists() else {}
    docs = [f"{e['caption']}\n{cards_mod.clean_text(cards.get(e['element_id'], {}).get('text', ''))}" for e in elements]
    test = [q for q in spiqa.read_jsonl(args.processed / "questions.jsonl") if q["split"] == "test"]
    sample = eval_answers.sample_questions(test, args.n, args.seed)
    print(f"{len(sample)} questions, {len(cards)} cards")

    tr = translate.Translator()
    enc = encoders.get("param2")
    bm25 = retrieve.BM25(docs)
    doc_vecs = enc.encode(docs, is_query=False)

    def dense_rank(texts):
        return [retrieve.rank(retrieve.cosine_scores(v, doc_vecs)) for v in enc.encode(texts, is_query=True)]

    def bm25_rank(texts):
        return [retrieve.rank(bm25.scores(t)) for t in texts]

    report = {"retrieval": [], "translations": {}, "preservation": []}
    print("\n| Setting | n | R@1 | R@5 (95% CI) |\n|---|---:|---:|---:|")
    en_q = [q["question"] for q in sample]
    report["retrieval"].append(recall_rows("en bm25", bm25_rank(en_q), sample, ids))
    report["retrieval"].append(recall_rows("en param2", dense_rank(en_q), sample, ids))

    for lang in args.langs.split(","):
        sets = {"mt": (sample, tr.translate(en_q, "en", lang))}
        if args.human.exists():
            with args.human.open(encoding="utf-8") as f:
                human = {r["question_id"]: r[f"question_{lang}"].strip() for r in csv.DictReader(f)
                         if r.get(f"question_{lang}", "").strip()}
            hq = [q for q in sample if q["question_id"] in human]
            if hq:
                sets["human"] = (hq, [human[q["question_id"]] for q in hq])
        for kind, (qs, texts) in sets.items():
            report["translations"][f"{lang}/{kind}"] = dict(zip([q["question_id"] for q in qs], texts))
            back = tr.translate(texts, lang, "en")
            direct = dense_rank(texts)
            via_en = bm25_rank(back)
            tag = f"{lang} ({kind})"
            report["retrieval"].append(recall_rows(f"{tag} param2-direct", direct, qs, ids))
            report["retrieval"].append(recall_rows(f"{tag} translate+bm25", via_en, qs, ids))
            report["retrieval"].append(recall_rows(f"{tag} rrf", [retrieve.rrf([a, b]) for a, b in zip(via_en, direct)],
                                                   qs, ids))

    print("\nTranslation of gold answers: numbers, units, equations and terms kept verbatim")
    print("| Language | masking | kept | of |\n|---|---|---:|---:|")
    answers = [q["answer"] for q in sample]
    for lang in args.langs.split(","):
        for protect in (False, True):
            outs = tr.translate(answers, "en", lang, protect=protect)
            kept = total = 0
            for src, out in zip(answers, outs):
                k, t = translate.preserved(src, out)
                kept, total = kept + k, total + t
            print(f"| {lang} | {'on' if protect else 'off'} | {kept} ({kept / max(total, 1):.1%}) | {total} |", flush=True)
            report["preservation"].append({"lang": lang, "masking": protect, "kept": kept, "total": total,
                                           "examples": list(zip(answers[:5], outs[:5]))})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
