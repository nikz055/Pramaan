"""Reproduce every results table from the committed result files. No GPU.

    python scripts/prepare_spiqa.py      # once: downloads SPIQA test-A (pinned revision)
    python eval.py

What each table needs:
  A1 retrieval (BM25 rows)   data/processed + results/cards.jsonl   recomputed here
  A1 retrieval (dense rows)  results/a1_retrieval.json              printed from the GPU run
  A2 / A3 answering          results/answers.jsonl                  re-scored here
  A4 language                results/a4_language.json              printed from the GPU run
  A5 claim checking          results/a5_claims_test.jsonl           re-scored here
  A6 re-ranking (dev, test)  results/rerank_<split>.jsonl          re-scored here; test only once
                             results/a6_rerank_test.json shows the GPU run finished it
A missing file skips its table with a note. Exit code 1 if any script failed.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)


FAILED: list[str] = []


def run(*args: str) -> None:
    if subprocess.run([sys.executable, *args], cwd=ROOT, check=False).returncode != 0:
        FAILED.append(args[0])
        print(f"FAILED: {' '.join(args)}")


def main() -> int:
    if not (ROOT / "data/processed/elements.jsonl").exists():
        print("data/processed is missing: run  python scripts/prepare_spiqa.py  first")
        return 1

    section("A1  Retrieval: what represents a figure or table (BM25, test split)")
    run("scripts/eval_retrieval.py", "--out", str(RESULTS / "a1_bm25_rescored.json"))

    a1 = RESULTS / "a1_retrieval.json"
    section("A1  Retrieval with Param2-Embedding (from the GPU run)")
    if a1.exists():
        data = json.loads(a1.read_text(encoding="utf-8"))
        print("| Setup | n | R@1 | R@5 (95% CI) | R@10 | MRR |\n|---|---:|---:|---:|---:|---:|")
        for r in data["results"]:
            s = r["summary"]
            lo, hi = s["r@5_ci"]
            print(f"| {r['name']} | {r['n']} | {s['r@1']:.3f} | {s['r@5']:.3f} ({lo:.3f}-{hi:.3f}) | "
                  f"{s['r@10']:.3f} | {s['mrr']:.3f} |")
    else:
        print(f"skipped: {a1.relative_to(ROOT)} not found")

    answers = RESULTS / "answers.jsonl"
    section("A2 / A3  Answering: what Patram reads, and abstention-driven search")
    if answers.exists():
        run("scripts/eval_answers.py", "--score-only", "--out", str(answers))
    else:
        print(f"skipped: {answers.relative_to(ROOT)} not found")

    a4 = RESULTS / "a4_language.json"
    section("A4  Hindi and Malayalam (from the GPU run)")
    if a4.exists():
        data = json.loads(a4.read_text(encoding="utf-8"))
        print("| Setting | n | R@1 | R@5 (95% CI) |\n|---|---:|---:|---:|")
        for r in data["retrieval"]:
            lo, hi = r["r@5_ci"]
            print(f"| {r['name']} | {r['n']} | {r['r@1']:.3f} | {r['r@5']:.3f} ({lo:.3f}-{hi:.3f}) |")
        print("\n| Language | masking | kept verbatim | of |\n|---|---|---:|---:|")
        for p in data["preservation"]:
            print(f"| {p['lang']} | {'on' if p['masking'] else 'off'} | {p['kept']} "
                  f"({p['kept'] / max(p['total'], 1):.1%}) | {p['total']} |")
    else:
        print(f"skipped: {a4.relative_to(ROOT)} not found")

    a5 = RESULTS / "a5_claims_test.jsonl"
    section("A5  Claim checking against the paper's own figures and tables")
    if a5.exists():
        run("scripts/eval_claims.py", "--score-only", "--split", "test", "--out-dir", str(RESULTS))
    else:
        print(f"skipped: {a5.relative_to(ROOT)} not found")

    pages = RESULTS / "element_pages.jsonl"
    section("Page citations: PDF page of each figure and table (scripts/locate_pages.py)")
    if pages.exists():
        import collections
        import csv
        rows = [json.loads(line) for line in pages.read_text(encoding="utf-8").splitlines() if line.strip()]
        print("| Method | Elements |\n|---|---:|")
        for m, c in collections.Counter(r["method"] for r in rows).most_common():
            print(f"| {m} | {c} ({c / len(rows):.1%}) |")
        check = ROOT / "annotations/pages_check.csv"
        if check.exists():
            got = collections.Counter(r["matches"] for r in csv.DictReader(check.open(encoding="utf-8")))
            print(f"\nHand check of {sum(got.values())} sampled elements: " + ", ".join(f"{k} {v}" for k, v in got.items()))
    else:
        print(f"skipped: {pages.relative_to(ROOT)} not found")

    for split in ("dev", "test"):
        cache, done = RESULTS / f"rerank_{split}.jsonl", RESULTS / f"a6_rerank_{split}.json"
        section(f"A6  Patram re-ranks the top 5 figures that search found ({split} split)")
        if cache.exists() and done.exists():
            run("scripts/eval_rerank.py", "--split", split, "--score-only", "--out-dir", str(RESULTS))
        else:
            missing = cache if not cache.exists() else done
            print(f"skipped: {missing.relative_to(ROOT)} not found (the GPU run has not finished this split)")
    if FAILED:
        print(f"\n{len(FAILED)} script(s) failed: {', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
