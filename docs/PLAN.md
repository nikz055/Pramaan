# Plan

Deadline: 28 December 2026, 11:59 PM IST. Target submission: 9 PM IST.

Each milestone is built on its own branch (`mN-name`) and merged into `main`.

| # | Milestone | Done when |
|---|---|---|
| M0 | Scaffold | Repo layout, packaging, plan |
| M1 | Patram smoke test | Patram loads in FP16 on Kaggle 2xT4; time per figure/table measured |
| M2 | Ingest | SPIQA test-A loader; PDF text-layer chunks with page numbers |
| M3 | Evidence cards | Patram turns figures/tables/equations into cards, cached to disk |
| M4 | Retrieval | BM25 + Param2-Embedding + RRF; experiment A1 |
| M5 | Answering | Answers with citations and abstention; experiment A2 |
| M6 | Abstention-driven search | Widen-and-retry on abstention; experiment A3 |
| M7 | Language layer | Hindi/Malayalam questions, number-locked translation; experiment A4 |
| M8 | Demo | Gradio app: answer, highlighted crop, language toggle |
| M9 | Submission | `eval.py` prints every table; README results; write-up; video |

## Go/no-go after M1

If one figure or table takes more than about 60 seconds, or Patram will not
load in FP16, fall back: Patram reads only the top 3 pages at answer time and
no evidence cards are built.

## Cut order if behind

Cited brief, then page-image index, then abstention-driven search (keep plain
abstention), then Malayalam (keep Hindi). Never cut `eval.py`, the baseline
comparison or the failures section.
