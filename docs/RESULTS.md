# Results log

Every number here comes from a script in this repository. The JSON report of
each run is kept under `results/` once the run is final.

## M1: Patram smoke test (26 Dec 2026)

Setup: Kaggle, GPU T4 x2, float16 (`device_map="auto"`), Python 3.13.16,
transformers 4.57.6, model revision `02bef1fe`. Greedy decoding. One untimed
warm-up call. Script: `scripts/smoke_test.py`.

| Case | Seconds | New tokens | Check |
|---|---:|---:|---|
| table_markdown (one table as Markdown) | 17.3 | 177 | ok |
| key_value_json (two fields as JSON) | 4.8 | 20 | ok |
| question (free-text answer) | 6.8 | 45 | ok |
| abstention (blank form, asks for a date) | 9.9 | 82 | ok |
| full_page_markdown (whole lab report) | 82.9 | 959 | ok |

Median time of the element cases: 11.1 s, threshold 60 s: **GO**.

What it means for the plan:

- Decoding runs at roughly 10-12 tokens per second, so time is driven by output
  length. A table card of about 180 tokens takes about 17 s.
- A full-page parse takes about 83 s, so parsing every page of 118 papers
  (about 1,000+ pages) would take over 24 GPU-hours. Only figures and tables
  are parsed.
- SPIQA test-A has 1,115 figures and tables; at 11-17 s each, cards for all of
  them take an estimated 3.5-5.5 GPU-hours.

Caveat: one run, five pages, no repeat; the numbers are indicative, not a
benchmark.

## M2: data (SPIQA test-A, dataset revision `1774b715`)

Script: `scripts/prepare_spiqa.py`.

| | Count |
|---|---:|
| Papers | 118 |
| Figures and tables | 1,115 (table 452, plot 310, schematic 199, photo 132, other 22) |
| Questions | 666 (test 547, dev 119; split by paper) |
| Kind of the element that holds each answer | table 278, plot 185, schematic 122, photo 68, other 13 |
| Prose chunks | 4,486 (median 105 words) |

Notes on the data:

- Every SPIQA test-A question is answered by one specific figure or table, so
  these questions measure figure/table reading. Plain text questions are not
  part of this set.
- SPIQA's text still contains the LaTeX source of each table. It is removed
  from the prose chunks, because a real PDF text layer would not provide it;
  tables are represented by captions and Patram's cards only.
- Most texts were extracted from HTML and have no section markers, so prose is
  cited by paper and chunk number. Their math appears twice (Unicode and
  LaTeX), which adds noise to keyword search.
- Prompts and settings are tuned on the 119 dev questions only.

## M4: A1 baseline (caption only, BM25, no GPU)

Script: `python scripts/eval_retrieval.py`. 547 test questions, each matched
against all 1,115 figures and tables of the 118 papers.

| Setup | R@1 | R@5 (95% CI) | R@10 | MRR | right paper @1 |
|---|---:|---:|---:|---:|---:|
| BM25 on captions | 0.527 | 0.731 (0.695-0.764) | 0.768 | 0.619 | 0.761 |

R@5 by kind of the answering element: table 0.626 (n=222), plot 0.780
(n=164), schematic 0.865 (n=96), photo 0.815 (n=54), other 0.545 (n=11).

Tables are the weakest case for captions alone: a table caption rarely names
the numbers or rows a question asks about. This is where Patram's cards are
expected to help; the card rows are added once the M3 run finishes.

## M5: choosing the answer instruction (dev questions only)

Script: `scripts/tune_prompt.py --n 12`. Twelve dev questions, each answered
twice per wording: with the right figure's image and caption (Patram should
answer), and with the best-matching figures of another paper (Patram should
reply NOT FOUND). Kaggle 2×T4, greedy decoding.

| Wording | Answers with the right figure | ROUGE-L | Refuses another paper's figures |
|---|---:|---:|---:|
| strict ("using only the evidence above ... if it does not contain the answer") | 0.33 | 0.113 | 1.00 |
| lenient ("NOT FOUND only if none of the evidence is about the question") | 1.00 | 0.326 | 0.58 |
| **direct** ("if the evidence is about a different topic, reply NOT FOUND") | 0.92 | **0.363** | 0.75 |

Reproducibility note: the reply file of this run (`results/tune_prompt.jsonl`)
was not kept, so `eval.py` cannot reprint this table; it re-runs on a GPU with
`python scripts/tune_prompt.py --n 12`. It only chose the wording; no reported
result depends on it.

"direct" is the default from here on. Twelve questions is a small sample: the
point is the size of the gap, not the exact numbers. The strict wording makes
Patram refuse even when it is looking at the right figure, and no wording gets
both numbers to 1.0, so how often Patram answers and how often it refuses
have to be measured together (A3).
