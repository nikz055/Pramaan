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
