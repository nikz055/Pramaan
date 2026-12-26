# Pramaan

**Checkable answers from research papers, in your language.**

Pramaan answers questions across many research papers. Every answer points to
the paper, page and region it came from, and the system says "not in these
papers" when the papers do not contain the answer. Questions can be asked in
English, Hindi or Malayalam.

Built for Track 2 ("Read, then retrieve") of the Patram Innovision Hackathon by
BharatGen. The documents are read by [Patram 1.5](https://huggingface.co/bharatgenai/Patram1.5-7B),
BharatGen's 7B open-weight document model.

> Status: work in progress (hackathon build, 26-28 December 2026). No results
> are claimed yet; every number in this repository will come from `eval.py`.

## Idea

1. **Prose** comes from the PDF's own text layer, which is cheap and accurate
   for born-digital papers.
2. **Patram reads only figures, tables and equations** and turns each into an
   *evidence card*: table to HTML, chart to JSON, equation to LaTeX, linked to
   its caption.
3. **Retrieval** fuses keyword search (BM25) and dense search
   (Param2-Embedding) with reciprocal-rank fusion.
4. **Answering**: Patram reads the top pages and cards, then answers with
   citations or abstains. An abstention widens the search and retries.
5. **Language layer**: Hindi and Malayalam questions are searched directly with
   Param2-Embedding; answers are translated with IndicTrans2, with numbers,
   units and equations locked so they cannot be mistranslated.

## Experiments

All run on [SPIQA](https://huggingface.co/datasets/google/spiqa) test-A
(118 papers, 666 questions, CC-BY-4.0).

| | Question | Metric |
|---|---|---|
| A1 | What should represent a figure or table in the index? | Recall@1/5 by figure type |
| A2 | What should Patram read when answering? | Answer accuracy |
| A3 | Does abstention-driven search beat a fixed search depth? | Wrong-answer rate, pages read |
| A4 | Native-language questions vs English | Recall@5, numbers preserved |

See [docs/PLAN.md](docs/PLAN.md) for the milestones and
[docs/KAGGLE.md](docs/KAGGLE.md) to run on a free Kaggle GPU.

## Data rules

Only public, openly licensed papers are used. No personal documents. Benchmark
test data is never used for training.
