# Pramaan

**Checkable answers from research papers, in your language.**

Pramaan answers questions across many research papers and shows the figure or
table each answer comes from. When the papers do not hold the answer, it says
so instead of guessing. Questions can be asked in English, Hindi or Malayalam.

Built for Track 2 ("Read, then retrieve") of the Patram Innovision Hackathon by
BharatGen. Figures and tables are read by
[Patram 1.5](https://huggingface.co/bharatgenai/Patram1.5-7B), BharatGen's 7B
open-weight document model.

> Hackathon build, 26-28 December 2026. Every number below comes from a script
> in this repository; `python eval.py` reprints all of them from the committed
> result files without a GPU.

## How it works

```
question (en / hi / ml)
  │  IndicTrans2 to English, numbers, units, equations and terms masked
  ▼
search over every figure and table of every paper
  │  BM25 (+ Param2-Embedding) over caption + Patram "evidence card"
  ▼
abstention-driven answering with Patram
  │  top 1 figure (image + card) ─NOT FOUND→ top 3 ─NOT FOUND→ top 6
  ▼
answer with citations [E1], or "not in these papers"
  │  translated back, masked spans restored
  ▼
answer + the cited figure, its card, and the search trace
```

1. **Evidence cards.** Patram reads each figure and table once and writes a
   card: tables as Markdown, charts and diagrams as JSON (Patram's own
   prompts), photos as one sentence. Cards make a figure's contents
   searchable; a caption alone rarely names the numbers or rows a question
   asks about.
2. **Search across papers.** A question is matched against all 1,115 figures
   and tables of the 118 papers, not one known paper.
3. **Cited answers or abstention.** Patram answers from numbered evidence and
   cites it, or replies NOT FOUND.
4. **Abstention-driven search.** Start with the single best match; widen only
   when Patram says the evidence does not answer.
5. **Language layer.** Hindi and Malayalam questions are matched with
   Param2-Embedding or translated with IndicTrans2. Numbers, units, LaTeX,
   citation markers and names like BLEU or ResNet-50 are masked before
   translation, so they cannot be mistranslated.

## Results so far

Data: [SPIQA](https://huggingface.co/datasets/google/spiqa) test-A (118
papers, 1,115 figures and tables, 666 questions, CC-BY-4.0). Questions are
split by paper into dev (119, for tuning) and test (547, for reporting).
Details and caveats: [docs/RESULTS.md](docs/RESULTS.md).

| | Question | Status |
|---|---|---|
| M1 | Can Patram run on a free GPU? | Yes: Kaggle 2×T4, FP16, median 11 s per figure or table |
| A1 | What should represent a figure in the index? | Caption-only BM25: R@5 0.731 (95% CI 0.695-0.764); tables worst (0.626). Card rows pending |
| A2 | What should Patram read when answering? | Running |
| A3 | Abstention-driven vs fixed search depth | Running |
| A4 | Hindi and Malayalam questions | Running |

Found while building (dev questions only, n=12): with a strict "answer only
from the evidence" instruction Patram refused 67% of questions even when shown
the right figure; a looser wording answers 92% and still refuses 75% of
another paper's figures. Answer rate and refusal rate have to be reported
together.

## Reproduce

```bash
pip install -e ".[dev]"
python scripts/prepare_spiqa.py   # SPIQA test-A, pinned revision (~450 MB)
python eval.py                    # every table, from results/ (no GPU)
pytest                            # 42 unit tests
```

GPU steps (Patram cards, answers, Param2-Embedding, IndicTrans2) run in one
command on a free Kaggle notebook: see [docs/KAGGLE.md](docs/KAGGLE.md).
Model and dataset revisions are pinned in code.

| Step | Script | Output |
|---|---|---|
| Data | `scripts/prepare_spiqa.py` | `data/processed/` |
| Evidence cards | `scripts/build_cards.py` | `results/cards.jsonl` |
| A1 retrieval | `scripts/eval_retrieval.py` | `results/a1_retrieval.json` |
| A2, A3 answering | `scripts/eval_answers.py` | `results/answers.jsonl` |
| A4 language | `scripts/eval_language.py` | `results/a4_language.json` |
| Prompt choice (dev only) | `scripts/tune_prompt.py` | `results/tune_prompt.jsonl` |
| Demo | `app.py` | Gradio link |

## Layout

```
pramaan/     library: spiqa loader, chunker, Patram wrapper, cards, retrieval,
             answering, metrics, translation, end-to-end pipeline
scripts/     one script per step above
annotations/ human-written Hindi and Malayalam questions (evaluation only)
results/     result files the tables are computed from
docs/        PLAN (milestones), RESULTS (numbers and caveats), KAGGLE (GPU runs)
```

## Data rules

Only public, openly licensed papers are used. No personal documents. Test
questions are never used for tuning; prompts and settings are chosen on dev
questions only.
