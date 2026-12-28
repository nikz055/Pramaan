# Pramaan

**Checkable answers from research papers, in your language.**

Pramaan answers questions across many research papers and shows the figure or
table each answer comes from. When the papers do not hold the answer, it says
so instead of guessing. It also checks claims about a paper (a sentence, or
every result in a summary) against the paper's own figures. Questions can be
asked in English, Hindi or Malayalam.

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
Patram re-ranks the top 5 by looking at each image (yes-probability)
  ▼
abstention-driven answering with Patram
  │  top 1 figure (image + card) ─NOT FOUND→ top 3 ─NOT FOUND→ top 6
  ▼
answer with citations [E1], or "not in these papers"
  │  translated back, masked spans restored
  ▼
answer + the cited figure, its card, and the search trace

claim, or every result sentence of a summary
  │  "Table 2" references removed; search within the chosen paper
  ▼
read, then judge: numbers blanked, "higher" -> "[higher or lower]";
Patram fills them in from the figure, code compares with the claim
  ▼
SUPPORTED / REFUTED / UNCLEAR, with the figure and what Patram read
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
5. **Patram re-ranks.** Search proposes the top 5 figures; Patram sees each
   image and the share of "Yes" in its first reply token re-orders them. One
   forward pass per figure, nothing generated.
6. **Claim checking, read then judge.** Patram never sees the value it is
   checking: a true claim and a copy with that number or word changed give it
   the same question, so its reading cannot lean towards "supported" (the
   bias MuSciClaims reports for most vision-language models).
7. **Language layer.** Hindi and Malayalam questions are matched with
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
| A1 | What should represent a figure in the index? | **Caption + Patram card: R@5 0.868** (95% CI 0.839-0.896) vs caption only 0.731 (0.695-0.764), +13.7 points (CI +10.4 to +17.2), test, 547 questions; **0.910** with Param2-Embedding fused. Tables: 0.626 -> 0.892 |
| A2 | What should Patram read when answering? | With the right figure, card / image / both score the same (ROUGE-L 0.301 / 0.306 / 0.294, 150 test questions); image + card cites the right figure most (89%) |
| A3 | Abstention-driven vs fixed search depth | Adaptive (top 1 -> 3 -> 6 on NOT FOUND): answers 99%, cites the right figure 70%, 1.06 Patram calls; refuses another paper's figures 68% |
| A4 | Hindi and Malayalam questions | R@5 English 0.853, Hindi 0.853, Malayalam 0.840 (150 machine-translated questions); masking keeps 89% / 88% of numbers and terms verbatim instead of 35% / 36% |
| A5 | Can it catch a wrong claim about a paper's own figure? One-step vs read-then-judge | 42 verified pairs: accuracy 60.7% -> **70.2%**, planted errors caught 40% -> 71%, false alarms 10% -> 29% |
| A6 | Does Patram re-ranking pick the right figure? | Dev 70.6% -> 81.5%; **test 76.8% -> 79.2%** (+2.4, CI -1.5 to +6.2, not significant) |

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
pytest                            # unit tests
```

GPU steps (Patram cards, answers, Param2-Embedding, IndicTrans2) run in one
command on a free Kaggle notebook: see [docs/KAGGLE.md](docs/KAGGLE.md).

To try the demo yourself on a free Kaggle GPU (about 10 minutes), open the
[Kaggle notebook](https://www.kaggle.com/code/nikhilrajiv/pramaan-demo-cited-answers-from-research-papers), click Copy & Edit and follow its steps. The same
notebook is in [notebooks/pramaan_kaggle_demo.ipynb](notebooks/pramaan_kaggle_demo.ipynb).
Model and dataset revisions are pinned in code.

| Step | Script | Output |
|---|---|---|
| Data | `scripts/prepare_spiqa.py` | `data/processed/` |
| Evidence cards | `scripts/build_cards.py` | `results/cards.jsonl` |
| A1 retrieval | `scripts/eval_retrieval.py` | `results/a1_retrieval.json` |
| A2, A3 answering | `scripts/eval_answers.py` | `results/answers.jsonl` |
| A4 language | `scripts/eval_language.py` | `results/a4_language.json` |
| A5 claim checking | `scripts/eval_claims.py` | `results/a5_claims_test.jsonl` |
| A6 re-ranking | `scripts/eval_rerank.py` | `results/rerank_test.jsonl` |
| Prompt choice (dev only) | `scripts/tune_prompt.py` | `results/tune_prompt.jsonl` |
| Demo | `app.py` | Gradio link |

## Layout

```
pramaan/     library: spiqa loader, chunker, Patram wrapper, cards, retrieval,
             answering, metrics, translation, end-to-end pipeline
scripts/     one script per step above
annotations/ Hindi and Malayalam questions; labels for the A5 claim pairs
results/     result files the tables are computed from
docs/        PLAN (milestones), RESULTS (numbers and caveats), KAGGLE (GPU runs)
```

## Your own paper (demo only)

The demo's fourth tab takes an uploaded PDF: pages are rendered and their text
layer read (pypdfium2), BM25 picks 4 pages, Patram re-ranks them by looking at
each page, then answers citing **page numbers** or says it is not in the
paper. No cards are built for uploads. This path has not been evaluated.

## Known limits

- **Translation can mangle short codes.** IndicTrans2 turned the Hindi for
  "the EN-IT task" into "EN - ... the IT task"; search then missed the table
  and Pramaan answered "not found" (it abstained instead of guessing).
  Hyphenated codes like EN-IT are not in the masked set.

- **Cut-off cards.** 82% of chart cards and 80% of diagram cards reach the
  length cap, so their later data series are not searchable. Answering and
  claim checks also see the image.
- **Claim set.** The word-flip rule often changes a location ("lower part of
  Table 2", "lower arm") instead of a result. All 70 test pairs are labelled
  in `annotations/a5_twin_check.csv`; 42 are verified, and only 3 of those
  change a number. The labels were written by an AI assistant from the
  sentence text, for us to spot-check; A5 is reported on all pairs and on the
  verified ones.
- **Read-then-judge covers numbers and comparison words only**, the kinds of
  error A5 plants. Other claims fall back to the one-step verdict.
- **Page numbers come from matching captions in the arXiv PDFs**
  (`scripts/locate_pages.py`): 1,111 of 1,115 elements placed (993 by caption
  text, 118 by a "Figure N:" label); 4 are shown as "page unknown". A check of
  30 sampled elements against page thumbnails, by an AI assistant, found 28
  matches and 2 unsure (`annotations/pages_check.csv`). The uploaded-paper
  tab cites pages too but is unmeasured.
- **Different setups from published results.** SPIQA's models see all of a
  paper's images at once and are scored by a GPT-4o judge; we report ROUGE-L,
  which anyone can re-run.
- **Language results** use machine-translated questions unless marked as
  human-written, which flatters them.

## Data rules

Only public, openly licensed papers are used. No personal documents. Test
questions are never used for tuning; prompts and settings are chosen on dev
questions only.
