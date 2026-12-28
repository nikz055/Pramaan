# Pramaan: instructions for AI agents

Pramaan is a research-paper assistant for Track 2 ("Read, then retrieve") of
the BharatGen Patram Innovision Hackathon. Deadline: 28 December 2026, 11:59 PM
IST. Its value is that every answer can be traced to a real figure or table,
and that it says NOT FOUND rather than guess.

**Optimise for being correct, verifiable and honest about what it cannot
establish, not for looking intelligent.** Priority when trading off:
evidence correctness > reproducibility > demo reliability > speed > code
elegance > polish. Close to the deadline, a smaller verified change beats a
larger unverified one; no rewrites or speculative features.

## What Pramaan does (feature map)

The evaluated corpus is fixed: SPIQA test-A, 118 papers, 1,115 figure/table
crops, 666 questions; its citations name a paper and a figure or table, not a
page. The only page-level path is the demo's PDF upload, which is unmeasured.

| Feature | Code | Evaluated by |
|---|---|---|
| Evidence cards: Patram reads each figure/table once (table -> Markdown, chart/diagram -> JSON, photo -> one sentence) | `pramaan/cards.py`, `scripts/build_cards.py` | card length/truncation in `results/cards.jsonl` |
| Page of each element, from captions found in the arXiv PDFs | `pramaan/pages.py`, `scripts/locate_pages.py` | coverage + `annotations/pages_check.csv` |
| Search over caption + card, all papers at once (BM25, optional Param2-Embedding, RRF) | `pramaan/retrieve.py`, `pramaan/encoders.py` | A1 `scripts/eval_retrieval.py` |
| Patram re-ranks the top 5 by yes-probability, one forward pass per image | `pramaan/rerank.py`, `patram.yes_probability` | A6 `scripts/eval_rerank.py` |
| Cited answers or NOT FOUND; widen top 1 -> 3 -> 6 on NOT FOUND | `pramaan/answer.py`, `pramaan/pipeline.py` | A2/A3 `scripts/eval_answers.py` |
| Claim check, read then judge: numbers blanked, comparison word as "[a or b]", Patram fills in, code compares | `pramaan/claimcheck.py`, `Pramaan.check` | A5 `scripts/eval_claims.py` |
| Summary audit: every result sentence checked separately | `Pramaan.audit` | via A5 |
| Hindi/Malayalam: IndicTrans2 with numbers, units, LaTeX and terms masked | `pramaan/translate.py` | A4 `scripts/eval_language.py` |
| Your own paper: upload a PDF, pages rendered, BM25 + Patram page re-rank, answer citing pages | `pramaan/uploaded.py`, `Pramaan.ask_pdf` | not evaluated (demo only) |
| Demo: Ask, Check a claim, Audit a summary, Your own paper | `app.py` (presentation only) | run it, see below |
| Every table without a GPU | `eval.py` | |
| GPU runs on Kaggle 2xT4, resumable through a private HF dataset | `scripts/run_gpu.sh`, `pramaan/checkpoint.py` | `docs/KAGGLE.md` |

## Rules that protect the evidence

- Never invent a number, comparison, citation or result. A citation must name
  an element that was actually in the evidence shown to Patram
  (`answer.parse` drops any other).
- A caption is not the figure. Do not answer from a caption as if the content
  had been read.
- Claim checking keeps its design: Patram never sees the value it checks; a
  true claim and its changed copy must produce the same prompt (tested in
  `tests/test_twostep.py`). The verdict comes from code. Missing or ambiguous
  readings are UNCLEAR, never SUPPORTED. Do not widen its scope (units,
  ranges, other claim types) without tests.
- An audit reports each sentence; never call a whole summary reliable because
  some sentences pass.
- Translation must restore masked spans exactly; fluency never outranks a
  number or a term.
- A failure must show as a failure: no fabricated success in the UI, no
  silent `except` that turns an error into a plausible answer.
- Record truncation and failures in cards instead of hiding them.

## Research discipline

- Dev questions (119) are for every choice: prompts, re-rank order, settings.
  Test questions (547) are for reporting only. Never tune on test.
- Baselines stay fixed when comparing. Same questions, same conditions.
- Every reported number must come from a file in `results/` and a script that
  reprints it. Unfinished runs are reported as unfinished.
- Our answer metric is ROUGE-L / token F1; SPIQA's L3Score uses a GPT-4o
  judge. Say so whenever comparing with published numbers; their models also
  see all of a paper's images at once.
- Measured so far (do not round up or reword):
  - caption-only BM25, test: R@5 0.731 (95% CI 0.695-0.764), within-paper top-1 62.3%
  - caption + Patram card BM25, test: R@5 0.868 (0.839-0.896), +13.7 points (CI +10.4 to +17.2);
    tables 0.626 -> 0.892
  - page numbers: 1,111 of 1,115 elements placed; 28 of 30 sampled confirmed, 2 unsure (AI check)
  - caption + card with Param2-Embedding (RRF), test: R@5 0.910 (0.887-0.934)
  - Patram re-ranking: dev 70.6% -> 81.5%; **test 76.8% -> 79.2%, +2.4 (CI -1.5 to +6.2), not significant**
  - A5 verified pairs: one-step 60.7% -> read-then-judge 70.2%; detection 40.5 -> 71.4; false alarms 9.5 -> 28.6
  - A4 (machine-translated questions): R@5 en 0.853, hi 0.853, ml 0.840; masking keeps 89% / 88% verbatim vs 35% / 36%
  - A2: ROUGE-L 0.29-0.31 for card, image, both (no difference); A3 adaptive answers 99%, refuses other paper 68%
  - A5 test set: 70 claim pairs, 42 verified (twin really wrong *and* the
    figure can settle the claim); labels in `annotations/a5_twin_check.csv`,
    written by an AI assistant from sentence text, to be spot-checked
  - 82% of chart cards and 80% of diagram cards hit the length cap
- Never present machine-translated questions as human-written.
- Data: only SPIQA (CC-BY-4.0) and other openly licensed material; no personal
  documents; no training on benchmark test data.

## How to work

1. Read the code you are changing and its tests first. Reuse what exists
   (`retrieve.BM25`, `answer.Evidence`, `patram._inputs`, `Checkpoint`, ...).
2. Keep the layering: library code in `pramaan/`, one script per experiment
   in `scripts/`, Gradio only in `app.py`. torch/transformers are imported
   inside functions so tests run without a GPU.
3. Make the smallest complete change. No unrelated refactors.
4. Any bug found becomes a test.
5. Run `bash scripts/verify.sh` before calling anything done. It runs the
   unit tests, ruff, a byte-compile of every module, a syntax check of the
   shell scripts, and `eval.py` (every table from the committed results).
6. GPU-dependent code cannot be tested locally. Say so, and say how it will
   be checked (a dev run on Kaggle before the test run).
7. Report what changed, what you ran, the actual output, and what is still
   unverified. "Tests pass" is not "it works on the GPU".

## Git

Each milestone on its own branch `mN-name`, merged into `main` with
`--no-ff`, both pushed. Commits are authored by the repository owner; do not
add AI co-author or attribution lines. Never commit tokens, `data/`, or model
weights. Do not run Save Version or Run All on the Kaggle notebook while a
run is in progress.

## Definition of done

- [ ] Behaviour matches the request; nothing unrelated changed
- [ ] `bash scripts/verify.sh` passes
- [ ] New behaviour has a test; a fixed bug has a regression test
- [ ] Citations and evidence resolve to real elements; NOT FOUND / UNCLEAR paths still work
- [ ] User-facing changes were run (or it is stated that they need a GPU run)
- [ ] No unmeasured number or untested capability is stated as fact
- [ ] The report says exactly what was and was not verified
