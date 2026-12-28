# Pramaan: checkable answers from research papers, in your language

Track 2 ("Read, then retrieve"), Patram Innovision Hackathon by BharatGen.
Code: https://github.com/nikz055/Pramaan. Every number comes from a result
file in `results/`; `python eval.py` reprints them without a GPU. Dev-set
numbers are marked (dev); everything else is on the 547 test questions.

## 1. Problem

Researchers in India increasingly meet papers through AI summaries and
chat-with-PDF tools, where a wrong number looks exactly like a right one.
Text search sees a figure only through its caption: on SPIQA, caption search
puts the right figure first for 53% of questions, weakest on tables. SARAL
makes research shareable in Indian languages; Pramaan makes it **checkable**:
every answer cites the figure and PDF page it rests on, it says "not in these
papers" when that is true, and a claim can be checked against the paper's own
figures.

## 2. Approach

1. **Evidence cards.** Patram 1.5 reads each of the 1,115 figures and tables
   of 118 papers once, with its own parsing prompts: tables to Markdown, charts
   and diagrams to JSON, photos to one sentence.
2. **Search across papers.** BM25 and Param2-Embedding over caption + card,
   all papers at once; each element's PDF page is found by matching its
   caption in the arXiv PDF.
3. **Patram re-ranks (A6)** the top 5 by the probability of "Yes" to "does
   this figure hold what the question needs?": one forward pass per figure.
4. **Cited answers or abstention (A2, A3).** Patram answers from numbered
   evidence and cites it, or replies NOT FOUND; on NOT FOUND the search widens
   (top 1, then 3, then 6).
5. **Claim checking (A5), read then judge.** Asked "is this supported?",
   vision-language models lean towards yes (MuSciClaims, 2025). Pramaan never
   shows Patram the claim's value: numbers are blanked and the comparison word
   becomes "[higher or lower]"; Patram fills them in from the figure and code
   compares. A true claim and its altered copy give Patram the *same* prompt.
   "Audit" runs this on every result sentence of a summary.
6. **Indian languages (A4).** Hindi and Malayalam questions via
   Param2-Embedding retrieval or IndicTrans2 translation; numbers, units,
   LaTeX and names like BLEU are masked so they cannot be mistranslated.

## 3. Evaluation

**Benchmark:** SPIQA test-A (Google, CC-BY-4.0): 666 questions, each answered
by one figure or table. Split by paper into dev (119 questions, all tuning)
and test (547, all reporting). Nothing is trained.

**Baselines:** caption alone (what a PDF text layer gives) vs Patram's cards;
card vs image; BM25 order vs Patram re-ranking; one-step verdict vs
read-then-judge.

**Claims (A5):** sentences from the papers that point at one figure (true),
each with a planted twin with one number or comparison word changed (false):
70 test pairs. An AI assistant labelled every pair from the sentence text
(not yet spot-checked by a person); 42 are *verified* (the twin is really
wrong and the figure can settle the claim). Results are reported on both.

**Scoring:** recall@k, top-1; ROUGE-L and token F1 for answers (SPIQA's
L3Score needs a GPT-4o judge); refusals on another paper's figures; claim
accuracy, detection, false alarms. 95% bootstrap intervals throughout.

## 4. Results

| Question | Baseline | Pramaan | Reference |
|---|---|---|---|
| A1 find the right figure among 1,115 (R@5) | caption 0.731 (0.695-0.764) | caption + card **0.868** (0.839-0.896); tables 0.626 -> 0.892 | - |
| A6 right figure first, within the paper | BM25 (caption + card) 70.6% (dev) / 76.8% | Patram re-rank 81.5% (dev) / **79.2%** (+2.4, CI -1.5 to +6.2: not significant) | GPT-4o 85.6%, Gemini 1.5 Flash 86.2% (SPIQA, all images shown) |
| A2 answer quality with the right figure (ROUGE-L, 150 questions) | card only 0.301 (0.267-0.336) | image 0.306, image + card 0.294 (0.265-0.324): no difference; cites the right figure 86% -> 89% | GPT-4o 42.2, LLaVA-1.5-7B fine-tuned 36.0, zero-shot 34.7 |
| A3 answers vs refusals (150 questions) | fixed top 3 cards: answers 78%, right figure cited 65% | adaptive: answers 99%, right figure 70%, 1.06 Patram calls; refuses another paper's figures 68% | not measured by SPIQA |
| A5 claim check, 42 verified pairs (accuracy) | one-step 60.7% (50.0-71.4): catches 40% of planted errors, 10% false alarms | read then judge **70.2%** (60.7-79.8): catches 71%, 29% false alarms | MuSciClaims: most VLMs 0.3-0.5 F1, best 0.72 |
| A4 Hindi / Malayalam questions (R@5, 150, machine-translated) | English 0.853 | Hindi **0.853**, Malayalam 0.840 (translate + Param2 fused); masking keeps 89% / 88% of numbers and terms verbatim, vs 35% / 36% without | - |

Speed on a free Kaggle 2xT4 (float16), from the card build: an evidence card
takes 19-25 s for tables and charts and 2 s for photos (the M1 smoke test's
11 s median was five short sample pages); all 1,115 cards take about 6 GPU-hours,
once. An answer takes a median 5.6 s of Patram time (one figure with its card); re-ranking
adds 6.3 s per question (7.3 figures scored).

**Finding:** letting Patram read every figure and table once, and indexing
what it read, is what makes figures findable: the right one lands in the top 5
among 1,115 for **86.8%** of test questions instead of 73.1% (+13.7 points,
95% CI +10.4 to +17.2), and **91.0%** combined with Param2-Embedding; tables
gain most (62.6% -> 89.2%). Read-then-judge removes most of the "supported"
bias in claim checks (50% -> 26%) at the cost of more false alarms.

## 5. Failures and limits

- **Cut-off cards.** 82% of chart cards and 80% of diagram cards hit the
  length cap, so later data series are missing from search. Answers and claim
  checks also see the image, which covers part of it.
- **Claim set noise.** The word-flip rule often changes a location ("lower
  part of Table 2", "lower arm") rather than a result: only 42 of 70 pairs are
  verified, and only 3 verified pairs change a number. The labels were made by
  an AI assistant from the sentence text and are not yet spot-checked by a
  person.
- **Read-then-judge checks only numbers and comparison words**, the kinds of
  error we plant; a claim wrong in another way (wrong dataset, wrong model)
  can pass. Claims with neither would fall back to the one-step verdict; none
  of the 70 pairs did. Read-then-judge triples false alarms (10% -> 29%): a
  misread blank refutes a true claim.
- **Instruction wording swings abstention**: a strict "only from the
  evidence" prompt refused 67% of dev questions even with the right figure
  (12-question tuning run, reply file not kept).
- **Re-ranking did not hold on test.** Patram's yes-probability re-ranking
  gained +10.9 points on dev but +2.4 on test (not significant); fusing it
  with BM25 gained +3.5 (CI +1.3 to +5.7) on test, but was not the order we
  chose on dev, so we report Patram alone.
- **Different setups from published numbers.** SPIQA's models see all of a
  paper's images at once and are judged by GPT-4o; we compare on ROUGE-L only.
- **Pages found by caption matching.** SPIQA's crops carry no page numbers;
  we find each caption in the arXiv PDF: 1,111 of 1,115 placed, 28 of 30
  sampled placements confirmed by eye (2 unsure), 4 shown as "page unknown".
- **Machine-translated questions** make the language results look better
  than real questions would. No question was written by a person. In the
  demo, IndicTrans2 split "EN-IT" in a Hindi question, and Pramaan abstained.

## 6. Next steps

Raise the card length cap for charts; mine number claims from table cards;
re-rank with Patram inside the claim check; run Patram in 8-bit on a single
16 GB GPU and measure the accuracy cost; test on scanned Indian theses
(Shodhganga) where the PDF text layer fails entirely.
