# Pramaan: checkable answers from research papers, in your language

Track 2 ("Read, then retrieve"), Patram Innovision Hackathon by BharatGen.
Code: https://github.com/nikz055/Pramaan. Every number comes from a result
file in `results/`; `python eval.py` reprints them without a GPU. Dev-set
numbers are marked (dev); everything else is on the 547 test questions.

> DRAFT. Numbers marked **[run]** are filled in from the GPU run of 27-28 Dec.

## 1. Problem

Students and researchers in India read papers in English, increasingly through
AI summaries, chat-with-PDF tools and short videos. Text-based search sees a
figure only through its caption: on SPIQA, caption search puts the right
figure first for 53% of questions (R@1 0.527), weakest on tables. And an
answer rarely shows which figure it came from. A wrong number in a summary looks exactly
like a right one. Platforms such as SARAL make research shareable in Indian
languages; Pramaan makes it **checkable**: every answer shows the figure or
table it rests on, it says "not in these papers" when that is the truth, and a
claim about a paper can be checked against the paper's own figures.

## 2. Approach

1. **Evidence cards.** Patram 1.5 reads each of the 1,115 figures and tables
   of 118 papers once, with its own parsing prompts: tables to Markdown, charts
   and diagrams to JSON, photos to one sentence.
2. **Search across papers.** BM25 (and Param2-Embedding) over caption + card,
   over all papers at once.
3. **Patram re-ranks what search found (A6).** For the top 5 figures Patram is
   shown each image and asked whether it holds what the question needs; the
   probability of "Yes" in its first token re-orders them. One forward pass
   per figure, no text generated.
4. **Cited answers or abstention (A2, A3).** Patram answers from numbered
   evidence and cites it, or replies NOT FOUND; on NOT FOUND the search widens
   (top 1, then 3, then 6).
5. **Claim checking (A5), read then judge.** Asked "is this claim
   supported?", vision-language models lean towards yes (MuSciClaims, 2025).
   Pramaan never shows Patram the claim's value: result numbers are blanked and
   the comparison word becomes "[higher or lower]". Patram fills the blanks
   from the figure; plain code compares its reading with the claim. A true
   claim and a copy with that number or word changed give Patram the *same*
   question, so its reading cannot lean towards either. The same check runs
   on every result sentence of a summary ("Audit").
6. **Indian languages (A4).** Hindi and Malayalam questions via
   Param2-Embedding retrieval or IndicTrans2 translation; numbers, units,
   LaTeX and names like BLEU are masked so they cannot be mistranslated.

## 3. Evaluation

**Benchmark:** SPIQA test-A (Google, CC-BY-4.0): 666 questions, each answered
by one figure or table. Split by paper into dev (119 questions, all tuning)
and test (547, all reporting). Nothing is trained.

**Baselines:** the caption alone (what a PDF text layer gives) against
Patram's cards; card text against the image; BM25 order against Patram's
re-ranking; a one-step verdict against read-then-judge.

**Claims (A5):** sentences from the papers that point at one figure (true),
each with a planted twin with one number or comparison word changed (false):
70 test pairs. An AI assistant labelled every pair from the sentence text
(we checked **[n]** of them); 42 are *verified* (the twin is really
wrong and the figure can settle the claim). Results are reported on both.

**Scoring:** recall@k and top-1; ROUGE-L and token F1 for answers (SPIQA's
own L3Score needs GPT-4o as judge, which organisers cannot re-run exactly);
answer rate together with refusal rate on another paper's figures; claim
accuracy, detection, false alarms and "supported bias". 95% bootstrap
intervals throughout.

## 4. Results

| Question | Baseline | Pramaan | Reference |
|---|---|---|---|
| A1 find the right figure among 1,115 (R@5) | caption 0.731 (0.695-0.764) | caption + card **0.868** (0.839-0.896); tables 0.626 -> 0.892 | - |
| A6 right figure first, within the paper | BM25 (caption + card) 70.6% (dev) / **[run]** | Patram re-rank 81.5% (dev) / **[run]** | GPT-4o 85.6%, Gemini 1.5 Flash 86.2% (SPIQA, all images shown) |
| A2 answer quality with the right figure (ROUGE-L) | card only **[run]** | image + card **[run]** | GPT-4o 42.2, LLaVA-1.5-7B fine-tuned 36.0, zero-shot 34.7 |
| A3 answers vs refusals | fixed top 3 **[run]** | adaptive **[run]** | not measured by SPIQA |
| A5 claim check, verified pairs (accuracy) | one-step **[run]** | read then judge **[run]** | MuSciClaims: most VLMs 0.3-0.5 F1, best 0.72 |
| A4 Hindi / Malayalam questions (R@5) | English **[run]** | translated **[run]** | - |

Speed on a free Kaggle 2xT4 (float16), from the card build: an evidence card
takes 19-25 s for tables and charts and 2 s for photos (the M1 smoke test's
11 s median was five short sample pages); all 1,115 cards take about 6 GPU-hours,
once. A question costs **[run]** s.

**Finding:** **[one sentence once the numbers are in]**

## 5. Failures and limits

- **Cut-off cards.** 82% of chart cards and 80% of diagram cards hit the
  length cap, so later data series are missing from search. Answers and claim
  checks also see the image, which covers part of it.
- **Claim set noise.** The word-flip rule often changes a location ("lower
  part of Table 2", "lower arm") rather than a result: only 42 of 70 pairs are
  verified, and only 3 verified pairs change a number. The labels were made by
  an AI assistant from the sentence text; **[n rows checked by us, or "not yet
  spot-checked"]**.
- **Read-then-judge checks only numbers and comparison words**, the kinds of
  error we plant; a claim wrong in another way (wrong dataset, wrong model)
  can pass, and claims with neither fall back to the one-step verdict (so the
  read-then-judge rows include **[n]** one-step verdicts).
- **Instruction wording swings abstention.** A strict "only from the
  evidence" wording made Patram refuse 67% of questions even with the right
  figure; ours answers 92% and still refuses 75% of another paper's figures
  (12 dev questions; that run's reply file was not kept, so it re-runs on a
  GPU only).
- **Different setups from published numbers.** SPIQA's models see all of a
  paper's images at once and are judged by GPT-4o; we compare on ROUGE-L only.
- **Pages found by caption matching.** SPIQA's crops carry no page numbers;
  we find each caption in the arXiv PDF: 1,111 of 1,115 placed, 28 of 30
  sampled placements confirmed by eye (2 unsure), 4 shown as "page unknown".
- **Machine-translated questions** make the language results look better
  than real questions would. **[human-written questions: n / none]**

## 6. Next steps

Raise the card length cap for charts; mine number claims from table cards;
re-rank with Patram inside the claim check; run Patram in 8-bit on a single
16 GB GPU and measure the accuracy cost; test on scanned Indian theses
(Shodhganga) where the PDF text layer fails entirely.
