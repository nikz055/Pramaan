# Human-written questions (A4)

`questions_human.csv` holds the first 60 questions of the fixed A2/A4 test
sample. Fill `question_hi` (Hindi) and `question_ml` (Malayalam) with the
question as you would naturally ask it in that language, not a word-for-word
translation. Keep numbers, model names and dataset names as they are written
in English (BLEU, ResNet-50, 27.3). Leave a cell empty to skip it.

These are evaluation data only: they are never used to tune anything.
`scripts/eval_language.py` scores every filled cell as a "human" row next to
the machine-translated ("mt") rows.
