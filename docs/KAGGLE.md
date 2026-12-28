# Running on Kaggle

To run only the demo, use the ready-made notebook: [Kaggle](https://www.kaggle.com/code/nikhilrajiv/pramaan-demo-cited-answers-from-research-papers) (Copy & Edit),
or [notebooks/pramaan_kaggle_demo.ipynb](../notebooks/pramaan_kaggle_demo.ipynb) in this repository.

Patram 1.5 needs about 15.5 GB for its weights. A free Kaggle notebook with
**GPU T4 x2** gives 2 x 16 GB; the T4 has no native bfloat16, so the model runs
in float16 split across both GPUs.

## One-time setup

1. Create a new notebook. In the right panel: **Accelerator: GPU T4 x2**,
   **Internet: on**.
2. **Add-ons > Secrets**: add a secret named `HF_TOKEN` holding a Hugging Face
   read token (huggingface.co > Settings > Access Tokens). Your account must
   already have access to `bharatgenai/Patram1.5-7B`.

## M1 smoke test

Cell 1: get the code and the versions the model card was tested with.

```python
%cd /kaggle/working
!git clone https://github.com/nikz055/Pramaan.git || git -C Pramaan pull
%cd Pramaan
!pip install -q -e .
```

The pip warnings about gradio and diffusers are expected: Patram's
transformers 4.57.6 needs an older huggingface-hub than Kaggle's preinstalled
gradio. The smoke test uses neither.

Cell 2: pass the token to the script without printing it. Use your secret's
label; the secret must be ticked (attached) for this notebook under
**Add-ons > Secrets**.

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
```

The script starts with a pre-flight check (GPU visible, token accepted, access
to Patram granted) and stops with a plain message if any of them fails.

Changing the accelerator restarts the session: run every cell again after it.

Cell 3: run it (the first run downloads about 16 GB).

```python
!python scripts/smoke_test.py
```

It prints one line per sample page (time, tokens, check result), then a
verdict. **GO** means every required check passed and the median time per
table/field request is at most 60 seconds. The full report, including every
answer, is written to `outputs/smoke_test.json`; download it and add the
numbers to the README.

## Full evaluation (one background run, about 8-9 hours)

`scripts/run_gpu.sh` runs every GPU step in order: data, evidence cards
(about 5-6 h), answers for A2/A3 (about 1.5-2 h), dense retrieval for A1 and
the language experiment A4. A step that fails is logged and skipped.

Before the run, the same Hugging Face account must have accepted the access
terms of these gated models (the token alone is not enough):

- `bharatgenai/Patram1.5-7B`
- `bharatgenai/Param2-Embedding-1.4B`
- `ai4bharat/indictrans2-en-indic-dist-200M`
- `ai4bharat/indictrans2-indic-en-dist-200M`

Then:

1. Keep Cells 1 and 2, and make Cell 3:

   ```python
   !bash scripts/run_gpu.sh
   ```
2. Top right: **Save Version > Save & Run All (Commit)**. Kaggle runs the
   notebook on its own (up to 12 hours); the browser can be closed.
3. When it finishes, the version's **Output** tab holds `Pramaan/results/`:
   `cards.jsonl`, `answers.jsonl`, `a1_retrieval.json`, `a4_language.json`
   and `run_log.txt`.

### If background runs stay queued: interactive session with saved progress

Background (commit) runs can wait a long time for a free GPU. Interactive
sessions start within a minute but can stop without warning, taking their
files with them. To use one safely, let the run save progress to a private
Hugging Face dataset:

1. Create a Hugging Face **write** token. Least access: first create a
   private dataset `pramaan-results` on your account, then a **fine-grained**
   token with write access to that one repository only.
2. Add it under **Add-ons > Secrets** with the label `hf-write`, ticked for
   this notebook.
3. Make Cell 2:

   ```python
   import os
   from kaggle_secrets import UserSecretsClient
   secrets = UserSecretsClient()
   os.environ["HF_TOKEN"] = secrets.get_secret("kaggle-pramaan")
   try:
       os.environ["HF_WRITE_TOKEN"] = secrets.get_secret("hf-write")
   except Exception:
       print("no hf-write secret: progress will not be saved")
   ```

4. **Run All** in the editor. `results/` is uploaded after every step, every
   25 cards and every 5 answered questions. If the session stops, start it
   again: the run fetches the saved files first and carries on from there.

The result files are committed to the repository, so every table can be
re-scored without a GPU (`--score-only`, or the BM25 parts of the scripts).

If loading fails with a transformers error, check the installed version with
`!pip show transformers` (the model card was tested with 4.57.6 and torch
2.10.0; Kaggle's preinstalled torch may differ).

## Demo (after the full run)

In an interactive session (GPU T4 x2) with Cells 1 and 2 run, and the run's
`results/cards.jsonl` in place (download it from the version's Output tab and
upload it, or pull it once it is committed):

```python
!python scripts/prepare_spiqa.py
!pip install -q "gradio>=5,<6" pypdfium2 IndicTransToolkit
!pip install -q transformers==4.57.6   # IndicTransToolkit can pull a different transformers
!python scripts/demo_check.py   # every demo path once, headless: ok/FAIL per step, peak GPU memory
!python app.py
```

It prints a `gradio.live` link that works for 72 hours. Patram loads once
(about a minute); each answer takes 4-15 s depending on how far the cascade
widens. The "Your own paper" tab reads up to 40 pages of an uploaded PDF and
re-ranks 4 pages per question (untimed so far).
