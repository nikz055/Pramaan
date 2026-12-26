# Running on Kaggle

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

## M3 evidence cards (background run, about 4 hours)

Building cards for all 1,115 figures and tables takes an estimated 3.5-5.5
GPU-hours, too long to babysit. Run it as a background "commit":

1. In the same notebook, replace Cell 3 with:

   ```python
   !python scripts/prepare_spiqa.py
   !python scripts/build_cards.py --limit 10
   !python scripts/build_cards.py
   ```

   The `--limit 10` line is a quick check that prints timings first; the second
   line continues from where it stopped.
2. Top right: **Save Version > Save & Run All (Commit)**. Kaggle runs the whole
   notebook on its own, up to 12 hours, and you can close the browser.
3. When it finishes, open the version's **Output** tab and download
   `Pramaan/results/cards.jsonl` (a few MB).

The card file is committed to the repository, so retrieval and evaluation can
be re-run without a GPU.

If loading fails with a transformers error, check the installed version with
`!pip show transformers` (the model card was tested with 4.57.6 and torch
2.10.0; Kaggle's preinstalled torch may differ).
