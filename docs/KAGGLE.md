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
!git clone https://github.com/nikz055/Pramaan.git
%cd Pramaan
!pip install -q -e .
```

Cell 2: pass the token to the script without printing it.

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
```

Cell 3: run it (the first run downloads about 16 GB).

```python
!python scripts/smoke_test.py
```

It prints one line per sample page (time, tokens, check result), then a
verdict. **GO** means every required check passed and the median time per
table/field request is at most 60 seconds. The full report, including every
answer, is written to `outputs/smoke_test.json`; download it and add the
numbers to the README.

If loading fails with a transformers error, check the installed version with
`!pip show transformers` (the model card was tested with 4.57.6 and torch
2.10.0; Kaggle's preinstalled torch may differ).
