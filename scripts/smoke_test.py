"""M1 smoke test: load Patram 1.5, run the sample pages, time each answer.

Run on a GPU machine (Kaggle 2xT4 is the target):

    python scripts/smoke_test.py

Needs HF_TOKEN in the environment (the model repository is gated). Writes
outputs/smoke_test.json and prints a go/no-go verdict. Optional extra images
(for example paper figures) can be timed too:

    python scripts/smoke_test.py --images path/to/figures --prompt chart_json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan import patram, smoke  # noqa: E402


def gpu_info() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"cuda": False}
    gpus = []
    for i in range(torch.cuda.device_count()):
        gpus.append({
            "name": torch.cuda.get_device_name(i),
            "peak_memory_gb": round(torch.cuda.max_memory_allocated(i) / 1e9, 2),
        })
    return {"cuda": True, "torch": torch.__version__, "gpus": gpus}


def preflight(model_id: str, token: str | None, allow_cpu: bool) -> list[str]:
    """Problems that would make the run fail or meaningless, found before the
    16 GB download starts. Never prints the token."""
    import torch
    from huggingface_hub import auth_check, whoami
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    problems = []
    if not torch.cuda.is_available() and not allow_cpu:
        problems.append("No GPU visible. On Kaggle: Settings > Accelerator > GPU T4 x2, "
                        "then re-run every cell (the session restarts).")
    if not token:
        problems.append("HF_TOKEN is not set. Run the cell that reads the Kaggle secret first.")
        return problems
    try:
        user = whoami(token=token)["name"]
    except Exception:
        problems.append("Hugging Face rejected HF_TOKEN (401). Check that the Kaggle secret holds "
                        "the token itself (starts with hf_) and is attached to this notebook.")
        return problems
    print(f"Hugging Face user: {user}")
    try:
        auth_check(model_id, token=token)
    except GatedRepoError:
        problems.append(f"User {user} has no access to {model_id} yet, or the token is fine-grained "
                        "without 'read access to public gated repos'.")
    except RepositoryNotFoundError:
        problems.append(f"{model_id} not found.")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=patram.MODEL_ID)
    parser.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--images", type=Path, help="folder of extra images to time")
    parser.add_argument("--prompt", default="chart_json", choices=sorted(patram.PROMPTS),
                        help="prompt used for --images")
    parser.add_argument("--out", type=Path, default=Path("outputs/smoke_test.json"))
    parser.add_argument("--allow-cpu", action="store_true", help="run without a GPU (very slow)")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    import transformers

    print(f"python {platform.python_version()}, transformers {transformers.__version__}")
    problems = preflight(args.model_id, token, args.allow_cpu)
    if problems:
        print("\nPRE-FLIGHT FAILED:")
        for p in problems:
            print(" -", p)
        return 2
    model, processor = patram.load(args.model_id, args.dtype, token)
    print(f"loaded {args.model_id} as {model.dtype}")

    def asset(name: str) -> Image.Image:
        path = hf_hub_download(args.model_id, f"examples/assets/{name}", token=token,
                               revision=patram.MODEL_REVISION)
        return Image.open(path).convert("RGB")

    # One untimed warm-up call, so CUDA start-up cost does not land on case 1.
    patram.ask(model, processor, "What is this document?", [asset("lab-report.png")], max_new_tokens=16)

    results = []
    for case in smoke.CASES:
        answer = patram.ask(model, processor, case.prompt, [asset(case.asset)],
                            max_new_tokens=case.max_new_tokens)
        problems = smoke.check(case, answer.text)
        results.append({
            "case": case.name, "element": case.element, "required": case.required,
            "seconds": round(answer.seconds, 2),
            "new_tokens": answer.new_tokens, "tokens_per_second": round(answer.tokens_per_second, 1),
            "problems": problems, "answer": answer.text,
        })
        label = "FAIL" if case.required else "note"
        status = "ok" if not problems else f"{label}: " + "; ".join(problems)
        print(f"{case.name:20s} {answer.seconds:7.1f} s {answer.new_tokens:5d} tok  {status}")

    extra = []
    if args.images:
        for path in sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}):
            answer = patram.ask(model, processor, patram.PROMPTS[args.prompt], [Image.open(path).convert("RGB")])
            extra.append({"image": path.name, "prompt": args.prompt, "seconds": round(answer.seconds, 2),
                          "new_tokens": answer.new_tokens, "answer": answer.text})
            print(f"{path.name:20s} {answer.seconds:7.1f} s {answer.new_tokens:5d} tok")

    report = {"verdict": smoke.verdict(results), "environment": gpu_info(),
              "dtype": str(model.dtype), "results": results, "extra_images": extra}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    v = report["verdict"]
    print(f"\nmedian element time: {v['median_element_seconds']} s (threshold {v['threshold_seconds']} s)")
    print("failed checks:", v["failed_checks"] or "none")
    print("VERDICT:", "GO" if v["go"] else "NO-GO (see docs/PLAN.md fallback)")
    print(f"full report: {args.out}")
    return 0 if v["go"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
