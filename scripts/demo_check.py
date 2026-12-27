"""Run every demo path once on the GPU, without Gradio, before going live.

    python scripts/demo_check.py

Ask (English, Hindi, an unanswerable question), Check a claim (a true sentence
and its changed twin), Audit a summary, and Your own paper (a 3-page PDF made
from SPIQA figure images, so it has no text layer). Each step prints ok or
FAIL with the error and its time; peak GPU memory is printed at the end. A
failure in one step does not stop the others, and the exit code is 1 if any
step failed.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan import claims, pages, uploaded  # noqa: E402
from pramaan.pipeline import Pramaan  # noqa: E402

failed = []


def step(name, fn):
    start = time.perf_counter()
    try:
        detail = fn()
        print(f"ok    {name} ({time.perf_counter() - start:.1f} s): {detail}", flush=True)
    except Exception as exc:   # report every failure, keep checking the other paths
        failed.append(name)
        print(f"FAIL  {name} ({time.perf_counter() - start:.1f} s): {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc(limit=3)


def main() -> int:
    import torch

    system = Pramaan()
    step("load models", lambda: (system.load_models(), f"translator={'yes' if system.translator else 'no'}")[1])
    if system.model is None:
        print("Patram did not load; nothing else can run.")
        return 1

    def ask(q, lang="en"):
        r = system.ask(q, lang)
        where = "; ".join(pages.cite(c) for c in r.cited) or "-"
        return f"abstained={r.abstained} | {r.answer[:120]!r} | {where} | {' / '.join(r.steps)}"

    step("ask (en)", lambda: ask("Which model has the highest BLEU score on the EN-IT task?"))
    step("ask (not in the papers)", lambda: ask("What is the boiling point of water on Mars in this study?"))
    step("ask (hi)", lambda: ask("EN-IT कार्य पर किस मॉडल का BLEU स्कोर सबसे अधिक है?", "hi"))

    chunks = [json.loads(line) for line in Path("data/processed/chunks.jsonl").open(encoding="utf-8")]
    built = claims.build(claims.mine(system.elements, chunks), 10, seed=1)
    for c in built[:2]:
        label = "check (planted twin)" if c["planted"] else "check (original)"
        step(label, lambda c=c: (lambda r: f"{r.verdict} | {r.reason[:100]!r} | "
                                 f"{pages.cite(r.evidence) if r.evidence else '-'}")(system.check(c["claim"], c["paper_id"])))
    if len(built) >= 2:
        paragraph = f"{built[0]['claim']} {built[1]['claim']}"
        step("audit", lambda: [f"{r.verdict}" for r in system.audit(paragraph, built[0]["paper_id"])])

    def own_paper():
        from PIL import Image

        imgs = [Image.open(system.data_dir / e["image_path"]).convert("RGB") for e in system.elements[:3]]
        path = Path(tempfile.mkdtemp()) / "upload.pdf"
        imgs[0].save(path, save_all=True, append_images=imgs[1:])
        doc = uploaded.read_pdf(str(path))
        shown, r, _ = system.ask_pdf(doc, system.elements[1]["caption"][:80])
        return f"pages={r.pages} abstained={r.abstained} | {shown[:100]!r} | {' / '.join(r.steps)}"

    step("your own paper (3-page scan)", own_paper)

    if torch.cuda.is_available():
        peaks = [torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())]
        print("peak GPU memory: " + ", ".join(f"GPU{i} {p:.1f} GiB" for i, p in enumerate(peaks)))
    print("all demo paths ran" if not failed else f"FAILED: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
