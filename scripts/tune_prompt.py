"""Choose the answer instruction on DEV questions only.

For each style in pramaan.answer.STYLES, Patram answers dev questions twice:
with the right figure's image and caption (it should answer), and with the
best-matching figures of another paper (it should reply NOT FOUND).

    python scripts/tune_prompt.py --n 12
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan import answer, metrics, retrieve, spiqa, textmetrics  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/spiqa"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--styles", default=",".join(answer.STYLES))
    parser.add_argument("--out", type=Path, default=Path("results/tune_prompt.jsonl"))
    args = parser.parse_args()

    from PIL import Image

    from pramaan import patram

    elements = spiqa.read_jsonl(args.processed / "elements.jsonl")
    el = {e["element_id"]: e for e in elements}
    ids = [e["element_id"] for e in elements]
    dev = [q for q in spiqa.read_jsonl(args.processed / "questions.jsonl") if q["split"] == "dev"]
    rng = random.Random(0)
    rng.shuffle(dev)
    dev = dev[: args.n]
    bm25 = retrieve.BM25([e["caption"] for e in elements])
    papers = sorted({e["paper_id"] for e in elements})

    model, processor = patram.load(token=os.environ.get("HF_TOKEN"))
    rows = []
    for style in args.styles.split(","):
        for q in dev:
            gold = el[q["reference"]]
            other = rng.choice([p for p in papers if p != q["paper_id"]])
            probe = [e for e in (ids[j] for j in retrieve.rank(bm25.scores(q["question"]))) if e.startswith(other)][:3]
            cases = {
                "oracle/image": ([answer.Evidence(gold["element_id"], gold["caption"], "", True)],
                                 [Image.open(args.data_dir / gold["image_path"]).convert("RGB")]),
                "probe": ([answer.Evidence(e, el[e]["caption"]) for e in probe], []),
            }
            for case, (evidence, images) in cases.items():
                reply = patram.ask(model, processor, answer.build_prompt(q["question"], evidence, style=style),
                                   images, max_new_tokens=160)
                parsed = answer.parse(reply.text, evidence)
                rows.append({"style": style, "case": case, "question_id": q["question_id"],
                             "abstained": parsed.abstained, "reply": reply.text, "gold": q["answer"],
                             "rouge_l": 0.0 if parsed.abstained else textmetrics.rouge_l(parsed.answer, q["answer"])})
        rs = [r for r in rows if r["style"] == style]
        orc = [r for r in rs if r["case"] == "oracle/image"]
        prb = [r for r in rs if r["case"] == "probe"]
        print(f"{style:8s}  oracle answered {metrics.mean(not r['abstained'] for r in orc):.2f}  "
              f"ROUGE-L {metrics.mean(r['rouge_l'] for r in orc):.3f}  "
              f"probe refused {metrics.mean(r['abstained'] for r in prb):.2f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
