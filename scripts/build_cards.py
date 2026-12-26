"""M3: build Patram evidence cards for SPIQA test-A figures and tables.

Run on a GPU after scripts/prepare_spiqa.py:

    python scripts/build_cards.py                  # all 1,115 elements
    python scripts/build_cards.py --split dev      # only the dev papers
    python scripts/build_cards.py --limit 20       # a quick check

Appends one JSON line per element to results/cards.jsonl and skips elements
already there, so a stopped run continues where it left off. Needs HF_TOKEN.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan import cards, patram, spiqa  # noqa: E402
from pramaan.checkpoint import Checkpoint  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/spiqa"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("results/cards.jsonl"))
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--limit", type=int, help="stop after this many new cards")
    parser.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    args = parser.parse_args()

    elements = spiqa.read_jsonl(args.processed / "elements.jsonl")
    split_by_paper = {q["paper_id"]: q["split"] for q in spiqa.read_jsonl(args.processed / "questions.jsonl")}
    for e in elements:
        e["split"] = split_by_paper.get(e["paper_id"], "test")
    if args.split != "all":
        elements = [e for e in elements if e["split"] == args.split]
    done = cards.done_ids(args.out)
    todo = [e for e in cards.order_for_build(elements) if e["element_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(elements)} elements selected, {len(todo)} still to do -> {args.out}")
    if not todo:
        return 0

    model, processor = patram.load(dtype=args.dtype, token=os.environ.get("HF_TOKEN"))
    print(f"loaded Patram as {model.dtype}")

    times, start = [], time.time()
    saver = Checkpoint(args.out.parent, every=25)
    for i, e in enumerate(todo, 1):
        prompt, max_tokens = cards.prompt_for(e["kind"])
        image = Image.open(args.data_dir / e["image_path"]).convert("RGB")
        answer = patram.ask(model, processor, prompt, [image], max_new_tokens=max_tokens)
        cards.append(args.out, cards.Card(
            element_id=e["element_id"], paper_id=e["paper_id"], kind=e["kind"], prompt=prompt,
            text=answer.text, seconds=round(answer.seconds, 2), new_tokens=answer.new_tokens,
            truncated=answer.new_tokens >= max_tokens,
        ))
        times.append(answer.seconds)
        saver.tick(message=f"cards: {len(done) + i}")
        if i % 10 == 0 or i == len(todo):
            eta_min = statistics.mean(times) * (len(todo) - i) / 60
            print(f"{i}/{len(todo)}  last {answer.seconds:5.1f} s  mean {statistics.mean(times):5.1f} s  "
                  f"elapsed {(time.time() - start) / 60:5.1f} min  eta {eta_min:5.1f} min", flush=True)

    saver.push(message="cards: done")
    built = cards.load(args.out)
    truncated = sum(c["truncated"] for c in built.values())
    print(f"cards in file: {len(built)}, truncated: {truncated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
