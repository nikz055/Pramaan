"""M2: download SPIQA test-A and write the processed files the pipeline reads.

    python scripts/prepare_spiqa.py            # data/spiqa -> data/processed

Downloads (about 440 MB, once, from the pinned dataset revision):
the test-A questions, the test-A figure/table images and the paragraphs
archive, of which only the 118 test-A papers are extracted.

Writes data/processed/elements.jsonl, questions.jsonl and chunks.jsonl.
"""
from __future__ import annotations

import argparse
import collections
import shutil
import sys
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan import spiqa, text  # noqa: E402


def fetch(name: str, data_dir: Path) -> Path:
    """Download one dataset file into data_dir (skipped if already there)."""
    target = data_dir / Path(name).name
    if not target.exists():
        cached = hf_hub_download(spiqa.REPO_ID, name, repo_type="dataset", revision=spiqa.REVISION)
        shutil.copy(cached, target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/spiqa"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)

    fetch(spiqa.QUESTIONS_FILE, args.data_dir)
    elements, questions = spiqa.load(args.data_dir)
    paper_ids = sorted({e.paper_id for e in elements})

    images_dir = args.data_dir / "SPIQA_testA_Images"
    if not images_dir.exists():
        with zipfile.ZipFile(fetch(spiqa.IMAGES_ZIP, args.data_dir)) as z:
            z.extractall(args.data_dir)

    para_dir = args.data_dir / "paragraphs"
    if len(list(para_dir.glob("*.txt"))) < len(paper_ids):
        para_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(fetch(spiqa.PARAGRAPHS_ZIP, args.data_dir)) as z:
            prefix = "SPIQA_train_val_test-A_extracted_paragraphs/"
            for pid in paper_ids:
                (para_dir / f"{pid}.txt").write_bytes(z.read(f"{prefix}{pid}.txt"))

    missing_images = [e.element_id for e in elements if not (args.data_dir / e.image_path).exists()]
    chunks = []
    for pid in paper_ids:
        chunks += text.chunk(pid, (para_dir / f"{pid}.txt").read_text(encoding="utf-8", errors="replace"))

    spiqa.write_jsonl(args.out_dir / "elements.jsonl", elements)
    spiqa.write_jsonl(args.out_dir / "questions.jsonl", questions)
    spiqa.write_jsonl(args.out_dir / "chunks.jsonl", chunks)

    splits = collections.Counter(q.split for q in questions)
    kinds = collections.Counter(e.kind for e in elements)
    by_id = {e.element_id: e for e in elements}
    ref_kinds = collections.Counter(by_id[q.reference].kind if q.reference in by_id else "missing"
                                    for q in questions)
    print(f"papers {len(paper_ids)}, elements {len(elements)}, questions {len(questions)}, chunks {len(chunks)}")
    print("question split:", dict(splits))
    print("element kinds:", dict(kinds))
    print("kind of the answering element:", dict(ref_kinds))
    print("missing images:", len(missing_images), missing_images[:5])
    print(f"written to {args.out_dir}")
    return 0 if not missing_images else 1


if __name__ == "__main__":
    raise SystemExit(main())
