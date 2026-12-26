"""SPIQA test-A: papers, their figures and tables, and the questions about them.

SPIQA (Pramanick et al., NeurIPS 2024, CC-BY-4.0) gives, for each paper, the
figure and table images already cropped, their captions, and questions whose
answer is in one specific figure or table (the "reference"). The paper text
comes from SPIQA's extracted-paragraphs archive, one LaTeX-derived .txt per
paper.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ID = "google/spiqa"
# Pinned dataset commit, for reproducibility.
REVISION = "1774b71511f029b82089a069d75328f25fbf0705"
QUESTIONS_FILE = "test-A/SPIQA_testA.json"
IMAGES_ZIP = "test-A/SPIQA_testA_Images.zip"
PARAGRAPHS_ZIP = "SPIQA_train_val_test-A_extracted_paragraphs.zip"

KINDS = ("table", "plot", "schematic", "photo", "other")


@dataclass
class Element:
    """One figure or table of a paper."""
    element_id: str      # SPIQA image file name, e.g. "1611.04684v1-Table3-1.png"
    paper_id: str
    caption: str
    kind: str            # one of KINDS
    image_path: str      # relative to the SPIQA data folder


@dataclass
class Question:
    question_id: str     # "<paper_id>#<index>"
    paper_id: str
    question: str
    answer: str
    reference: str       # element_id of the figure or table holding the answer
    split: str           # "dev" (for tuning prompts) or "test"


def normalize_kind(content_type: str, figure_type: str) -> str:
    """Map SPIQA's noisy figure_type labels ("** Schematic.", '"plot"', "N/A",
    ...) to one of KINDS. Tables are tables whatever their figure_type says."""
    if content_type == "table":
        return "table"
    label = re.sub(r"[^a-z ()]", " ", figure_type.lower())
    for word, kind in (("plot", "plot"), ("schematic", "schematic"),
                       ("photograph", "photo"), ("table", "table")):
        if word in label:
            return kind
    return "other"


def split_of(paper_id: str, dev_fraction: float = 0.2) -> str:
    """Deterministic paper-level split. Prompts and settings are tuned on "dev"
    papers only; reported numbers come from "test" papers."""
    h = int(hashlib.sha1(paper_id.encode("utf-8")).hexdigest(), 16) % 1000
    return "dev" if h < dev_fraction * 1000 else "test"


def parse(raw: dict) -> tuple[list[Element], list[Question]]:
    """Elements and questions from the parsed SPIQA_testA.json."""
    elements, questions = [], []
    for paper_id in sorted(raw):
        paper = raw[paper_id]
        for element_id in sorted(paper["all_figures"]):
            fig = paper["all_figures"][element_id]
            elements.append(Element(
                element_id=element_id, paper_id=paper_id, caption=fig["caption"].strip(),
                kind=normalize_kind(fig["content_type"], fig["figure_type"]),
                image_path=f"SPIQA_testA_Images/{paper_id}/{element_id}",
            ))
        for i, qa in enumerate(paper["qa"]):
            questions.append(Question(
                question_id=f"{paper_id}#{i}", paper_id=paper_id,
                question=qa["question"].strip(), answer=qa["answer"].strip(),
                reference=qa["reference"], split=split_of(paper_id),
            ))
    return elements, questions


def load(data_dir: Path) -> tuple[list[Element], list[Question]]:
    raw = json.loads((data_dir / Path(QUESTIONS_FILE).name).read_text(encoding="utf-8"))
    return parse(raw)


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(asdict(row) if hasattr(row, "__dataclass_fields__") else row,
                               ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
