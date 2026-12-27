"""Find the PDF page of every SPIQA test-A figure and table (no GPU).

    python scripts/locate_pages.py            # downloads the 118 arXiv PDFs to data/pdfs/ (not committed)

Downloads each paper at its exact arXiv version, one request every few seconds
(arXiv asks automated clients to go slowly), reads the text layers with
pypdfium2 and writes results/element_pages.jsonl: element_id, page (or null),
method (caption / label / not found / ambiguous / no pdf). Only page numbers
are kept in the repository, not the PDFs. See pramaan/pages.py for the rules.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan import pages, spiqa  # noqa: E402

USER_AGENT = "pramaan-research-script/0.1 (SPIQA page lookup)"


def download(paper_id: str, folder: Path, delay: float) -> Path | None:
    path = folder / f"{paper_id}.pdf"
    if path.exists() and path.stat().st_size > 1000:
        return path
    req = urllib.request.Request(f"https://arxiv.org/pdf/{paper_id}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    except OSError as exc:
        print(f"  {paper_id}: download failed ({exc})", flush=True)
        return None
    finally:
        time.sleep(delay)
    if not data.startswith(b"%PDF"):
        print(f"  {paper_id}: not a PDF ({len(data)} bytes)", flush=True)
        return None
    path.write_bytes(data)
    return path


def page_texts(path: Path) -> list[str]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        return [pdf[i].get_textpage().get_text_range() for i in range(len(pdf))]
    finally:
        pdf.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--pdfs", type=Path, default=Path("data/pdfs"))
    ap.add_argument("--out", type=Path, default=Path("results/element_pages.jsonl"))
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between arXiv requests")
    args = ap.parse_args()

    elements = spiqa.read_jsonl(args.processed / "elements.jsonl")
    by_paper = collections.defaultdict(list)
    for e in elements:
        by_paper[e["paper_id"]].append(e)
    args.pdfs.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, (pid, els) in enumerate(sorted(by_paper.items()), 1):
        path = download(pid, args.pdfs, args.delay)
        texts = page_texts(path) if path else []
        for e in els:
            page, method = pages.locate(e["element_id"], e["caption"], texts) if texts else (None, "no pdf")
            rows.append({"element_id": e["element_id"], "page": page, "method": method})
        if n % 10 == 0:
            print(f"{n}/{len(by_paper)} papers", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    kind = {e["element_id"]: e["kind"] for e in elements}
    print(f"\n{len(rows)} elements -> {args.out}")
    print("| Method | Elements |\n|---|---:|")
    for m, c in collections.Counter(r["method"] for r in rows).most_common():
        print(f"| {m} | {c} ({c / len(rows):.1%}) |")
    print("\nPlaced, by kind:")
    for k in sorted({*kind.values()}):
        ks = [r for r in rows if kind[r["element_id"]] == k]
        print(f"  {k}: {sum(r['page'] is not None for r in ks)}/{len(ks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
