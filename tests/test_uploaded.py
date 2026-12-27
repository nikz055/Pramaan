"""The upload path: reading a PDF, picking pages, Patram calls faked."""
import pytest

from pramaan import uploaded

pdfium = pytest.importorskip("pypdfium2")


def make_pdf(path, page_texts):
    """A minimal PDF with one line of Helvetica text per page ("" = blank page)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in page_texts:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objs)} 0 R >>")
        kids.append(len(objs))
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)
    return str(path)


def test_read_pdf_pages_text_and_images(tmp_path):
    doc = uploaded.read_pdf(make_pdf(tmp_path / "p.pdf", ["Introduction to transformers",
                                                           "Table 2 BLEU scores on EN-DE"]))
    assert [p.number for p in doc.pages] == [1, 2] and not doc.truncated
    assert "BLEU" in doc.pages[1].text and doc.pages[0].image.size[0] > 500


def test_read_pdf_cut_at_max_pages_is_reported(tmp_path):
    doc = uploaded.read_pdf(make_pdf(tmp_path / "p.pdf", ["a", "b", "c"]), max_pages=2)
    assert len(doc.pages) == 2 and doc.total_pages == 3 and doc.truncated


def test_read_pdf_rejects_a_non_pdf(tmp_path):
    bad = tmp_path / "notes.pdf"
    bad.write_text("not a pdf")
    with pytest.raises(ValueError):
        uploaded.read_pdf(str(bad))


def doc_of(texts):
    return uploaded.Document("t", [uploaded.Page(i + 1, t, f"img{i + 1}") for i, t in enumerate(texts)], len(texts))


def test_candidates_put_matches_first_then_pages_without_text():
    doc = doc_of(["related work", "BLEU scores table", "", "conclusion"])
    assert uploaded.candidate_pages(doc, "BLEU score", k=4) == [1, 2]
    assert uploaded.candidate_pages(doc_of(["", ""]), "anything") == [0, 1]
    assert uploaded.candidate_pages(doc_of(["x y", "z"]), "nothing matches") == [0, 1]


def fake_score(yes_by_image):
    return lambda prompt, image: (yes_by_image.get(image, 0.1), 0.5)


def test_rerank_then_answer_cites_page_numbers():
    doc = doc_of(["BLEU results", "BLEU table", "method"])
    shown = []

    def generate(prompt, images):
        shown.append(images)
        return "The best BLEU is 28.4 [E1].", 1.0

    r = uploaded.ask(doc, "BLEU", fake_score({"img2": 0.9, "img1": 0.3}), generate)
    assert shown == [["img2"]] and r.pages == [2] and r.answer == "The best BLEU is 28.4." and not r.abstained


def test_not_found_widens_then_abstains_and_bad_citations_are_dropped():
    doc = doc_of(["BLEU a", "BLEU b", "BLEU c", "BLEU d"])
    replies = iter(["NOT FOUND", "It is 3 [E2] [E9]."])
    r = uploaded.ask(doc, "BLEU", fake_score({}), lambda p, imgs: (next(replies), 1.0))
    assert r.pages == [2] and "NOT FOUND" in r.steps[2] and "[E9]" not in r.answer
    r = uploaded.ask(doc, "BLEU", fake_score({}), lambda p, imgs: ("NOT FOUND", 1.0))
    assert r.abstained and r.pages == [] and r.answer == ""


def test_uncited_answer_says_which_page_is_shown():
    r = uploaded.ask(doc_of(["BLEU"]), "BLEU", fake_score({}), lambda p, imgs: ("It is 3.", 1.0))
    assert r.pages == [1] and "no page cited" in r.steps[-1]


def test_answer_prompt_numbers_pages_in_image_order():
    pages = [uploaded.Page(7, "x" * 3000, None), uploaded.Page(2, "", None)]
    prompt = uploaded.answer_prompt(pages, "Q?")
    assert prompt.index("[E1] Page 7") < prompt.index("[E2] Page 2") and " ..." in prompt
