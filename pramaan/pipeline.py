"""The whole question-to-answer path, as the demo runs it.

question (English, Hindi or Malayalam)
  -> English (IndicTrans2, numbers and terms masked)      [if not English]
  -> BM25 over caption + Patram card of every figure/table
  -> Patram re-ranks the top 5 by looking at each image (A6, pramaan/rerank.py)
  -> abstention-driven answering with Patram:
       top 1 (image + card) -> top 3 (cards + top image) -> top 6 (cards),
       widening only when Patram replies NOT FOUND
  -> answer translated back, with the cited figures and their cards.

claim (check) or paragraph (audit), English
  -> "Table 2" style references removed, BM25 over the chosen paper's figures
  -> read, then judge (A5 two-step): Patram fills in the claim's blanked numbers
     and picks its comparison word from the top match (image + card), and code
     compares the reading with the claim: SUPPORTED / REFUTED / UNCLEAR; a claim
     with neither is asked directly. On UNCLEAR the next match, up to 3
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from . import answer, claimcheck, claims, retrieve, spiqa
from . import cards as cards_mod
from . import pages as pages_mod
from . import rerank as rerank_mod

CASCADE = [(1, True), (3, True), (6, False)]   # (how many figures, include the top image)


@dataclass
class Result:
    question: str
    question_en: str
    answer: str                      # in the asked language
    answer_en: str
    abstained: bool
    cited: list[dict] = field(default_factory=list)   # element dicts with "card"
    steps: list[str] = field(default_factory=list)    # what the cascade tried


@dataclass
class Check:
    claim: str
    verdict: str                     # SUPPORTED, REFUTED or UNCLEAR
    reason: str                      # what Patram says it read
    evidence: dict | None = None     # the deciding element, with "card"
    steps: list[str] = field(default_factory=list)


class Pramaan:
    def __init__(self, data_dir: Path = Path("data/spiqa"), processed: Path = Path("data/processed"),
                 cards_path: Path = Path("results/cards.jsonl"), translate_questions: bool = True,
                 rerank_k: int = 5, rerank_method: str = "patram",
                 pages_path: Path = Path("results/element_pages.jsonl")):
        self.data_dir = data_dir
        self.elements = spiqa.read_jsonl(processed / "elements.jsonl")
        page_of = pages_mod.load(pages_path)   # PDF page of each element, None if not found
        for e in self.elements:
            e["page"] = page_of.get(e["element_id"])
        self.by_id = {e["element_id"]: e for e in self.elements}
        self.cards = cards_mod.load(cards_path) if cards_path.exists() else {}
        self.docs = [f"{e['caption']}\n{self.card(e['element_id'])}" for e in self.elements]
        self.bm25 = retrieve.BM25(self.docs)
        self.translator = None
        self.translate_questions = translate_questions
        self.model = self.processor = None
        self.rerank_k, self.rerank_method = rerank_k, rerank_method

    def card(self, eid: str) -> str:
        return cards_mod.clean_text(self.cards.get(eid, {}).get("text", ""))

    def load_models(self):
        from . import patram
        self.model, self.processor = patram.load(token=os.environ.get("HF_TOKEN"))
        if self.translate_questions:
            try:
                from .translate import Translator
                self.translator = Translator()
            except Exception as exc:   # gated model not accepted, or toolkit missing
                print(f"translation unavailable, English only: {exc}")

    def search(self, question_en: str, k: int = 6, paper_id: str | None = None) -> list[str]:
        ids = [self.elements[i]["element_id"] for i in retrieve.rank(self.bm25.scores(question_en))]
        if paper_id:
            ids = [e for e in ids if self.by_id[e]["paper_id"] == paper_id]
        return ids[:k]

    def image(self, el: dict):
        from PIL import Image
        return Image.open(self.data_dir / el["image_path"]).convert("RGB")

    def rerank(self, text: str, ranked: list[str], kind: str = "question") -> tuple[list[str], float]:
        """Patram re-orders the first rerank_k figures by its yes-score; the
        rest keep the search order. A no-op before the model is loaded."""
        if not self.rerank_k or self.model is None:
            return ranked, 0.0
        from . import patram
        head, scores, seconds = ranked[:self.rerank_k], {}, 0.0
        for eid in head:
            el = self.by_id[eid]
            s = patram.yes_probability(self.model, self.processor,
                                       rerank_mod.build_prompt(text, el["caption"], kind), [self.image(el)])
            scores[eid], seconds = s.p_yes, seconds + s.seconds
        return rerank_mod.order(head, scores, self.rerank_method) + ranked[self.rerank_k:], seconds

    def ask_pdf(self, doc, question: str, lang: str = "en"):
        """Answer from an uploaded paper's pages (pramaan/uploaded.py). Demo only, not evaluated.
        Returns (answer shown to the user, uploaded.PageAnswer, English question)."""
        from . import patram, uploaded

        self._need_translator(lang)
        q_en = question
        if lang != "en" and self.translator:
            q_en = self.translator.translate([question], lang, "en")[0]

        def score(prompt, image):
            s = patram.yes_probability(self.model, self.processor, prompt, [image])
            return s.p_yes, s.seconds

        def generate(prompt, images):
            reply = patram.ask(self.model, self.processor, prompt, images, max_new_tokens=160)
            return reply.text, reply.seconds

        result = uploaded.ask(doc, q_en, score, generate)
        shown = result.answer or "Not found in this paper."
        if lang != "en" and self.translator:
            shown = self.translator.translate([shown], "en", lang)[0]
        return shown, result, q_en

    def _need_translator(self, lang: str) -> None:
        if lang != "en" and self.translator is None:
            raise RuntimeError("The translation model is not loaded, so only English questions work right now.")

    def ask(self, question: str, lang: str = "en", paper_id: str | None = None) -> Result:
        from PIL import Image

        from . import patram

        self._need_translator(lang)
        q_en = question
        if lang != "en" and self.translator:
            q_en = self.translator.translate([question], lang, "en")[0]
        ranked = self.search(q_en, paper_id=paper_id)
        steps, parsed, evidence = [], None, []
        ranked, seconds = self.rerank(q_en, ranked)
        if seconds:
            steps.append(f"Patram re-ranked the top {min(self.rerank_k, len(ranked))} figures ({seconds:.1f} s)")
        for k, with_image in CASCADE:
            evidence = [answer.Evidence(e, self.by_id[e]["caption"], self.card(e), with_image and i == 0)
                        for i, e in enumerate(ranked[:k])]
            images = [Image.open(self.data_dir / self.by_id[ev.element_id]["image_path"]).convert("RGB")
                      for ev in evidence if ev.with_image]
            reply = patram.ask(self.model, self.processor, answer.build_prompt(q_en, evidence), images,
                               max_new_tokens=160)
            parsed = answer.parse(reply.text, evidence)
            if answer.refuses(reply.text):
                parsed = answer.Parsed("", [], True)
            steps.append(f"top {k}: {'NOT FOUND' if parsed.abstained else 'answered'} ({reply.seconds:.1f} s)")
            if not parsed.abstained:
                break
        answer_en = "" if parsed.abstained else parsed.answer
        shown = answer_en or "Not found in these papers."
        if lang != "en" and self.translator:
            shown = self.translator.translate([shown], "en", lang)[0]
        cited_ids = parsed.cited or ([] if parsed.abstained else [evidence[0].element_id])
        if not parsed.cited and not parsed.abstained:
            steps.append(f"no figure cited; showing {evidence[0].element_id}, the top match it was shown")
        cited = [{**self.by_id[e], "card": self.card(e)} for e in cited_ids]
        return Result(question, q_en, shown, answer_en, parsed.abstained, cited, steps)

    def check(self, claim: str, paper_id: str | None = None, max_tries: int = 3,
              method: str = "twostep") -> Check:
        """Check one claim against the best-matching figures, widening on UNCLEAR.
        method "twostep" reads then judges; "onestep" asks for the verdict."""
        from . import patram

        query = claims.strip_references(claim)
        steps, verdict, eid = [], claimcheck.Verdict(claimcheck.UNCLEAR, "No matching figure."), None
        for eid in self.search(query, k=max_tries, paper_id=paper_id):
            el = self.by_id[eid]
            ev = [answer.Evidence(eid, el["caption"], self.card(eid), True)]
            image = self.image(el)
            spent = [0.0]

            def read(prompt: str) -> str:
                reply = patram.ask(self.model, self.processor, prompt, [image], max_new_tokens=32)  # noqa: B023 (called in this iteration)
                spent[0] += reply.seconds  # noqa: B023
                return reply.text

            verdict = claimcheck.two_step(query, ev, read)[0] if method == "twostep" else None
            if verdict is None:
                reply = patram.ask(self.model, self.processor, claimcheck.build_prompt(query, ev), [image],
                                   max_new_tokens=64)
                verdict, spent[0] = claimcheck.parse(reply.text), reply.seconds
            steps.append(f"{eid}: {verdict.verdict} ({spent[0]:.1f} s)")
            if verdict.verdict != claimcheck.UNCLEAR:
                break
        evidence = {**self.by_id[eid], "card": self.card(eid)} if eid else None
        return Check(claim, verdict.verdict, verdict.reason, evidence, steps)

    def audit(self, paragraph: str, paper_id: str | None = None, limit: int = 8) -> list[Check]:
        """Check every sentence of a summary that states a result."""
        checkable = [s for s in claims.sentences(paragraph)
                     if claims.RESULT_CUE.search(s) or claims.result_numbers(s) or claims.FLIP_WORD.search(s)]
        return [self.check(s, paper_id) for s in checkable[:limit]]
