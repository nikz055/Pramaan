"""Language layer: Hindi and Malayalam in, Hindi and Malayalam out.

Patram reads English pages, so a question in an Indian language is either
matched directly by a multilingual embedder (Param2-Embedding) or translated
to English first; the English answer is translated back.

Translation must not change what a researcher checks: numbers, units,
equations, citation markers and technical terms (BLEU, ResNet-50, F1). These
are masked with placeholders before translation and put back afterwards, and
`preserved()` measures how many survived.

IndicTrans2 (AI4Bharat, MIT licence) does the translation; it needs the
IndicTransToolkit package for its pre- and post-processing.
"""
from __future__ import annotations

import os
import re

LANGS = {"en": "eng_Latn", "hi": "hin_Deva", "ml": "mal_Mlym"}
EN_INDIC = "ai4bharat/indictrans2-en-indic-dist-200M"
INDIC_EN = "ai4bharat/indictrans2-indic-en-dist-200M"

# Order matters: longer, more specific patterns first.
PROTECT = re.compile(
    r"\$[^$]+\$"                                   # inline LaTeX
    r"|\[E\d+\]"                                   # evidence citations
    r"|[+-]?\d+(?:[.,]\d+)*\s?(?:%|±\s?\d+(?:\.\d+)?)?"  # numbers, percentages, ±
    r"|\b[A-Za-z]*[A-Z][A-Za-z]*[-_]?\d+[A-Za-z0-9]*\b"  # names with digits: ResNet-50, GPT4
    r"|\b[A-Z]{2,}[a-z]?s?\b"                      # acronyms: BLEU, CNNs, mAP-style
    r"|\b[a-z]+[A-Z][A-Za-z]+\b"                   # camelCase / mixed: word2vec-like, LaTeX-like
)
PLACEHOLDER = "<ID{}>"
PLACEHOLDER_RE = re.compile(r"<\s*ID\s*(\d+)\s*>")
OFFSET = 100   # IndicTransToolkit uses small <IDn> numbers for its own entities


def mask(text: str) -> tuple[str, list[str]]:
    """Replace protected spans with <IDn> placeholders."""
    slots: list[str] = []

    def sub(m):
        slots.append(m.group(0))
        return PLACEHOLDER.format(OFFSET + len(slots) - 1)

    return PROTECT.sub(sub, text), slots


def unmask(text: str, slots: list[str]) -> str:
    def sub(m):
        i = int(m.group(1)) - OFFSET
        return slots[i] if 0 <= i < len(slots) else m.group(0)

    return PLACEHOLDER_RE.sub(sub, text)


def protected_spans(text: str) -> list[str]:
    return [m.group(0).strip() for m in PROTECT.finditer(text)]


def preserved(source: str, translation: str) -> tuple[int, int]:
    """(spans of the source found verbatim in the translation, spans in the source)."""
    spans = protected_spans(source)
    return sum(1 for s in spans if s in translation), len(spans)


class Translator:
    """IndicTrans2 in both directions (two 200M distilled models)."""

    def __init__(self, beams: int = 5, max_length: int = 256):
        import torch
        from IndicTransToolkit.processor import IndicProcessor
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        token = os.environ.get("HF_TOKEN")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.models = {}
        for name in (EN_INDIC, INDIC_EN):
            tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True, token=token)
            model = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True, dtype=dtype,
                                                          token=token).to(self.device).eval()
            self.models[name] = (tok, model)
        self.ip = IndicProcessor(inference=True)
        self.beams, self.max_length = beams, max_length

    def translate(self, texts: list[str], src: str, tgt: str, protect: bool = True,
                  batch_size: int = 16) -> list[str]:
        import torch

        name = EN_INDIC if src == "en" else INDIC_EN
        tok, model = self.models[name]
        out = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i: i + batch_size]
            masked = [mask(t) if protect else (t, []) for t in chunk]
            batch = self.ip.preprocess_batch([m for m, _ in masked], src_lang=LANGS[src], tgt_lang=LANGS[tgt])
            inputs = tok(batch, truncation=True, padding="longest", return_tensors="pt",
                         return_attention_mask=True).to(self.device)
            with torch.inference_mode():
                # use_cache=False: IndicTrans2's remote code reads past_key_values[0][0].shape, which is None
                # under transformers 4.57's cache objects (crashed the 27-28 Dec run). Same output, slower.
                gen = model.generate(**inputs, use_cache=False, min_length=0, max_length=self.max_length,
                                     num_beams=self.beams, num_return_sequences=1)
            decoded = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            restored = self.ip.postprocess_batch(decoded, lang=LANGS[tgt])
            out.extend(unmask(t, slots) for t, (_, slots) in zip(restored, masked))
        return out
