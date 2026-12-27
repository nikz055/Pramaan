"""Load Patram 1.5 and ask it questions about images.

The calling convention follows BharatGen's official example
(`examples/hf_examples.py` in the bharatgenai/Patram1.5-7B repository):
the chat template writes the <|image|> placeholders, so a message only lists
`{"type": "image"}` entries, and decoding is greedy.

torch and transformers are imported inside the functions that need them, so the
pure helpers here can be tested on a machine without a GPU.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

MODEL_ID = "bharatgenai/Patram1.5-7B"
# The model runs custom code from its repository (trust_remote_code), so the
# revision is pinned: results stay reproducible and new code is never pulled in
# silently. This is the commit the M1 smoke test ran on (26 Dec 2026).
MODEL_REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"

# Prompts from the official example. Parsing tasks were trained with several
# phrasings; the official example uses these ones.
PROMPTS = {
    "page_markdown": "Parse this document to Markdown.",
    "page_html": "Parse this document page to HTML code.",
    "chart_json": "Parse this chart image to JSON.",
    "diagram_json": "Parse this diagram to JSON.",
    "diagram_mermaid": "Parse this diagram image to Mermaid code.",
    # Not in the official list: an OCR 3.0 style request (the prompt chooses
    # the region and the format).
    "table_html": "Give me this table as HTML.",
    "equation_latex": "Give me the equations on this image as LaTeX.",
}


@dataclass
class Answer:
    text: str
    seconds: float
    new_tokens: int

    @property
    def tokens_per_second(self) -> float:
        return self.new_tokens / self.seconds if self.seconds > 0 else 0.0


def build_messages(prompt: str, n_images: int, history=()) -> list[dict]:
    """Chat messages for one question about `n_images` images.

    `history` is a list of earlier (question, answer) pairs. The images go only
    into the first user turn, as in the official example.
    """
    media = [{"type": "image"} for _ in range(n_images)]
    turns = [*history, (prompt, None)]
    messages = []
    for i, (question, answer) in enumerate(turns):
        content = (media if i == 0 else []) + [{"type": "text", "text": question}]
        messages.append({"role": "user", "content": content})
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
    return messages


def pick_dtype(name: str = "auto"):
    """bfloat16 on GPUs that support it natively (compute capability 8.0+),
    float16 on older GPUs such as the T4 and P100, float32 on CPU."""
    import torch

    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def load(model_id: str = MODEL_ID, dtype: str = "auto", token: str | None = None,
         revision: str = MODEL_REVISION):
    """Return (model, processor). `device_map="auto"` spreads the weights over
    every visible GPU, so Kaggle's two T4s share the 15.5 GB of weights."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, token=token,
                                              revision=revision)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        trust_remote_code=True,
        revision=revision,
        dtype=pick_dtype(dtype),
        device_map="auto" if torch.cuda.is_available() else "cpu",
        token=token,
    ).eval()
    return model, processor


def _inputs(model, processor, prompt: str, images=(), history=()):
    messages = build_messages(prompt, len(images), history)
    text = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    kwargs = {"images": list(images)} if images else {}
    return processor(text=text, return_tensors="pt", **kwargs).to(model.device)


YES_WORDS = ("Yes", "yes", "YES", " Yes", " yes")
NO_WORDS = ("No", "no", "NO", " No", " no")


def yes_no_ids(tokenizer) -> tuple[list[int], list[int]]:
    """First-token ids of the ways a reply can start with Yes or No."""
    def first(words):
        ids = []
        for w in words:
            toks = tokenizer.encode(w, add_special_tokens=False)
            if toks and toks[0] not in ids:
                ids.append(toks[0])
        return ids
    yes, no = first(YES_WORDS), first(NO_WORDS)
    shared = set(yes) & set(no)
    return [i for i in yes if i not in shared], [i for i in no if i not in shared]


def yes_share(p_yes: float, p_no: float) -> float:
    """P(yes) / (P(yes) + P(no)); 0.5 when the model puts no weight on either."""
    total = p_yes + p_no
    return p_yes / total if total > 0 else 0.5


@dataclass
class Score:
    p_yes: float      # yes / (yes + no) for the first reply token
    seconds: float


def yes_probability(model, processor, prompt: str, images=()) -> Score:
    """How strongly Patram's first reply token is Yes rather than No: one
    forward pass, no text generated. Used to re-rank retrieved figures."""
    import torch

    inputs = _inputs(model, processor, prompt, images)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        try:
            out = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                                 output_logits=True, output_scores=True, return_dict_in_generate=True)
            steps = getattr(out, "logits", None) or out.scores
            logits = steps[0][0]
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception:   # a model whose generate cannot return logits: read the forward pass
            logits = model(**inputs).logits[0, -1]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    probs = torch.softmax(logits.float(), dim=-1)
    yes, no = yes_no_ids(processor.tokenizer)
    return Score(yes_share(float(probs[yes].sum()), float(probs[no].sum())), seconds)


def ask(model, processor, prompt: str, images=(), history=(), max_new_tokens: int = 2048) -> Answer:
    """Ask one question about zero or more PIL images and time the answer."""
    import torch

    inputs = _inputs(model, processor, prompt, images, history)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    new = out[:, inputs["input_ids"].shape[1]:]
    text_out = processor.post_process_image_text_to_text(new)[0].strip()
    return Answer(text=text_out, seconds=seconds, new_tokens=int(new.shape[1]))
