"""Dense text encoders for retrieval.

Param2-Embedding-1.4B is BharatGen's embedding model for English and the 22
scheduled Indian languages, so the same index serves English, Hindi and
Malayalam questions. Usage follows its model card: queries get a task
instruction, documents get none, and `model.encode` returns L2-normalised
vectors.
"""
from __future__ import annotations

import os

PARAM2_ID = "bharatgenai/Param2-Embedding-1.4B"
# The model card's generic retrieval instruction. A figure-specific wording may
# do better; any change is chosen on dev questions only.
PARAM2_QUERY_INSTRUCTION = "Retrieve text based on user query."


class Param2Encoder:
    def __init__(self, model_id: str = PARAM2_ID, dimensions: int | None = 1024,
                 batch_size: int = 32, instruction: str = PARAM2_QUERY_INSTRUCTION):
        import torch
        from transformers import AutoModel, AutoTokenizer

        token = os.environ.get("HF_TOKEN")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        if self.device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8:
            dtype = torch.bfloat16
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=token)
        self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype,
                                               token=token).to(self.device).eval()
        self.dimensions, self.batch_size, self.instruction = dimensions, batch_size, instruction

    def encode(self, texts: list[str], is_query: bool):
        import numpy as np
        import torch

        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t if t.strip() else " " for t in texts[i: i + self.batch_size]]
            kwargs = {"max_length": 512}
            if self.dimensions:
                kwargs["dimensions"] = self.dimensions
            if is_query:
                kwargs["instruction"] = self.instruction
            with torch.inference_mode():
                vecs = self.model.encode(batch, self.tok, **kwargs)
            out.append(np.asarray(vecs.float().cpu() if hasattr(vecs, "cpu") else vecs, dtype=np.float32))
        return np.concatenate(out) if out else np.zeros((0, self.dimensions or 2048), dtype=np.float32)


def get(name: str):
    if name == "param2":
        return Param2Encoder()
    raise ValueError(f"unknown encoder {name!r} (known: param2)")
