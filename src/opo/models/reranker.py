"""Rerankers: models that read a query and a candidate together and score how well they match."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from opo.models.tasks import instruction

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_']*|\d+")


class Reranker(Protocol):
    name: str

    def score(self, query: str, documents: Sequence[str], relation: str) -> np.ndarray: ...


class OverlapReranker:
    """Scores by shared words. For tests and as a floor that any real reranker has to beat."""

    name = "overlap"

    def score(self, query: str, documents: Sequence[str], relation: str) -> np.ndarray:
        instruction(relation)
        q = set(_WORD.findall(query.lower()))
        out = []
        for doc in documents:
            d = set(_WORD.findall(doc.lower()))
            out.append(len(q & d) / max(len(q | d), 1))
        return np.asarray(out, dtype=np.float32)


@dataclass(frozen=True)
class RerankerSpec:
    model: str
    dtype: str = "float16"
    max_tokens: int = 1024
    batch_size: int = 8
    system: str = (
        "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
        'Note that the answer can only be "yes" or "no".'
    )


class YesNoReranker:
    """A causal language model asked whether the document meets the query; the score is log P(yes).

    Only the final position is passed through the output layer. Computing vocabulary scores for every
    position of every sequence costs tens of gigabytes at these batch sizes and adds nothing.
    """

    def __init__(self, spec: RerankerSpec, device: str = "cuda") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.spec = spec
        self.name = spec.model
        self._torch = torch
        self._device = device
        self._tok = AutoTokenizer.from_pretrained(spec.model, padding_side="left")
        self._model = (
            AutoModelForCausalLM.from_pretrained(spec.model, torch_dtype=getattr(torch, spec.dtype))
            .to(device)
            .eval()
        )
        self._yes = self._tok.convert_tokens_to_ids("yes")
        self._no = self._tok.convert_tokens_to_ids("no")
        self._prefix = self._tok.encode(
            f"<|im_start|>system\n{spec.system}<|im_end|>\n<|im_start|>user\n", add_special_tokens=False
        )
        self._suffix = self._tok.encode(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False
        )

    def score(self, query: str, documents: Sequence[str], relation: str) -> np.ndarray:
        torch = self._torch
        task = instruction(relation)
        texts = [f"<Instruct>: {task}\n<Query>: {query}\n<Document>: {d}" for d in documents]
        order = np.argsort([-len(t) for t in texts])
        out = np.zeros(len(texts), dtype=np.float32)
        room = self.spec.max_tokens - len(self._prefix) - len(self._suffix)
        with torch.no_grad():
            for start in range(0, len(texts), self.spec.batch_size):
                idx = order[start : start + self.spec.batch_size]
                enc = self._tok(
                    [texts[j] for j in idx], add_special_tokens=False, truncation=True, max_length=room
                )
                ids = [self._prefix + e + self._suffix for e in enc["input_ids"]]
                batch = self._tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(self._device)
                hidden = self._model.model(**batch).last_hidden_state[:, -1, :]
                logits = self._model.lm_head(hidden)
                pair = torch.stack([logits[:, self._no], logits[:, self._yes]], dim=1).float()
                out[idx] = torch.log_softmax(pair, dim=1)[:, 1].cpu().numpy()
        return out
