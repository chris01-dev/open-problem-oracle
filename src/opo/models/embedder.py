"""Text embedders behind one small interface.

The real embedder needs a GPU and large optional packages, so it is imported only when used. A hashing
embedder with the same interface keeps the rest of the system testable anywhere.
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from opo.models.tasks import instruction

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_']*|\d+|[^\sA-Za-z0-9_]")


class Embedder(Protocol):
    name: str
    dim: int

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_queries(self, texts: Sequence[str], relation: str) -> np.ndarray: ...


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


class HashEmbedder:
    """Bag of hashed tokens. Deterministic, dependency-free, and only good enough to exercise the pipeline."""

    def __init__(self, dim: int = 256) -> None:
        self.name = f"hash-{dim}"
        self.dim = dim

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in _WORD.findall(text.lower()):
                h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) else -1.0
        return unit(out)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_queries(self, texts: Sequence[str], relation: str) -> np.ndarray:
        instruction(relation)  # an unknown relation is an error here too
        return self._encode(texts)


@dataclass(frozen=True)
class EmbedderSpec:
    """How one embedding model wants its inputs."""

    model: str
    # Prepended to queries; {instruction} is replaced by the relation's instruction.
    query_template: str = "Instruct: {instruction}\nQuery:"
    document_prefix: str = ""
    padding_side: str | None = "left"
    dtype: str = "float16"
    max_tokens: int = 1024
    batch_size: int = 16


class SentenceEmbedder:
    """An instruction-following embedding model run locally."""

    def __init__(self, spec: EmbedderSpec, device: str = "cuda") -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self.name = spec.model
        kwargs = {"tokenizer_kwargs": {"padding_side": spec.padding_side}} if spec.padding_side else {}
        self._model = SentenceTransformer(
            spec.model, model_kwargs={"torch_dtype": getattr(torch, spec.dtype)}, device=device, **kwargs
        )
        self._model.max_seq_length = spec.max_tokens
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def _encode(self, texts: Sequence[str], prompt: str | None) -> np.ndarray:
        out = self._model.encode(
            list(texts),
            prompt=prompt or None,
            batch_size=self.spec.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return unit(out)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.spec.document_prefix)

    def encode_queries(self, texts: Sequence[str], relation: str) -> np.ndarray:
        return self._encode(texts, self.spec.query_template.format(instruction=instruction(relation)))
