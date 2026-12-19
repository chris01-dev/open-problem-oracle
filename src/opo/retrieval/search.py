"""Hybrid search: dense and keyword candidates, fused by rank, then optionally reranked.

The two channels fail in different ways. Dense search matches an informal sentence to its formal claim,
where keywords are nearly useless; keyword search finds a hypothesis that reuses the exact identifiers of
its target, where a dense model drifts. Fusion uses ranks, not scores, because the two score scales are
unrelated, and each relation has its own channel weights because blind equal weighting measurably hurts
one of them.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime

from opo.models.embedder import Embedder
from opo.models.reranker import Reranker
from opo.retrieval.adapter import QueryAdapter
from opo.retrieval.index import ChunkIndex, Hit

RRF_K = 60


@dataclass(frozen=True)
class SearchConfig:
    dense_k: int = 100
    keyword_k: int = 100
    rerank_k: int = 30
    # Weight of each channel in the fusion, per relation. Missing relations use "default".
    weights: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            "default": {"dense": 1.0, "keywords": 1.0},
            "formalises": {"dense": 1.0, "keywords": 0.2},
        }
    )

    def channel_weights(self, relation: str) -> dict[str, float]:
        return self.weights.get(relation, self.weights["default"])


@dataclass(frozen=True)
class Result:
    hit: Hit
    # Position of the chunk in each channel that returned it (1 is best).
    ranks: dict[str, int]
    fused: float
    rerank: float | None = None

    @property
    def id(self) -> str:
        return self.hit.id


def fuse(channels: dict[str, list[Hit]], weights: dict[str, float], k: int = RRF_K) -> list[Result]:
    """Weighted reciprocal-rank fusion. A chunk found by several channels adds up its shares."""
    hits: dict[str, Hit] = {}
    ranks: dict[str, dict[str, int]] = {}
    score: dict[str, float] = {}
    for name, found in channels.items():
        w = weights.get(name, 0.0)
        if w <= 0:
            continue
        for position, hit in enumerate(found, start=1):
            hits.setdefault(hit.id, hit)
            ranks.setdefault(hit.id, {})[name] = position
            score[hit.id] = score.get(hit.id, 0.0) + w / (k + position)
    ordered = sorted(score, key=lambda i: (-score[i], i))
    return [Result(hits[i], ranks[i], score[i]) for i in ordered]


class Searcher:
    def __init__(
        self,
        index: ChunkIndex,
        embedder: Embedder,
        reranker: Reranker | None = None,
        config: SearchConfig | None = None,
        adapter: QueryAdapter | None = None,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.config = config or SearchConfig()
        self.adapter = adapter

    def candidates(
        self,
        text: str,
        relation: str,
        kinds: Sequence[str] | None = None,
        as_of: datetime | str | None = None,
        exclude_root: str | None = None,
        exclude_ids: Sequence[str] = (),
    ) -> list[Result]:
        cfg = self.config
        weights = cfg.channel_weights(relation)
        skip = set(exclude_ids)
        extra = len(skip)
        channels: dict[str, list[Hit]] = {}
        if weights.get("dense", 0) > 0:
            vector = self.embedder.encode_queries([text], relation)[0]
            if self.adapter is not None:
                vector = self.adapter.apply(vector, relation)
            found = self.index.search_dense(vector, cfg.dense_k + extra, kinds, as_of, exclude_root)
            channels["dense"] = [h for h in found if h.id not in skip][: cfg.dense_k]
        if weights.get("keywords", 0) > 0:
            found = self.index.search_keywords(text, cfg.keyword_k + extra, kinds, as_of, exclude_root)
            channels["keywords"] = [h for h in found if h.id not in skip][: cfg.keyword_k]
        return fuse(channels, weights)

    def search(
        self,
        text: str,
        relation: str,
        limit: int = 10,
        kinds: Sequence[str] | None = None,
        as_of: datetime | str | None = None,
        exclude_root: str | None = None,
        exclude_ids: Sequence[str] = (),
        rerank: bool = True,
    ) -> list[Result]:
        fused = self.candidates(text, relation, kinds, as_of, exclude_root, exclude_ids)
        if not (rerank and self.reranker and fused):
            return fused[:limit]
        head = fused[: self.config.rerank_k]
        scores = self.reranker.score(text, [r.hit.text for r in head], relation)
        ranked = sorted(
            (replace(r, rerank=float(s)) for r, s in zip(head, scores, strict=True)),
            key=lambda r: (-r.rerank, r.id),
        )
        # What the reranker did not read keeps its fused order below everything it did read.
        return (ranked + fused[self.config.rerank_k :])[:limit]
