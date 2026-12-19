"""Search over the index, as the API serves it.

The models are large, so nothing is loaded until the first search asks for it, and the reranker only when
a request wants reranking. One request at a time uses the models.
"""

from threading import Lock
from typing import Any

from opo.config import Settings
from opo.models.tasks import RELATIONS
from opo.retrieval.adapter import QueryAdapter
from opo.retrieval.search import Result, Searcher

EXCERPT = 420
# Results are nodes, and a node is represented by its formal claim, whatever else the index holds.
KINDS = ("claim",)


class SearchUnavailable(RuntimeError):
    """Raised when the index or its models cannot be used on this machine."""


class SearchService:
    def __init__(self, settings: Settings, searcher: Searcher | None = None) -> None:
        self.settings = settings
        self._searcher = searcher
        self._lock = Lock()

    def _load(self, rerank: bool) -> Searcher:
        from opo.models.factory import make_embedder, make_reranker
        from opo.retrieval.index import ChunkIndex

        if self._searcher is None:
            try:
                embedder = make_embedder(self.settings)
            except ImportError as e:
                raise SearchUnavailable("The embedding model's libraries are not installed.") from e
            index = ChunkIndex(self.settings.index_dir, embedder)
            if index.count() == 0:
                raise SearchUnavailable("The search index is empty: run `opo index`.")
            self._searcher = Searcher(index, embedder, adapter=QueryAdapter.load(index.path))
        if rerank and self._searcher.reranker is None:
            self._searcher.reranker = make_reranker(self.settings)
        return self._searcher

    def search(self, text: str, relation: str, limit: int = 10, rerank: bool = False) -> dict[str, Any]:
        if relation not in RELATIONS:
            raise ValueError(f"unknown relation {relation!r}")
        with self._lock:
            searcher = self._load(rerank)
            found = searcher.search(text, relation, limit=limit, kinds=KINDS, rerank=rerank)
        return {
            "relation": relation,
            "reranked": bool(rerank and searcher.reranker is not None),
            "results": [describe(r) for r in found],
        }


def describe(r: Result) -> dict[str, Any]:
    text = r.hit.text
    return {
        "id": r.hit.node,
        "root": r.hit.root,
        "kind": r.hit.kind,
        "excerpt": text if len(text) <= EXCERPT else text[:EXCERPT].rstrip() + "…",
        "score": r.rerank if r.rerank is not None else r.fused,
        "ranks": r.ranks,
    }
