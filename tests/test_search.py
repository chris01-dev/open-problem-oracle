from datetime import UTC, datetime

import pytest

from opo.models.embedder import HashEmbedder
from opo.models.reranker import OverlapReranker
from opo.retrieval.chunks import Chunk
from opo.retrieval.index import ChunkIndex, Hit
from opo.retrieval.search import SearchConfig, Searcher, fuse


def hit(i):
    return Hit(i, "claim", i, i, f"text {i}", 0.0, None, {})


def test_fusion_rewards_agreement_between_channels():
    channels = {"dense": [hit("a"), hit("b"), hit("c")], "keywords": [hit("c"), hit("b"), hit("d")]}
    out = fuse(channels, {"dense": 1.0, "keywords": 1.0})
    # c is third and first, b is second twice: 1/63 + 1/61 narrowly beats 2/62. Both beat single finds.
    assert [r.id for r in out] == ["c", "b", "a", "d"]
    assert out[0].ranks == {"dense": 3, "keywords": 1}
    assert out[1].ranks == {"dense": 2, "keywords": 2}
    assert out[2].ranks == {"dense": 1}


def test_fusion_respects_channel_weights():
    channels = {"dense": [hit("a"), hit("b")], "keywords": [hit("z"), hit("y")]}
    assert [r.id for r in fuse(channels, {"dense": 1.0, "keywords": 0.2})][:2] == ["a", "b"]
    assert [r.id for r in fuse(channels, {"dense": 1.0, "keywords": 0.0})] == ["a", "b"]


@pytest.fixture
def searcher(tmp_path):
    def chunk(i, text, day):
        return Chunk(f"claim:{i}", "claim", i, i.split(".")[0], text, datetime(2026, 12, day, tzinfo=UTC), {})

    embedder = HashEmbedder(128)
    index = ChunkIndex(tmp_path / "index", embedder)
    index.sync(
        [
            chunk("p1", "∀ n : ℕ, Nat.Prime n → 2 ≤ n", 1),
            chunk("p1.R1.H1", "∀ n : ℕ, Nat.Prime n → Odd n → 3 ≤ n", 2),
            chunk("p1.R1.H2", "Nat.Prime 2", 2),
            chunk("g1", "∀ G : SimpleGraph V, G.chromaticNumber ≤ G.maxDegree + 1", 3),
        ]
    )
    return Searcher(index, embedder, OverlapReranker(), SearchConfig(dense_k=10, keyword_k=10, rerank_k=3))


def test_search_fuses_and_reranks(searcher):
    query = "∀ n : ℕ, Nat.Prime n → 2 ≤ n"
    out = searcher.search(query, "reduces_to", limit=3, exclude_ids=["claim:p1"])
    assert {r.id for r in out[:2]} == {"claim:p1.R1.H1", "claim:p1.R1.H2"}
    assert out[0].rerank is not None and out[0].rerank >= out[1].rerank >= out[2].rerank
    assert set(out[0].ranks) <= {"dense", "keywords"}
    assert "claim:p1" not in {r.id for r in out}


def test_search_without_reranking_keeps_fused_order(searcher):
    fused = searcher.search("Nat.Prime n", "reduces_to", limit=4, rerank=False)
    assert all(r.rerank is None for r in fused)
    assert [r.fused for r in fused] == sorted((r.fused for r in fused), reverse=True)


def test_search_as_of_and_other_roots(searcher):
    early = searcher.search("Nat.Prime n → 2 ≤ n", "reduces_to", as_of="2026-12-01T12:00:00Z")
    assert [r.id for r in early] == ["claim:p1"]
    others = searcher.search("Nat.Prime n → 2 ≤ n", "same_methods", exclude_root="p1")
    assert {r.hit.root for r in others} == {"g1"}
