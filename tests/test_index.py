from datetime import UTC, datetime

import pytest

from opo.models.embedder import HashEmbedder
from opo.retrieval.chunks import Chunk
from opo.retrieval.index import ChunkIndex, keyword_query


def chunk(i, kind, text, day, root=None):
    at = datetime(2026, 12, day, tzinfo=UTC) if day else None
    return Chunk(f"{kind}:{i}", kind, i, root or i, text, at, {"n": day})


CHUNKS = [
    chunk("p1", "claim", "∀ n : ℕ, Nat.Prime n → 2 ≤ n", 1),
    chunk("p2", "claim", "∀ G : SimpleGraph V, G.chromaticNumber ≤ G.maxDegree + 1", 3),
    chunk("p3", "claim", "∀ n : ℕ, Nat.Prime n → n = 2 ∨ Odd n", 5),
    chunk("p1", "review", "The statement only covers primes above two, not the question asked.", 6),
    chunk("p4", "claim", "∀ x : ℝ, 0 ≤ x ^ 2", None),
]


class CountingEmbedder(HashEmbedder):
    def __init__(self):
        super().__init__(128)
        self.embedded = 0

    def encode_documents(self, texts):
        self.embedded += len(texts)
        return super().encode_documents(texts)


@pytest.fixture
def index(tmp_path):
    ix = ChunkIndex(tmp_path / "index", CountingEmbedder())
    ix.sync(CHUNKS)
    return ix


def test_sync_embeds_only_what_changed(index):
    assert index.count() == 5 and index.embedder.embedded == 5
    assert index.sync(CHUNKS) == {"chunks": 5, "embedded": 0, "moved": 0, "removed": 0}
    assert index.embedder.embedded == 5
    changed = [
        *CHUNKS[:4],
        chunk("p4", "claim", "∀ x : ℝ, 0 ≤ x ^ 2 + 1", None),
        chunk("p5", "claim", "1 + 1 = 2", 7),
    ]
    assert index.sync(changed) == {"chunks": 6, "embedded": 2, "moved": 0, "removed": 0}
    assert index.sync(changed[:2]) == {"chunks": 2, "embedded": 0, "moved": 0, "removed": 4}
    assert index.count() == 2


def test_a_newly_dated_chunk_keeps_its_vector(index):
    # The same text, but its start is now known: it must become visible in the past without re-embedding.
    q = index.embedder.encode_queries(["0 ≤ x ^ 2"], "formalises")[0]
    assert "claim:p4" not in {h.id for h in index.search_dense(q, k=10, as_of="2026-12-10T00:00:00Z")}
    dated = [*CHUNKS[:4], chunk("p4", "claim", "∀ x : ℝ, 0 ≤ x ^ 2", 2)]
    assert index.sync(dated) == {"chunks": 5, "embedded": 0, "moved": 1, "removed": 0}
    assert index.embedder.embedded == 5 and index.count() == 5
    hits = index.search_dense(q, k=10, as_of="2026-12-10T00:00:00Z")
    assert hits[0].id == "claim:p4" and hits[0].meta == {"n": 2}


def test_dense_search_finds_the_nearest(index):
    q = index.embedder.encode_queries(["Nat.Prime n → 2 ≤ n"], "formalises")[0]
    hits = index.search_dense(q, k=3, kinds=["claim"])
    assert hits[0].id == "claim:p1"
    assert hits[0].score > hits[1].score
    assert hits[0].meta == {"n": 1} and hits[0].valid_from == datetime(2026, 12, 1, tzinfo=UTC)
    assert all(h.kind == "claim" for h in hits)


def test_search_as_of_a_past_day_cannot_see_later_chunks(index):
    q = index.embedder.encode_queries(["Nat.Prime n"], "formalises")[0]
    seen = {h.id for h in index.search_dense(q, k=10, as_of="2026-12-04T00:00:00Z")}
    assert seen == {"claim:p1", "claim:p2"}
    # The chunk with no known start is visible only when no moment is given.
    assert "claim:p4" not in {h.id for h in index.search_dense(q, k=10, as_of="2030-01-01T00:00:00Z")}
    assert "claim:p4" in {h.id for h in index.search_dense(q, k=10)}


def test_other_roots_only(index):
    q = index.embedder.encode_queries(["Nat.Prime n"], "same_methods")[0]
    assert "p1" not in {h.root for h in index.search_dense(q, k=10, exclude_root="p1")}


def test_keyword_search(index):
    hits = index.search_keywords("chromaticNumber of a graph", k=5)
    assert hits[0].id == "claim:p2"
    assert index.search_keywords("primes", k=5, kinds=["review"])[0].id == "review:p1"
    assert index.search_keywords("chromaticNumber", k=5, as_of="2026-12-02T00:00:00Z") == []
    # Punctuation alone is not a query.
    assert index.search_keywords("( ) : ,", k=5) == []


def test_keyword_query_keeps_words_and_symbols():
    q = keyword_query("theorem t : ∀ n, Nat.Prime.two_le n → (2 ≤ n)").split()
    assert {"nat", "prime", "two_le", "two", "∀", "≤"} <= set(q)
    assert "(" not in q and ":" not in q and "," not in q


def test_a_run_about_some_kinds_leaves_the_others(index):
    reviews = [c for c in CHUNKS if c.kind == "review"]
    out = index.sync([*reviews, chunk("p2", "review", "Checked against the source.", 7)], kinds=["review"])
    assert (out["embedded"], out["removed"]) == (1, 0)
    assert index.count() == len(CHUNKS) + 1
    # Without the scope the same call would have dropped every claim.
    out = index.sync(reviews, kinds=["review"])
    assert out["removed"] == 1 and index.count() == len(CHUNKS)


def test_stored_vectors_can_be_read_back(index):
    held = index.vectors(["claim:p1", "review:p1", "claim:missing"])
    assert sorted(held) == ["claim:p1", "review:p1"]
    assert held["claim:p1"].shape == (128,)
    again = index.embedder.encode_documents([CHUNKS[0].text])[0]
    assert abs(float(held["claim:p1"] @ again) / float(again @ again) - 1.0) < 1e-3
