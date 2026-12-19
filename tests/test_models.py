import numpy as np
import pytest

from opo.models.embedder import HashEmbedder, unit
from opo.models.reranker import OverlapReranker
from opo.models.tasks import RELATIONS, instruction


def test_relations_have_distinct_instructions():
    texts = [r.instruction for r in RELATIONS.values()]
    assert len(set(texts)) == len(texts) >= 5
    assert "Lean 4" in instruction("formalises")
    with pytest.raises(KeyError):
        instruction("no-such-relation")


def test_hash_embedder_is_deterministic_and_normalised():
    e = HashEmbedder(64)
    a = e.encode_documents(["∀ n : ℕ, Nat.Prime n → 2 ≤ n", "unrelated text about graphs"])
    b = e.encode_documents(["∀ n : ℕ, Nat.Prime n → 2 ≤ n"])
    assert a.shape == (2, 64) and a.dtype == np.float32
    assert np.allclose(a[0], b[0])
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    q = e.encode_queries(["Nat.Prime n implies 2 ≤ n"], "formalises")
    assert (q @ a.T)[0, 0] > (q @ a.T)[0, 1]
    with pytest.raises(KeyError):
        e.encode_queries(["x"], "no-such-relation")


def test_unit_handles_zero_rows():
    assert np.all(np.isfinite(unit(np.zeros((1, 4)))))


def test_overlap_reranker_orders_by_shared_words():
    r = OverlapReranker()
    s = r.score(
        "prime numbers are at least two", ["a prime is at least two", "graphs and colourings"], "reduces_to"
    )
    assert s[0] > s[1] and s.shape == (2,)
