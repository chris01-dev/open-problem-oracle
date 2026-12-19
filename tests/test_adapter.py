from dataclasses import dataclass

import numpy as np

from opo.retrieval.adapter import QueryAdapter, fit, train


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def world(n=600, dim=24, seed=0):
    """Answers are a fixed rotation of their queries plus noise: a map can learn the rotation."""
    rng = np.random.default_rng(seed)
    turn, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    turn = 0.6 * np.eye(dim) + 0.4 * turn
    queries = unit(rng.normal(size=(n, dim))).astype(np.float32)
    answers = unit(queries @ turn.T + 0.05 * rng.normal(size=(n, dim))).astype(np.float32)
    return queries, answers


def test_fit_moves_queries_toward_their_answers():
    queries, answers = world()
    matrix = fit(queries[:500], answers[:500], ridge=0.001)
    adapter = QueryAdapter({"formalises": matrix})
    before = float(np.mean(np.sum(queries[500:] * answers[500:], axis=1)))
    moved = adapter.apply(queries[500:], "formalises")
    after = float(np.mean(np.sum(moved * answers[500:], axis=1)))
    assert after > before + 0.1 and after > 0.9
    assert np.allclose(np.linalg.norm(moved, axis=1), 1.0, atol=1e-5)
    # A relation without a map is left alone, and a single vector works like a batch.
    assert np.array_equal(adapter.apply(queries[0], "reduces_to"), queries[0])
    assert np.allclose(adapter.apply(queries[500], "formalises"), moved[0], atol=1e-5)


def test_a_strong_ridge_changes_almost_nothing():
    queries, answers = world()
    matrix = fit(queries, answers, ridge=1e4)
    assert np.abs(matrix).max() < 1e-3


@dataclass(frozen=True)
class Asked:
    text: str
    relevant: frozenset


def test_train_pairs_questions_with_stored_answers(tmp_path):
    queries, answers = world(n=300)
    by_text = {f"q{i}": queries[i] for i in range(300)}
    stored = {f"claim:a{i}": answers[i] for i in range(300) if i != 7}
    asked = [Asked(f"q{i}", frozenset({f"claim:a{i}"})) for i in range(300)]
    adapter = train(
        lambda texts, relation: np.array([by_text[t] for t in texts]),
        lambda ids: {i: stored[i] for i in ids if i in stored},
        {"formalises": asked, "reduces_to": asked[:50], "same_methods": []},
        ridge=0.001,
    )
    # One answer is not in the index; a relation with too few pairs gets no map.
    assert adapter.notes["pairs"] == {"formalises": 299, "reduces_to": 49}
    assert sorted(adapter.maps) == ["formalises"]
    adapter.notes["cutoff"] = "2026-12-10"
    adapter.save(tmp_path)
    again = QueryAdapter.load(tmp_path)
    assert again.notes["cutoff"] == "2026-12-10" and np.allclose(
        again.maps["formalises"], adapter.maps["formalises"]
    )
    assert QueryAdapter.load(tmp_path / "nothing") is None
