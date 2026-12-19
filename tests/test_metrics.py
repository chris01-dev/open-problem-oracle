import pytest

from opo.retrieval.metrics import compare, evaluate, ndcg_at, recall_at, reciprocal_rank, success_at


def test_single_query_metrics():
    ranked = ["a", "b", "c", "d"]
    assert recall_at(ranked, {"b", "z"}, 3) == 0.5
    assert recall_at(ranked, set(), 3) == 0.0
    assert reciprocal_rank(ranked, {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, {"q"}) == 0.0
    assert success_at(ranked, {"a"}, 1) == 1.0 and success_at(ranked, {"b"}, 1) == 0.0
    assert ndcg_at(["x", "a"], {"a"}, 10) == pytest.approx(1 / 1.5849625, rel=1e-6)
    # A perfect ranking of two relevant documents.
    assert ndcg_at(["a", "b", "c"], {"a", "b"}, 10) == pytest.approx(1.0)


def test_evaluate_reports_means_and_intervals():
    rankings = [["a"], ["x"], ["b"], ["y"]]
    relevant = [{"a"}, {"a"}, {"b"}, {"b"}]
    res = evaluate(rankings, relevant, samples=200)
    assert res["success@1"].value == 0.5
    assert 0.0 <= res["success@1"].low <= 0.5 <= res["success@1"].high <= 1.0
    assert res["recall@10"].n == 4


def test_grouped_bootstrap_is_wider_than_per_query():
    # Ten families of twenty identical queries: half of the families always succeed.
    rankings, relevant, groups = [], [], []
    for family in range(10):
        for _ in range(20):
            rankings.append(["hit"] if family % 2 == 0 else ["miss"])
            relevant.append({"hit"})
            groups.append(family)
    loose = evaluate(rankings, relevant, groups=groups, samples=400)["success@1"]
    tight = evaluate(rankings, relevant, samples=400)["success@1"]
    assert loose.value == tight.value == 0.5
    assert (loose.high - loose.low) > 2 * (tight.high - tight.low)


def test_compare_is_paired():
    relevant = [{"a"}] * 50
    worse = [["x", "a"]] * 50
    better = [["a", "x"]] * 50
    gain = compare(worse, better, relevant, metric="mrr@10", samples=200)
    assert gain.value == pytest.approx(0.5)
    assert gain.low == pytest.approx(0.5) and gain.high == pytest.approx(0.5)
    assert compare(better, better, relevant, samples=100).value == 0.0
