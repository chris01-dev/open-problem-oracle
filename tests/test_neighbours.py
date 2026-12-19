import numpy as np
import pandas as pd

from opo.predict.neighbours import Graph, features, history, nearest


def ts(day, hour=0):
    return pd.Timestamp(2026, 12, day, hour, tz="UTC")


def test_nearest_finds_the_closest_other_rows():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(3, 16))
    vectors = np.vstack([c + 0.05 * rng.normal(size=(5, 16)) for c in centres]).astype(np.float32)
    index, similarity = nearest(vectors, k=4, block=7)
    assert index.shape == (15, 4)
    for i in range(15):
        assert i not in index[i]
        assert {j // 5 for j in index[i]} == {i // 5}
    assert (np.diff(similarity, axis=1) <= 1e-6).all() and similarity.max() <= 1.0 + 1e-5


def world():
    graph = Graph(
        nodes=np.array(["a", "b", "c", "d"]),
        index=np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=np.int32),
        similarity=np.array(
            [[0.9, 0.8, 0.5], [0.9, 0.7, 0.4], [0.8, 0.7, 0.3], [0.5, 0.4, 0.3]], dtype=np.float32
        ),
    )
    nodes = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "root": ["a", "a", "c", "d"],
            "target_at": [ts(1), ts(1), ts(2), ts(9)],
            "solved_at": [pd.NaT, ts(3), ts(2, 12), pd.NaT],
        }
    )
    flagged = pd.DataFrame({"node": ["c"], "at": [ts(5)]})
    return graph, history(graph, nodes, flagged)


def test_features_only_see_the_past():
    graph, past = world()
    rows = pd.DataFrame({"id": ["a", "a", "a", "zz"], "landmark": [ts(2, 6), ts(4), ts(10), ts(4)]})
    f = features(graph, past, rows)
    # Early on the 2nd: b and c exist, neither is proved; d does not exist yet.
    assert f.loc[0, ["nb_known", "nb_solved", "nb_nearest_solved"]].tolist() == [2, 0, 0]
    # On the 4th both are proved, c within 12 hours and b within 48; c is not flagged yet.
    assert f.loc[
        1, ["nb_known", "nb_solved", "nb_solved_recently", "nb_flagged", "nb_nearest_solved"]
    ].tolist() == [
        2,
        1,
        1,
        0,
        1,
    ]
    assert np.isclose(f.loc[1, "nb_hours_to_solve"], np.log1p(30.0))
    assert np.isclose(f.loc[1, "nb_nearest"], 0.9, atol=1e-6) and np.isclose(f.loc[1, "nb_own_tree"], 0.5)
    # By the 10th d exists and is open, c has been flagged, and the solves are no longer recent.
    assert f.loc[2, ["nb_known", "nb_solved_recently"]].tolist() == [3, 0]
    assert np.isclose(f.loc[2, "nb_solved"], 2 / 3) and np.isclose(f.loc[2, "nb_flagged"], 0.5)
    assert np.isclose(f.loc[2, "nb_solved_weighted"], 1.7 / 2.2, atol=1e-5)
    # A node with no claim in the index has nothing to go on.
    assert f.loc[3].isna().all()


def test_long_open_neighbours_are_counted():
    graph, past = world()
    f = features(graph, past, pd.DataFrame({"id": ["b"], "landmark": [ts(9, 1)]}))
    # a has been open since the 1st, more than a week; d appeared an hour ago.
    assert np.isclose(f.loc[0, "nb_long_open"], 1 / 3)


def test_graph_round_trip(tmp_path):
    graph, _ = world()
    graph.save(tmp_path / "g.npz")
    again = Graph.load(tmp_path / "g.npz")
    assert again.nodes.tolist() == ["a", "b", "c", "d"] and (again.index == graph.index).all()
