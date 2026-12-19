from datetime import UTC, datetime, timedelta

import pandas as pd

from opo.predict.dataset import build, feature_columns, landmarks, rows_at

END = datetime(2026, 12, 10, tzinfo=UTC)


def at(day, hour=0):
    return datetime(2026, 12, day, hour, tzinfo=UTC)


def test_rows_are_the_open_nodes_of_that_moment(world):
    frame = rows_at(world, at(3, 11), END).set_index("id")
    # mo-1 and A.a are open; H1 fell an hour earlier; H2 is open; mo-2 has no target.
    assert sorted(frame.index) == ["A.a", "A.a.R1.H2", "mo-1"]
    h2 = frame.loc["A.a.R1.H2"]
    assert (h2["kind"], h2["depth"], h2["siblings"], h2["siblings_solved"]) == ("step", 1, 2, 1)
    assert h2["pulls_opened"] == 1 and h2["open_pulls"] == 1
    assert round(h2["hours_with_target"]) == 26
    root = frame.loc["A.a"]
    assert (root["own_reductions"], root["own_steps"], root["own_steps_solved"]) == (1, 2, 1)
    assert (root["root_steps"], root["root_steps_solved"]) == (2, 1)


def test_labels_look_ahead_but_features_do_not(world):
    early = rows_at(world, at(2, 10), END).set_index("id")
    # At this moment nothing below A.a was proved, whatever happened later.
    assert early.loc["A.a", "own_steps_solved"] == 0
    assert early.loc["A.a.R1.H1", "siblings_solved"] == 0
    # H1 falls 24 hours later: outside one day by seconds, inside three.
    assert not early.loc["A.a.R1.H1", "solved_1d"] and early.loc["A.a.R1.H1", "solved_3d"]
    assert early.loc["mo-1", "solved_3d"] and not early.loc["mo-1", "solved_1d"]
    assert not early.loc["A.a", "solved_7d"]


def test_unfinished_horizons_are_left_empty(world):
    late = rows_at(world, at(8), END)
    assert late["solved_1d"].notna().all()
    # Seven days after the 8th is beyond what the record covers.
    assert late["solved_7d"].isna().all()


def test_build_stacks_landmarks(world):
    times = landmarks(at(2), at(4))
    assert times == [at(2), at(3), at(4)]
    frame = build(world, times)
    assert set(frame["landmark"].dt.day) == {2, 3, 4}
    assert frame.groupby("landmark").size().tolist() == [2, 4, 3]
    features = feature_columns(frame)
    assert "hours_with_target" in features and "source" in features
    assert not any(c.startswith("solved_") or c in ("id", "root", "landmark") for c in features)
    assert isinstance(frame["source"].dtype, pd.CategoricalDtype)


def test_a_solved_node_never_appears_after_it_fell(world):
    frame = build(world, landmarks(at(2), at(8), timedelta(hours=12)))
    h1 = frame[frame["id"] == "A.a.R1.H1"]
    assert h1["landmark"].max() < pd.Timestamp("2026-12-03T10:00:05Z")


def test_no_catalogue_field_that_is_rewritten_after_a_solve(world):
    """The catalogue is today's snapshot: its status, scores and counters must never become features."""
    frame = rows_at(world, datetime(2026, 12, 3, tzinfo=UTC))
    rewritten = {"catalogue_kind", "forum_posts", "difficulty", "level", "fame", "erdos_state"}
    assert not rewritten & set(frame.columns)
    # The listing category is fixed when a problem is listed, and is the one catalogue label that is read.
    assert "listed_as" in frame.columns and str(frame["listed_as"].dtype) == "category"


def test_closing_distance_of_a_node_with_reductions(world):
    frame = rows_at(world, datetime(2026, 12, 6, tzinfo=UTC)).set_index("id")
    top = frame.loc["A.a"]
    # One reduction, two hypotheses, one of them proved: a single step stands between it and closing.
    assert (top["min_left"], top["reductions_one_left"]) == (1, 1)
    assert top["pulls_on_last_step"] >= 0
    leaf = frame.loc["A.a.R1.H2"]
    assert pd.isna(leaf["min_left"]) and leaf["reductions_one_left"] == 0
