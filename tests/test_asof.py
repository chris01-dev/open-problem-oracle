from datetime import timedelta

from opo.store.asof import AsOf


def ids(cur):
    cols = [d[0] for d in cur.description]
    return {row[cols.index("id")]: dict(zip(cols, row, strict=True)) for row in cur.fetchall()}


def test_before_the_reduction_only_problems_exist(world):
    view = AsOf(world, "2026-12-02T08:00:00Z")
    nodes = ids(view.nodes())
    assert set(nodes) == {"A.a", "mo-1"}
    assert nodes["mo-1"]["has_target"] and not nodes["mo-1"]["solved"]
    assert view.reductions().fetchall() == []
    assert view.counts() == {"nodes": 2, "with_target": 2, "solved": 0, "open_targets": 2, "steps": 0}


def test_a_problem_without_a_dated_target_is_never_visible(world):
    assert "mo-2" not in ids(AsOf(world, "2026-12-09T00:00:00Z").nodes())


def test_state_and_activity_at_a_moment(world):
    view = AsOf(world, "2026-12-03T11:30:00Z")
    nodes = ids(view.nodes())
    assert set(nodes) == {"A.a", "mo-1", "A.a.R1.H1", "A.a.R1.H2"}
    assert nodes["A.a.R1.H1"]["solved"] and not nodes["A.a.R1.H2"]["solved"]
    assert nodes["A.a.R1.H2"]["open_pulls"] == 1
    assert nodes["A.a.R1.H2"]["pulls_opened"] == 1
    assert nodes["A.a.R1.H2"]["pulls_closed_unmerged"] == 0
    assert nodes["A.a"]["reductions"] == 1
    assert round(nodes["A.a.R1.H2"]["hours_with_target"], 1) == 26.5
    assert view.reductions("A.a").fetchall()[0][:5] == ("A.a.R1", "A.a", "A.a", 1, 2)
    assert view.reductions("A.a").fetchall()[0][-1] == 1  # one of two hypotheses proved so far
    assert set(ids(view.open_targets())) == {"A.a", "mo-1", "A.a.R1.H2"}


def test_a_closed_pull_request_stops_counting_as_open(world):
    nodes = ids(AsOf(world, "2026-12-03T12:30:00Z").nodes())
    assert nodes["A.a.R1.H2"]["open_pulls"] == 0
    assert nodes["A.a.R1.H2"]["pulls_closed_unmerged"] == 1


def test_nothing_from_the_future_is_visible(world):
    view = AsOf(world, "2026-12-04T00:00:00Z")
    types = {row[2] for row in view.events("mo-1").fetchall()}
    assert types == {"target", "pull_opened"}
    assert not ids(view.nodes())["mo-1"]["solved"]
    later = {row[2] for row in AsOf(world, "2026-12-07T00:00:00Z").events("mo-1").fetchall()}
    assert {"solved", "proof", "review:flagged"} <= later


def test_outcomes_are_the_only_look_ahead(world):
    view = AsOf(world, "2026-12-02T10:00:00Z")
    out = ids(view.outcomes(timedelta(days=3)))
    assert out["A.a.R1.H1"]["solved_within"] and round(out["A.a.R1.H1"]["hours_to_solve"]) == 24
    assert not out["A.a.R1.H2"]["solved_within"] and out["A.a.R1.H2"]["hours_to_solve"] is None
    assert out["mo-1"]["solved_within"]
    assert not out["A.a"]["solved_within"]
    # A shorter horizon ends before mo-1 falls.
    assert not ids(view.outcomes(timedelta(days=1)))["mo-1"]["solved_within"]
    # Nodes already solved at the moment are not asked about.
    assert "A.a.R1.H1" not in ids(AsOf(world, "2026-12-04T00:00:00Z").outcomes(timedelta(days=3)))
