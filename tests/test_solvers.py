import numpy as np
import pandas as pd

from opo.predict.dataset import feature_columns
from opo.predict.solvers import (
    LABEL,
    OTHER,
    UNRECORDED,
    ShareModel,
    build_record,
    canonical,
    delivered_by,
    merge_short_names,
    profiles,
    resolve,
    system_features,
)


def ts(day, hour=0):
    return pd.Timestamp(2026, 12, day, hour, tz="UTC")


def test_canonical_ignores_spelling_effort_and_helpers():
    assert canonical("Nova-2.5") == "nova-2-5"
    assert canonical("nova_2.5-xhigh") == "nova-2-5"
    assert canonical("acme-atlas-3-with-acme-nova-2-subagents") == "acme-atlas-3"
    assert canonical("atlas-3 + nova-2") == "atlas-3"
    assert canonical("  ") is None and canonical(None) is None and canonical(float("nan")) is None
    assert canonical("high") is None


def test_short_names_join_the_longer_common_name():
    counts = pd.Series({"acme-atlas-3": 50, "atlas-3": 4, "nova-2": 30, "zeta-nova-2": 3, "prover-cli": 9})
    assert merge_short_names(counts) == {"atlas-3": "acme-atlas-3"}


def record():
    solved = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e"],
            "root": ["a", "b", "c", "c", "e"],
            "solved_at": [ts(2, 6), ts(2, 12), ts(3, 1), ts(4, 1), ts(4, 2)],
            "model": ["Acme-Atlas-3", "atlas-3", "nova-2-high", None, "prover-cli"],
        }
    )
    pulls = pd.DataFrame(
        {
            "node": ["a", "c", "c", "f"],
            "root": ["a", "c", "c", "c"],
            "model": ["acme-atlas-3", "nova-2", "acme-atlas-3", "nova-2"],
            "created_at": [ts(1, 20), ts(2, 20), ts(2, 22), ts(3, 5)],
            "ended_at": [ts(2, 6), ts(3, 1), pd.NaT, ts(3, 9)],
        }
    )
    return build_record(solved, pulls, size=2)


def test_record_groups_names_and_keeps_a_roster():
    r = record()
    assert r.roster == ["acme-atlas-3", "nova-2"]
    assert r.solved.set_index("id")["system"].to_dict() == {
        "a": "acme-atlas-3",
        "b": "acme-atlas-3",
        "c": "nova-2",
        "d": OTHER,
        "e": OTHER,
    }
    assert r.names["acme-atlas-3"] == "acme-atlas-3" and r.names[UNRECORDED] == "not recorded"
    assert r.columns == ["acme-atlas-3", "nova-2", OTHER]


def test_system_features_are_read_as_of_each_landmark():
    r = record()
    rows = pd.DataFrame({"id": ["c", "f", "c"], "root": ["c", "c", "c"], "landmark": [ts(3), ts(3), ts(4)]})
    f = system_features(r, rows)
    assert list(f.index) == [0, 1, 2]
    # On the 3rd both systems have a pull request open on c; f's was not opened yet.
    assert f.loc[0, ["system_open_0", "system_open_1"]].tolist() == [1, 1]
    assert f.loc[
        1, ["system_open_0", "system_open_1", "system_tree_pulls_0", "system_tree_pulls_1"]
    ].tolist() == [0, 0, 1, 1]
    # By the 4th the second system's request on c has ended and c is solved by it; f's request came and went.
    assert f.loc[2, ["system_open_0", "system_open_1"]].tolist() == [1, 0]
    assert f.loc[2, ["system_tree_pulls_0", "system_tree_pulls_1", "system_tree_solved_1"]].tolist() == [
        1,
        2,
        1,
    ]
    # Share of the previous day's solves: on the 3rd both solves of the 2nd belong to the first system.
    assert f.loc[0, "system_day_share_0"] == 1.0 and f.loc[2, "system_day_share_1"] == 1.0


def test_delivered_by_respects_the_window():
    r = record()
    rows = pd.DataFrame(
        {"id": ["a", "c", "c", "zz"], "root": ["a", "c", "c", "zz"], "landmark": [ts(2), ts(2), ts(1), ts(2)]}
    )
    assert delivered_by(r, rows).tolist() == ["acme-atlas-3", None, None, None]
    assert delivered_by(r, rows, days=3).tolist() == ["acme-atlas-3", "nova-2", "nova-2", None]


def test_share_model_learns_who_has_work_open():
    rng = np.random.default_rng(0)
    n = 3000
    open_0, open_1 = rng.integers(0, 2, n), rng.integers(0, 2, n)
    lean = 2.5 * (open_0 - open_1) + rng.normal(scale=0.5, size=n)
    who = np.where(rng.random(n) < 1 / (1 + np.exp(-lean)), "atlas", "nova")
    who = np.where(rng.random(n) < 0.1, OTHER, who)
    rows = pd.DataFrame(
        {
            "id": [f"n{i}" for i in range(n)],
            "root": [f"r{i % 50}" for i in range(n)],
            "landmark": ts(1) + pd.to_timedelta(rng.integers(0, 5, n), unit="D"),
            "depth": rng.integers(0, 3, n),
            "system_open_0": open_0,
            "system_open_1": open_1,
            LABEL: who,
        }
    )
    assert feature_columns(rows) == ["depth"]
    model = ShareModel(columns=["atlas", "nova", "newcomer", OTHER], trees=60).fit(rows.iloc[:2400])
    shares = model.shares(rows.iloc[2400:])
    assert np.allclose(shares.sum(axis=1), 1.0)
    assert (shares["newcomer"] == 0).all()
    test = rows.iloc[2400:]
    assert shares.loc[test["system_open_0"] > test["system_open_1"], "atlas"].mean() > 0.7
    assert shares.loc[test["system_open_0"] < test["system_open_1"], "nova"].mean() > 0.7
    assert 0.05 < shares[OTHER].mean() < 0.2


def test_share_model_falls_back_to_recent_shares():
    rows = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "root": ["a", "b", "c"],
            "landmark": [ts(1), ts(1), ts(2)],
            "depth": [0, 1, 0],
            LABEL: ["atlas", "atlas", "nova"],
        }
    )
    model = ShareModel(columns=["atlas", "nova", OTHER]).fit(rows)
    shares = model.shares(rows)
    assert model.model is None and np.allclose(shares.sum(axis=1), 1.0)
    assert shares["atlas"].iloc[0] > shares["nova"].iloc[0] > shares[OTHER].iloc[0] == 0


def test_resolve_finds_roster_keys_from_loose_names():
    keys = ["acme-atlas-3", "acme-nova-2-5", "nova-2", "unrecorded", "other"]
    assert resolve(["Nova 2.5", "atlas"], keys) == ["acme-atlas-3", "acme-nova-2-5"]
    # Words must be next to each other and in order; the first key in roster order wins.
    assert resolve(["nova"], keys) == ["acme-nova-2-5"]
    assert resolve(["nova-2"], keys) == ["acme-nova-2-5"]
    assert resolve(["2 nova", "zeta", "  "], keys) == []
    assert resolve([], keys) == []


def test_profiles_count_what_each_system_delivered():
    r = record()
    facts = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e"],
            "kind": ["problem", "problem", "step", "problem", "problem"],
            "hours_open": [30.0, 400.0, 5.0, 200.0, 1.0],
            "outcome": ["open", "misstated", "step", "pending", "known"],
            "failed_before": [0, 3, 0, 2, 0],
        }
    )
    out = {p["system"]: p for p in profiles(r, facts, ts(4, 12))}
    lead = out["acme-atlas-3"]
    assert (lead["proofs"], lead["problems"], lead["steps"]) == (2, 2, 0)
    assert (lead["long_open"], lead["after_failures"]) == (1, 1)
    assert (lead["reviewed"], lead["new"], lead["known"], lead["misstated"]) == (2, 1, 0, 1)
    assert out["nova-2"]["steps"] == 1 and out["nova-2"]["reviewed"] == 0
    # A pending review is not a review; a solve older than a week is not last week's.
    assert (out[OTHER]["reviewed"], out[OTHER]["known"], out[OTHER]["long_open"]) == (1, 1, 1)
    assert lead["last_week"] == 2 and {p["name"] for p in out.values()} >= {"acme-atlas-3", "another system"}
