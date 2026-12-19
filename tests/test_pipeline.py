import numpy as np
import pandas as pd

from opo.predict import solvers
from opo.predict.forecaster import ForecastConfig
from opo.predict.ledger import SHARE
from opo.predict.pipeline import attach_systems, forecast_day, score_group, scoreboard
from opo.store import asof
from opo.store.warehouse import Warehouse

CFG = ForecastConfig(trees=30, leaves=15, min_leaf=20, min_train_days=2)
START = pd.Timestamp("2026-12-01", tz="UTC")


def world(days=8, per_day=900, seed=0):
    """Rows for several mornings, and the record of who then solved what."""
    rng = np.random.default_rng(seed)
    rows, solved, pulls = [], [], []
    for d in range(days):
        landmark = START + pd.Timedelta(days=d)
        signal = rng.normal(size=per_day)
        favours_atlas = rng.random(per_day) < 0.5
        p = 1 / (1 + np.exp(-(1.5 * signal - 1.8)))
        falls = rng.random(per_day) < p
        for i in range(per_day):
            node = f"n{d}-{i}"
            rows.append((node, f"r{i % 40}", landmark, signal[i], 30.0 + i % 200, 5.0, 0, falls[i]))
            system = "Atlas-3" if favours_atlas[i] else "nova.2"
            pulls.append((node, f"r{i % 40}", system, landmark - pd.Timedelta(hours=3), pd.NaT))
            if falls[i]:
                who = system if rng.random() < 0.9 else None
                solved.append((node, f"r{i % 40}", landmark + pd.Timedelta(hours=1 + i % 20), who))
    frame = pd.DataFrame(
        rows,
        columns=[
            "id",
            "root",
            "landmark",
            "signal",
            "hours_with_target",
            "hours_since_event",
            "pulls_last_day",
            "solved_1d",
        ],
    )
    # The last morning's outcome is not known yet.
    frame["solved_1d"] = frame["solved_1d"].astype(object)
    frame.loc[frame["landmark"] == frame["landmark"].max(), "solved_1d"] = None
    record = solvers.build_record(
        pd.DataFrame(solved, columns=["id", "root", "solved_at", "model"]),
        pd.DataFrame(pulls, columns=["node", "root", "model", "created_at", "ended_at"]),
        size=3,
    )
    return frame, record


def test_forecast_day_splits_the_chance_between_systems():
    frame, record = world()
    frame = attach_systems(frame, record)
    assert frame.loc[frame["landmark"] == frame["landmark"].max(), solvers.LABEL].isna().all()
    day = frame["landmark"].max()
    made = forecast_day(frame, record, day, CFG)
    assert len(made) == 900 and made["p_7d"].between(0, 1).all()
    shares = made[[c for c in made.columns if c.startswith(SHARE)]]
    assert np.allclose(shares.sum(axis=1), 1.0, atol=1e-5)
    today = frame[frame["landmark"] == day]
    atlas_open = today["system_open_0"].to_numpy() > today["system_open_1"].to_numpy()
    first, second = (f"{SHARE}{s}" for s in record.roster[:2])
    assert made.loc[atlas_open, first].mean() > 0.6 > made.loc[~atlas_open, first].mean()
    assert made.loc[~atlas_open, second].mean() > 0.6
    assert forecast_day(frame, record, START + pd.Timedelta(days=1), CFG) is None


def test_scoreboard_scores_closed_windows_only():
    frame, record = world()
    frame = attach_systems(frame, record)
    days = sorted(frame["landmark"].unique())
    made = pd.concat(
        [m for d in days if (m := forecast_day(frame, record, pd.Timestamp(d), CFG)) is not None]
    )
    made["live"] = made["landmark"] == made["landmark"].max()
    known_until = made["landmark"].max() + pd.Timedelta(hours=1)
    board = scoreboard(made, record, known_until)
    # The newest morning has no closed window; three-day windows are closed for the older mornings only.
    one, three = board["horizons"]["1"], board["horizons"]["3"]
    assert "7" not in board["horizons"]
    assert one["n"] == 900 * (len(days) - 4) and three["n"] == 900 * (len(days) - 6)
    assert not any(d["live"] for d in one["days"])
    assert one["auc"] > 0.7 and abs(one["solved"] - one["forecast"]) < 0.06
    assert sum(b["n"] for b in one["bins"]) == one["n"]
    assert [a["age"] for a in one["ages"]] == ["1 to 3 days", "3 to 7 days", "1 to 2 weeks"]
    systems = {(s["system"], s["horizon_days"]): s for s in board["systems"]}
    lead = systems[(record.roster[0], 1)]
    assert lead["auc"] > 0.75 and abs(lead["delivered"] - lead["forecast"]) < 0.05
    assert lead["name"] in {"Atlas-3", "nova.2"}


def test_read_only_warehouse_gets_session_views(tmp_path):
    path = tmp_path / "w.duckdb"
    Warehouse(path).close()
    with Warehouse(path, read_only=True) as w:
        asof.install(w)
        assert (
            w.con.execute("SELECT count(*) FROM nodes_asof('2026-12-01'::TIMESTAMPTZ)").fetchall()[0][0] == 0
        )


def test_focus_group_is_scored_on_its_own_deliveries():
    frame, record = world()
    frame = attach_systems(frame, record)
    days = sorted(frame["landmark"].unique())
    made = pd.concat(
        [m for d in days if (m := forecast_day(frame, record, pd.Timestamp(d), CFG)) is not None]
    )
    known_until = made["landmark"].max() + pd.Timedelta(hours=1)
    lead = solvers.resolve(["atlas"], record.columns)
    assert len(lead) == 1
    one = score_group(made, record, known_until, lead)
    both = score_group(made, record, known_until, record.roster[:2])
    assert one["names"] == ["Atlas-3"] and set(one["horizons"]) == {"1", "3"}
    row, wide = one["horizons"]["1"], both["horizons"]["1"]
    # One system delivers about half of what the two deliver together, and is forecast accordingly.
    assert 0.35 < row["delivered"] / wide["delivered"] < 0.65
    assert abs(row["forecast"] - row["delivered"]) < 0.04 and row["auc"] > 0.75
    assert sum(b["n"] for b in row["bins"]) == row["n"] == sum(d["n"] for d in row["days"])
    assert score_group(made, record, known_until, ["nobody"])["horizons"] == {}


def test_run_end_to_end_on_a_small_warehouse(world, tmp_path):
    """The whole run must hold up on a record of a few nodes and days, as on a first install."""
    import json

    from opo.predict.ledger import Ledger
    from opo.predict.pipeline import run

    config = ForecastConfig(trees=5, leaves=4, min_leaf=1, min_train_days=1)
    board = run(world, tmp_path, config, focus=["atlas", "nobody"])
    assert set(board) >= {"horizons", "systems", "profiles", "focus", "latest", "live_days", "replayed_days"}
    assert board["ledger_problems"] == [] and board["neighbour_evidence"] is False
    assert json.loads((tmp_path / "scoreboard.json").read_text(encoding="utf-8"))["latest"] == board["latest"]
    assert not (tmp_path / "scoreboard.json.partial").exists()
    assert (tmp_path / "rows.parquet").exists()
    # A second run records nothing twice and leaves the live ledger intact.
    again = run(world, tmp_path, config)
    assert again["live_days"] == board["live_days"] and Ledger(tmp_path / "live").verify() == []
