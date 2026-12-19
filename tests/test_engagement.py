import numpy as np
import pandas as pd

from opo.predict import engagement as eg
from opo.predict.solvers import build_record


def ts(day, hour=0):
    return pd.Timestamp(2026, 12, day, hour, tz="UTC")


def small():
    solved = pd.DataFrame(
        {
            "id": ["p1", "p2"],
            "root": ["p1", "p2"],
            "solved_at": [ts(4), ts(20)],
            "model": ["atlas-3", "nova-2"],
        }
    )
    pulls = pd.DataFrame(
        {
            "node": ["p1.R1.H1", "p1", "p1", "p2", "p3.R1.H2", "p0"],
            "root": ["p1", "p1", "p1", "p2", "p3", "p0"],
            "model": ["atlas-3", "atlas-3", "nova-2", "nova-2", "atlas-3", "atlas-3"],
            "created_at": [ts(2, 5), ts(3, 20), ts(3), ts(5, 12), ts(6), ts(1)],
            "ended_at": [ts(2, 9), ts(4), ts(3, 6), pd.NaT, pd.NaT, pd.NaT],
        }
    )
    problems = pd.DataFrame(
        {
            "id": ["p0", "p1", "p2", "p3"],
            "target_at": [pd.NaT, ts(1), ts(1), ts(5)],
            "solved_at": [pd.NaT, ts(4), ts(20), pd.NaT],
        }
    )
    return build_record(solved, pulls, size=2), problems


def test_a_start_is_the_first_submission_in_an_open_problems_tree():
    record, problems = small()
    started = eg.engagements(record, problems, known_until=ts(12, 12)).set_index(["root", "system"])
    # The first system worked on a step of p1 on the 2nd and was credited with p1 on the 4th.
    one = started.loc[("p1", "acme-atlas-3" if "acme-atlas-3" in record.columns else "atlas-3")]
    assert one["started_at"] == ts(2, 5) and one["landmark"] == ts(2) and one[eg.LABEL] == 1.0
    # The second system also took p1 on; it was solved in time, but not by it.
    other = started.loc[("p1", "nova-2")]
    assert (other["solved"], other[eg.LABEL]) == (1.0, 0.0)
    # p2 fell after the window; p3's window is still open; p0 never had a formal target.
    assert started.loc[("p2", "nova-2"), eg.LABEL] == 0.0
    assert np.isnan(started.loc[("p3", "atlas-3"), eg.LABEL])
    assert "p0" not in started.index.get_level_values("root")
    assert len(started) == 4


def rows(days=16, per_day=260, seed=0):
    """Starts whose outcome depends on a signal and on who starts; one system is stronger."""
    rng = np.random.default_rng(seed)
    systems = ["atlas", "nova", "other"]
    parts = []
    for d in range(days):
        n = per_day
        who = rng.choice(["atlas", "nova"], size=n)
        signal = rng.normal(size=n)
        p = 1 / (1 + np.exp(-(1.3 * signal - 1.2 + np.where(who == "atlas", 1.0, 0.0))))
        start = pd.Timestamp("2026-12-01", tz="UTC") + pd.Timedelta(days=d)
        parts.append(
            pd.DataFrame(
                {
                    "id": [f"p{d}-{i}" for i in range(n)],
                    "root": [f"p{d}-{i}" for i in range(n)],
                    "landmark": start,
                    "started_at": start + pd.Timedelta(hours=5),
                    "closes_at": start + pd.Timedelta(hours=5) + pd.Timedelta(days=7),
                    "system": who,
                    eg.WHO: pd.Categorical(who, categories=systems),
                    "signal": signal,
                    "hours_with_target": 24.0 * d + rng.uniform(0, 24, n),
                    "solved": (rng.random(n) < p).astype(float),
                    eg.LABEL: (rng.random(n) < p).astype(float),
                }
            )
        )
    return pd.concat(parts, ignore_index=True), systems


def test_finish_model_ranks_and_is_anchored():
    data, systems = rows()
    made = eg.backtest(data, systems)
    assert made["landmark"].nunique() >= 5 and made["landmark"].min() >= pd.Timestamp("2026-12-10", tz="UTC")
    y, p = made[eg.LABEL].astype(int).to_numpy(), made["forecast"].to_numpy()
    assert abs(p.mean() - y.mean()) < 0.05
    order = np.argsort(p)
    assert y[order[-300:]].mean() > y[order[:300]].mean() + 0.3
    # The stronger system is given the higher chance on the same problems.
    model = eg.fitted(data, systems, pd.Timestamp("2026-12-16", tz="UTC"))
    assert "hours_with_target" not in model.features
    today = data[data["landmark"] == data["landmark"].max()].head(200)
    table = model.for_systems(today, ["atlas", "nova", "newcomer"])
    assert list(table.columns) == [f"{eg.PREFIX}atlas", f"{eg.PREFIX}nova", f"{eg.PREFIX}newcomer"]
    assert table[f"{eg.PREFIX}atlas"].mean() > table[f"{eg.PREFIX}nova"].mean() + 0.1
    assert table.to_numpy().min() > 0 and table.to_numpy().max() < 1


def test_nothing_is_forecast_before_windows_have_closed():
    data, systems = rows(days=8)
    assert eg.fitted(data, systems, pd.Timestamp("2026-12-08", tz="UTC")) is None
    assert eg.backtest(data, systems).empty


def test_few_closed_starts_fall_back_to_system_rates():
    data, systems = rows(days=12, per_day=20)
    model = eg.fitted(data, systems, pd.Timestamp("2026-12-12", tz="UTC"))
    assert model.model is None
    today = data[data["landmark"] == data["landmark"].max()]
    p = model.predict(today)
    assert set(np.round(p, 6)) <= {round(v, 6) for v in model.rates.values()} | {round(model.overall, 6)}
