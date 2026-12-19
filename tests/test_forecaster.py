import numpy as np
import pandas as pd

from opo.predict import evaluate as ev
from opo.predict.forecaster import ForecastConfig, HazardForecaster, backtest

CFG = ForecastConfig(trees=40, leaves=15, min_leaf=20, min_train_days=2)


def record(days=9, per_day=1500, burst_from=5, seed=0):
    """Nodes whose daily chance depends on a signal and on age; from ``burst_from`` on all are likelier."""
    rng = np.random.default_rng(seed)
    parts = []
    for d in range(days):
        signal = rng.normal(size=per_day)
        age = rng.uniform(0, 240, size=per_day)
        lift = 1.2 if d >= burst_from else 0.0
        p = 1 / (1 + np.exp(-(1.4 * signal - 2.6 - age / 200 + lift)))
        parts.append(
            pd.DataFrame(
                {
                    "id": [f"n{d}-{i}" for i in range(per_day)],
                    "root": [f"r{i % 60}" for i in range(per_day)],
                    "landmark": pd.Timestamp("2026-12-01", tz="UTC") + pd.Timedelta(days=d),
                    "signal": signal,
                    "hours_with_target": age,
                    "hours_since_event": age / 2,
                    "pulls_last_day": rng.integers(0, 3, per_day),
                    "solved_1d": rng.random(per_day) < p,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_forecast_columns_and_order():
    frame = record(days=4)
    f = HazardForecaster(CFG).fit(frame[frame["landmark"] < frame["landmark"].max()])
    out = f.forecast(frame[frame["landmark"] == frame["landmark"].max()])
    assert list(out.columns) == ["id", "landmark", "raw_1d", "p_1d", "p_3d", "p_7d", "p_14d"]
    assert (out["p_1d"] <= out["p_3d"]).all() and (out["p_3d"] <= out["p_7d"]).all()
    assert (out["p_7d"] <= out["p_14d"]).all()
    assert out["p_7d"].between(0, 1).all()
    # With no level correction the one-day chance is the raw daily rate.
    assert np.allclose(out["p_1d"], out["raw_1d"])


def test_an_older_node_is_forecast_from_its_advanced_age():
    frame = record(days=4)
    f = HazardForecaster(CFG).fit(frame)
    rows = frame.head(500)
    later = rows.assign(
        hours_with_target=rows["hours_with_target"] + 48, hours_since_event=rows["hours_since_event"] + 48
    )
    later["pulls_last_day"] = 0
    assert np.allclose(f.daily(rows, days_older=2), f.daily(later))


def test_backtest_never_uses_the_future():
    frame = record()
    first = backtest(frame, CFG)
    # Rewrite every outcome from day 6 on. Forecasts made up to day 6 must not move.
    altered = frame.copy()
    late = altered["landmark"] >= pd.Timestamp("2026-12-07", tz="UTC")
    altered.loc[late, "solved_1d"] = ~altered.loc[late, "solved_1d"].astype(bool)
    second = backtest(altered, CFG)
    early = first["landmark"] <= pd.Timestamp("2026-12-07", tz="UTC")
    assert early.sum() > 0
    pd.testing.assert_frame_equal(first[early], second[early])
    assert not np.allclose(first.loc[~early, "p_1d"], second.loc[~early, "p_1d"])


def test_level_map_catches_up_with_a_burst():
    frame = record()
    made = backtest(frame, CFG).set_index("id")
    truth = frame.set_index("id").loc[made.index]
    day = truth["landmark"].dt.day

    # The burst starts on day 6 (index 5). Its first morning cannot know; two mornings later the level moved.
    def gap(d, column):
        rows = (day == d).to_numpy()
        return float(made.loc[rows, column].mean() - truth.loc[rows, "solved_1d"].mean())

    assert gap(6, "p_1d") < -0.05
    assert abs(gap(8, "p_1d")) < 0.03 and abs(gap(9, "p_1d")) < 0.03
    # The raw rate, without the map, is still behind on day 8.
    assert gap(8, "raw_1d") < gap(8, "p_1d")
    rows = (day >= 8).to_numpy()
    y = truth.loc[rows, "solved_1d"].astype(int).to_numpy()
    assert ev.scores(y, made.loc[rows, "p_1d"].to_numpy())["auc"] > 0.7
    assert ev.calibration_error(y, made.loc[rows, "p_1d"].to_numpy()) < 0.04


def test_backtest_needs_history():
    assert backtest(record(days=3), CFG).empty
    assert not backtest(record(days=4), CFG).empty


def test_level_is_set_per_age_band():
    """Fresh nodes burst while old ones do not: each band gets its own correction."""
    rng = np.random.default_rng(3)
    parts = []
    for d in range(7):
        n = 4000
        signal = rng.normal(size=n)
        age = np.where(rng.random(n) < 0.5, rng.uniform(0, 60, n), rng.uniform(400, 900, n))
        lift = 1.5 if d >= 5 else 0.0
        p = 1 / (1 + np.exp(-(1.2 * signal - 2.5 + np.where(age < 72, lift, 0.0))))
        parts.append(
            pd.DataFrame(
                {
                    "id": [f"n{d}-{i}" for i in range(n)],
                    "root": [f"r{i % 60}" for i in range(n)],
                    "landmark": pd.Timestamp("2026-12-01", tz="UTC") + pd.Timedelta(days=d),
                    "signal": signal,
                    "bucket": rng.integers(0, 4, n),
                    "hours_with_target": age,
                    "kind": "problem",
                    "solved_1d": rng.random(n) < p,
                }
            )
        )
    frame = pd.concat(parts, ignore_index=True)
    frame["kind"] = frame["kind"].astype("category")
    known, today = frame[frame["landmark"].dt.day <= 6], frame[frame["landmark"].dt.day == 7]

    def gaps(config):
        f = HazardForecaster(config)
        f.fit_with_level(known)
        made = f.forecast(today)
        fresh = (today["hours_with_target"] < 72).to_numpy()
        y = today["solved_1d"].to_numpy()
        return made.loc[fresh, "p_1d"].mean() - y[fresh].mean(), made.loc[~fresh, "p_1d"].mean() - y[
            ~fresh
        ].mean()

    banded = gaps(CFG)
    single = gaps(
        ForecastConfig(trees=40, leaves=15, min_leaf=20, min_train_days=2, level_trust=1e12, memory_days=0)
    )
    assert abs(banded[0]) < 0.04 and abs(banded[1]) < 0.03
    assert abs(banded[1]) < abs(single[1])


def test_small_groups_are_corrected_from_several_days():
    """A source whose old problems are never solved is pulled down once several days say so."""
    rng = np.random.default_rng(5)
    frame = record(days=6)
    frame["hours_with_target"] = rng.uniform(200, 600, len(frame))
    frame["kind"] = pd.Categorical(["problem"] * len(frame))
    frame["source"] = pd.Categorical(np.where(rng.random(len(frame)) < 0.1, "hard list", "everyday"))
    frame["pulls_opened"] = rng.integers(0, 3, len(frame))
    known, today = frame[frame["landmark"].dt.day <= 5], frame[frame["landmark"].dt.day == 6]
    plain = HazardForecaster(CFG).fit_with_level(known)
    assert set(plain.residuals.columns) == {"g0", "g1", "p", "y"}
    hard = plain.residuals["g0"] == "hard list|old|problem"
    assert hard.sum() > 50 and plain.residuals.loc[hard, "y"].sum() > 0
    # Six earlier mornings on which that source was forecast like the rest and nothing in it was solved.
    earlier = plain.residuals.copy()
    earlier.loc[hard, "y"] = 0
    taught = HazardForecaster(CFG).fit_with_level(known, [earlier] * 6)
    mine = (today["source"] == "hard list").to_numpy()
    before, after = plain.forecast(today)["p_7d"], taught.forecast(today)["p_7d"]
    assert after[mine].mean() < before[mine].mean() / 2
    assert abs(after[~mine].mean() - before[~mine].mean()) < 0.02
    # Only the newest days are remembered.
    forgetful = HazardForecaster(
        ForecastConfig(trees=40, leaves=15, min_leaf=20, min_train_days=2, memory_days=1)
    )
    forgetful.fit_with_level(known, [earlier] * 6)
    assert np.allclose(
        forgetful.forecast(today)["p_7d"],
        HazardForecaster(forgetful.config).fit_with_level(known).forecast(today)["p_7d"],
    )


def test_too_few_rows_fall_back_to_the_plain_rate():
    frame = record(days=2, per_day=40)
    f = HazardForecaster(CFG).fit(frame)
    assert f.model is None
    made = f.forecast(frame.head(10))
    rate = (frame["solved_1d"].sum() + 0.5) / (len(frame) + 1.0)
    assert np.allclose(made["p_1d"], rate) and (made["p_7d"] > made["p_1d"]).all()
