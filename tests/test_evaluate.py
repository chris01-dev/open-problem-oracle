import numpy as np
import pandas as pd
import pytest

from opo.predict import evaluate as ev
from opo.predict.models import age_only, base_rate, boosted


def synthetic(days=8, per_day=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        x = rng.normal(size=per_day)
        age = rng.uniform(1, 200, size=per_day)
        p = 1 / (1 + np.exp(-(1.5 * x - 1.5)))
        y = rng.random(per_day) < p
        for i in range(per_day):
            rows.append(
                {
                    "id": f"n{d}-{i}",
                    "root": f"r{i % 40}",
                    "landmark": pd.Timestamp("2026-12-01", tz="UTC") + pd.Timedelta(days=d),
                    "kind": "step" if i % 3 else "problem",
                    "signal": x[i],
                    "hours_with_target": age[i],
                    "solved_1d": bool(y[i]) if d < days - 1 else pd.NA,
                }
            )
    frame = pd.DataFrame(rows)
    frame["kind"] = frame["kind"].astype("category")
    return frame


def test_folds_only_train_on_settled_days():
    frame = synthetic()
    folds = ev.forward_folds(frame, "solved_1d", pd.Timedelta(days=1), min_train_days=2)
    # Days 0..6 carry labels. The first test day with two settled training days is day 2.
    assert [f.day.day for f in folds] == [3, 4, 5, 6, 7]
    for fold in folds:
        train_days = frame.iloc[fold.train]["landmark"]
        assert (train_days + pd.Timedelta(days=1) <= fold.day).all()
        assert (frame.iloc[fold.test]["landmark"] == fold.day).all()
        assert frame.iloc[fold.test]["solved_1d"].notna().all()


def test_informative_model_beats_the_references():
    frame = synthetic()
    horizon = pd.Timedelta(days=1)
    preds = {
        "base": ev.run(frame, "solved_1d", horizon, base_rate, min_train_days=2),
        "age": ev.run(frame, "solved_1d", horizon, age_only, min_train_days=2),
        "trees": ev.run(frame, "solved_1d", horizon, boosted(["signal", "hours_with_target"], trees=60), 2),
    }
    mask = preds["base"].notna().to_numpy()
    assert mask.sum() == 5 * 400
    y = frame.loc[mask, "solved_1d"].astype(int).to_numpy()
    ref = preds["base"][mask].to_numpy()
    s = {k: ev.scores(y, p[mask].to_numpy(), ref) for k, p in preds.items()}
    assert s["trees"]["auc"] > 0.75 > s["age"]["auc"]
    assert s["trees"]["brier_skill"] > 0.1
    assert abs(s["base"]["brier_skill"]) < 1e-9
    gain = ev.bootstrap_gain(
        y, ref, preds["trees"][mask].to_numpy(), frame.loc[mask, "root"].to_numpy(), samples=60
    )
    assert gain["brier_gain"][0] > 0 and gain["auc_gain"][0] > 0


def test_reliability_and_calibration_error():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 5000)
    y = (rng.random(5000) < p).astype(int)
    table = ev.reliability(y, p)
    assert len(table) == 10 and table["n"].sum() == 5000
    assert table["gap"].abs().max() < 0.07
    assert ev.calibration_error(y, p) < 0.03
    # Forecasts that are half of what they should be show up as a large gap.
    assert ev.calibration_error(y, p / 2) > 0.2


def test_scores_handle_one_class():
    out = ev.scores(np.zeros(10), np.full(10, 0.1))
    assert np.isnan(out["auc"]) and out["brier"] == pytest.approx(0.01)


def test_trailing_recalibration_follows_a_level_shift():
    from opo.predict.calibrate import apply_map, fit_map, trailing

    # A forecaster that ranks perfectly but states a third of the true probability.
    rng = np.random.default_rng(3)
    rows = []
    for d in range(10):
        true = rng.uniform(0.05, 0.6, 3000)
        y = rng.random(3000) < true
        day = pd.Timestamp("2026-12-01", tz="UTC") + pd.Timedelta(days=d)
        rows.append(pd.DataFrame({"landmark": day, "solved_1d": y, "raw": true / 3}))
    frame = pd.concat(rows, ignore_index=True)
    fixed = trailing(frame, frame["raw"], "solved_1d", pd.Timedelta(days=1), min_rows=500)
    y = frame["solved_1d"].astype(int).to_numpy()
    first = (frame["landmark"] == frame["landmark"].min()).to_numpy()
    # The first day has no settled outcomes before it and keeps its raw forecast.
    assert np.allclose(fixed[first], frame.loc[first, "raw"])
    later = ~first
    assert ev.calibration_error(y[later], frame.loc[later, "raw"].to_numpy()) > 0.15
    assert ev.calibration_error(y[later], fixed[later].to_numpy()) < 0.03
    # Within one day the map is monotone, so that day's ranking is untouched.
    last = (frame["landmark"] == frame["landmark"].max()).to_numpy()
    assert ev.scores(y[last], fixed[last].to_numpy())["auc"] == pytest.approx(
        ev.scores(y[last], frame.loc[last, "raw"].to_numpy())["auc"], abs=1e-9
    )
    a, b = fit_map(np.array([0.1, 0.1, 0.1, 0.1]), np.array([0, 0, 1, 1]), slope=False)
    assert b == 1.0 and apply_map(np.array([0.1]), a, b)[0] == pytest.approx(0.5, abs=1e-3)
