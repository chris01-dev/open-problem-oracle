"""The solve forecaster: a daily rate, kept at the right level, compounded over the days ahead.

Three choices, each made because the alternative measurably failed on this record:

1. The model predicts whether a node falls within the next day. One-day outcomes settle after a day and
   cover nodes of every age, so the model is never asked about an age it has not seen. A model fitted
   directly on seven-day outcomes had to extrapolate and forecast 7% where 19% happened.
2. The level is corrected every day. The newest settled day is held out of the fit, the fitted model is
   scored on it, and a two-parameter map brings those forecasts in line with what happened; a further
   shift per age band and kind follows, because bursts of fast solves on fresh nodes say little about
   nodes that have been open for weeks. Without any correction the daily forecast averaged 2.2% against
   3.9%; with the map alone, problems open more than two weeks were forecast at 0.7% a day against 0.4%.
3. Longer horizons are a survival product: the chance of surviving each of the next days, with the node's
   age advanced and nothing else assumed to change.

``backtest`` walks through the record day by day exactly as the live system would, using only what was
known each morning.
"""

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from opo.predict.calibrate import apply_map, fit_map
from opo.predict.dataset import feature_columns

DAY = pd.Timedelta(days=1)
LABEL = "solved_1d"
EPS = 1e-6
# Features that move with the clock when a node is imagined some days older.
AGE_FEATURES = ("hours_with_target", "hours_since_event")
ZERO_WHEN_OLDER = ("pulls_last_day",)


@dataclass(frozen=True)
class ForecastConfig:
    horizons: tuple[int, ...] = (1, 3, 7)
    trees: int = 300
    learning_rate: float = 0.05
    leaves: int = 63
    min_leaf: int = 100
    # Recent days count more: a day this old has half the weight of yesterday.
    half_life_days: float = 5.0
    # The newest settled days, held out of the fit and used to set the level.
    level_days: int = 1
    # The level is set separately for nodes of different ages (hours since they could first be worked on)
    # and kinds: bursts of fast solves happen on fresh nodes and say little about long-open ones.
    level_ages: tuple[float, ...] = (72.0, 168.0, 336.0)
    # A group's own correction counts in full only once it has seen this many solves several times over.
    level_trust: float = 20.0
    min_train_days: int = 3
    seed: int = 0


@dataclass
class HazardForecaster:
    config: ForecastConfig = field(default_factory=ForecastConfig)
    columns: list[str] = field(default_factory=list)
    model: lgb.LGBMClassifier | None = None
    level: tuple[float, float] = (0.0, 1.0)
    shifts: dict[int, float] = field(default_factory=dict)

    def fit(self, rows: pd.DataFrame) -> "HazardForecaster":
        """Fit on rows whose one-day outcome is settled."""
        cfg = self.config
        rows = rows[rows[LABEL].notna()]
        self.columns = feature_columns(rows)
        age = (rows["landmark"].max() - rows["landmark"]).dt.total_seconds() / 86400.0
        weights = np.power(0.5, age / cfg.half_life_days).to_numpy()
        self.model = lgb.LGBMClassifier(
            n_estimators=cfg.trees,
            learning_rate=cfg.learning_rate,
            num_leaves=cfg.leaves,
            min_child_samples=cfg.min_leaf,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=cfg.seed,
            verbose=-1,
            n_jobs=8,
        )
        self.model.fit(rows[self.columns], rows[LABEL].astype(int), sample_weight=weights)
        return self

    def fit_with_level(self, rows: pd.DataFrame) -> "HazardForecaster":
        """Fit on all settled rows but the newest days, then set the level on those days.

        The model has not seen the days its level is set on, so the correction measures a real gap and
        not the model's memory of its own training rows.
        """
        rows = rows[rows[LABEL].notna()]
        days = np.sort(rows["landmark"].unique())
        held = days[-self.config.level_days :]
        recent = rows["landmark"] >= held[0]
        self.fit(rows[~recent])
        check = rows[recent]
        forecasts, outcomes = self.daily(check), check[LABEL].astype(int).to_numpy()
        self.level, self.shifts = (0.0, 1.0), {}
        if len(check) < 200 or not 0 < outcomes.sum() < len(outcomes):
            return self
        self.level = fit_map(forecasts, outcomes, slope=True)
        mapped = apply_map(forecasts, *self.level)
        groups = self._groups(check, 0)
        for key in np.unique(groups):
            inside = groups == key
            solves = int(outcomes[inside].sum())
            if solves == 0 or solves == inside.sum():
                # Nothing to fit a shift on; lean on how far the forecasts overshoot an empty group.
                expected = float(mapped[inside].sum())
                shift = -np.log1p(expected) if solves == 0 else 0.0
                self.shifts[int(key)] = float(shift)
                continue
            shift, _ = fit_map(mapped[inside], outcomes[inside], slope=False)
            self.shifts[int(key)] = float(shift) * solves / (solves + self.config.level_trust)
        return self

    def _groups(self, rows: pd.DataFrame, days_older: int) -> np.ndarray:
        """A code for each row's age band and kind, at its age ``days_older`` days from now."""
        hours = rows["hours_with_target"].to_numpy(dtype=float) + 24.0 * days_older
        band = np.digitize(hours, self.config.level_ages)
        step = (
            (rows["kind"].astype(str) == "step").to_numpy() if "kind" in rows else np.zeros(len(rows), bool)
        )
        return band * 2 + step

    def _levelled(self, raw: np.ndarray, rows: pd.DataFrame, days_older: int) -> np.ndarray:
        mapped = apply_map(raw, *self.level)
        if not self.shifts:
            return mapped
        groups = self._groups(rows, days_older)
        shift = np.array([self.shifts.get(int(g), 0.0) for g in np.unique(groups)])
        return apply_map(mapped, shift[np.searchsorted(np.unique(groups), groups)], 1.0)

    def daily(self, rows: pd.DataFrame, days_older: int = 0) -> np.ndarray:
        """Raw chance of falling within a day, each row imagined ``days_older`` days later and still open."""
        x = rows[self.columns]
        if days_older:
            x = x.copy()
            for column in AGE_FEATURES:
                if column in x:
                    x[column] = x[column] + 24.0 * days_older
            for column in ZERO_WHEN_OLDER:
                if column in x:
                    x[column] = 0
        return np.clip(self.model.predict_proba(x)[:, 1], EPS, 1 - EPS)

    def forecast(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Chance of an accepted proof within each horizon, with the raw daily rate alongside."""
        out = pd.DataFrame(
            {"id": rows["id"].to_numpy(), "landmark": rows["landmark"].to_numpy()}, index=rows.index
        )
        survive = np.ones(len(rows))
        for k in range(max(self.config.horizons)):
            raw = self.daily(rows, k)
            if k == 0:
                out["raw_1d"] = raw
            survive *= 1.0 - self._levelled(raw, rows, k)
            if k + 1 in self.config.horizons:
                out[f"p_{k + 1}d"] = np.clip(1.0 - survive, EPS, 1 - EPS)
        return out


def backtest(frame: pd.DataFrame, config: ForecastConfig | None = None) -> pd.DataFrame:
    """Forecast every day of the record in order, the way it would have been done at the time.

    Each morning the forecaster is rebuilt from the rows whose outcome was settled by then and asked about
    every node open that morning. Returns one row per forecast.
    """
    cfg = config or ForecastConfig()
    out = []
    for day in sorted(frame["landmark"].unique()):
        day = pd.Timestamp(day)
        known = frame[(frame["landmark"] + DAY <= day) & frame[LABEL].notna()]
        if known["landmark"].nunique() < cfg.min_train_days + cfg.level_days:
            continue
        forecaster = HazardForecaster(cfg).fit_with_level(known)
        out.append(forecaster.forecast(frame[frame["landmark"] == day]))
    return pd.concat(out) if out else pd.DataFrame()
