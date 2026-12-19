"""The solve forecaster: a daily rate, kept at the right level, compounded over the days ahead.

Four choices, each made because the alternative measurably failed on this record:

1. The model predicts whether a node falls within the next day. One-day outcomes settle after a day and
   cover nodes of every age, so the model is never asked about an age it has not seen. A model fitted
   directly on seven-day outcomes had to extrapolate and forecast 7% where 19% happened.
2. The level is corrected every day. The newest settled day is held out of the fit, the fitted model is
   scored on it, and a two-parameter map brings those forecasts in line with what happened; a further
   shift per age band and kind follows, because bursts of fast solves on fresh nodes say little about
   nodes that have been open for weeks. Without any correction the daily forecast averaged 2.2% against
   3.9%; with the map alone, problems open more than two weeks were forecast at 0.7% a day against 0.4%.
3. Long-open nodes get one more correction. Among them, small groups behave very differently: a famous
   conjecture and a routine question both look like "a problem open for two weeks". For each source and
   each number of attempts, the solves of the last week are compared with what was forecast for that
   group on those mornings, and the forecast is scaled by the ratio, pulled toward one where there is
   little to go on. Before it, long-open problems from one encyclopaedia list were forecast at 8% a week
   against 1.3% solved, and problems with more than ten failed attempts at 31% against none.
4. Longer horizons are a survival product: the chance of surviving each of the next days, with the node's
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
OLD = "|old|"
MIN_ROWS = 200
# Features that move with the clock when a node is imagined some days older.
AGE_FEATURES = ("hours_with_target", "hours_since_event")
ZERO_WHEN_OLDER = ("pulls_last_day",)


@dataclass(frozen=True)
class ForecastConfig:
    horizons: tuple[int, ...] = (1, 3, 7, 14)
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
    # Finer groups (source, number of attempts) are too small to correct from one day. Their solves are
    # compared with what was forecast over this many recent days, and the ratio is pulled toward one by
    # this many imagined solves.
    memory_days: int = 7
    memory_trust: float = 3.0
    old_after_hours: float = 168.0
    attempt_bands: tuple[int, ...] = (1, 2, 4, 11)
    min_train_days: int = 3
    seed: int = 0


@dataclass
class HazardForecaster:
    config: ForecastConfig = field(default_factory=ForecastConfig)
    columns: list[str] = field(default_factory=list)
    model: lgb.LGBMClassifier | None = None
    level: tuple[float, float] = (0.0, 1.0)
    shifts: dict[int, float] = field(default_factory=dict)
    ratios: list[dict[str, float]] = field(default_factory=list)
    residuals: pd.DataFrame | None = None
    rate: float = 0.0

    def fit(self, rows: pd.DataFrame) -> "HazardForecaster":
        """Fit on rows whose one-day outcome is settled."""
        cfg = self.config
        rows = rows[rows[LABEL].notna()]
        self.columns = feature_columns(rows)
        outcomes = rows[LABEL].astype(int)
        # Too little to learn from, as on the first days of a record: every node gets the plain rate.
        self.rate = float((outcomes.sum() + 0.5) / (len(outcomes) + 1.0))
        if len(rows) < MIN_ROWS or outcomes.nunique() < 2:
            self.model = None
            return self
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
        self.model.fit(rows[self.columns], outcomes, sample_weight=weights)
        return self

    def fit_with_level(
        self, rows: pd.DataFrame, memory: list[pd.DataFrame] | None = None
    ) -> "HazardForecaster":
        """Fit on all settled rows but the newest days, then set the level on those days.

        The model has not seen the days its level is set on, so the correction measures a real gap and
        not the model's memory of its own training rows. ``memory`` holds the ``residuals`` of forecasters
        fitted on earlier mornings; with it, small groups are corrected from several days of evidence.
        """
        rows = rows[rows[LABEL].notna()]
        days = np.sort(rows["landmark"].unique())
        held = days[-self.config.level_days :]
        recent = rows["landmark"] >= held[0]
        self.fit(rows[~recent])
        check = rows[recent]
        forecasts, outcomes = self.daily(check), check[LABEL].astype(int).to_numpy()
        self.level, self.shifts, self.ratios, self.residuals = (0.0, 1.0), {}, [], None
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
        first, second = self._fine_groups(check, 0)
        self.residuals = pd.DataFrame(
            {"g0": first, "g1": second, "p": self._levelled(forecasts, check, 0), "y": outcomes}
        )
        keep = self.config.memory_days - 1
        earlier = list(memory or [])[-keep:] if keep > 0 else []
        pool = pd.concat([*earlier, self.residuals], ignore_index=True)
        if self.config.memory_days <= 0:
            pool = pool.iloc[:0]
        p = pool["p"].to_numpy()
        for name in ("g0", "g1"):
            sums = pd.DataFrame({"g": pool[name], "p": p, "y": pool["y"]}).groupby("g")[["p", "y"]].sum()
            trust = self.config.memory_trust
            ratio = np.log((sums["y"] + trust) / (sums["p"] + trust))
            # Fresh nodes move in bursts that a week of memory would only chase; they keep the daily level.
            ratio = ratio[[OLD in str(key) for key in ratio.index]]
            self.ratios.append(ratio.to_dict())
            # The next grouping is judged on forecasts already corrected by this one.
            if len(pool):
                p = apply_map(p, pool[name].map(ratio).fillna(0.0).to_numpy(dtype=float), 1.0)
        return self

    def _fine_groups(self, rows: pd.DataFrame, days_older: int) -> tuple[pd.Series, pd.Series]:
        """Two finer groupings: by source and by number of attempts, each split by age and kind."""
        hours = rows["hours_with_target"].to_numpy(dtype=float) + 24.0 * days_older
        old = pd.Series(np.where(hours > self.config.old_after_hours, OLD, "|fresh|"), index=rows.index)
        kind = rows["kind"].astype(str) if "kind" in rows else pd.Series("", index=rows.index)
        source = rows["source"].astype(str) if "source" in rows else pd.Series("", index=rows.index)
        tries = rows["pulls_opened"].to_numpy() if "pulls_opened" in rows else np.zeros(len(rows))
        band = pd.Series(np.digitize(tries, self.config.attempt_bands), index=rows.index).astype(str)
        tail = old + kind
        return source + tail, band + tail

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
        levelled = apply_map(mapped, shift[np.searchsorted(np.unique(groups), groups)], 1.0)
        if self.ratios:
            for ratio, group in zip(self.ratios, self._fine_groups(rows, days_older), strict=True):
                levelled = apply_map(levelled, group.map(ratio).fillna(0.0).to_numpy(dtype=float), 1.0)
        return levelled

    def daily(self, rows: pd.DataFrame, days_older: int = 0) -> np.ndarray:
        """Raw chance of falling within a day, each row imagined ``days_older`` days later and still open."""
        if self.model is None:
            return np.full(len(rows), np.clip(self.rate, EPS, 1 - EPS))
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
    memory: list[pd.DataFrame] = []
    for day in sorted(frame["landmark"].unique()):
        day = pd.Timestamp(day)
        known = frame[(frame["landmark"] + DAY <= day) & frame[LABEL].notna()]
        if known["landmark"].nunique() < cfg.min_train_days + cfg.level_days:
            continue
        forecaster = HazardForecaster(cfg).fit_with_level(known, memory)
        if forecaster.residuals is not None:
            memory.append(forecaster.residuals)
        out.append(forecaster.forecast(frame[frame["landmark"] == day]))
    return pd.concat(out) if out else pd.DataFrame()
