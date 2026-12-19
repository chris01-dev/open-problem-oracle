"""Keeping forecasts honest while the world moves.

The solve rate on this platform swings from day to day: a batch of new solvers arrives, a class of problems
is swept. A model fitted on last week's level is then wrong by a constant factor however well it ranks.
The remedy used here is to re-fit a two-parameter map on the newest outcomes that were already settled
when the forecast was made, and to pass each day's raw forecast through it. The map never sees an outcome
from the future of the day it is applied to.
"""

import numpy as np
import pandas as pd

EPS = 1e-6
WINDOW = pd.Timedelta(days=3)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def _log_likelihood(a: float, b: float, z: np.ndarray, y: np.ndarray) -> float:
    q = np.clip(expit(a + b * z), EPS, 1 - EPS)
    return float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))


def fit_map(p: np.ndarray, y: np.ndarray, slope: bool = True) -> tuple[float, float]:
    """(a, b) such that expit(a + b * logit(p)) matches the outcomes. With ``slope=False`` b stays 1.

    Maximum likelihood by Newton's method with step halving; two parameters need no library.
    """
    y = np.asarray(y, dtype=float)
    z = logit(p)
    if y.min() == y.max():
        return 0.0, 1.0
    a, b = 0.0, 1.0
    best = _log_likelihood(a, b, z, y)
    for _ in range(100):
        q = expit(a + b * z)
        w = np.maximum(q * (1 - q), 1e-9)
        g_a, h_aa = np.sum(y - q), np.sum(w)
        if slope:
            g_b = np.sum((y - q) * z)
            h_ab, h_bb = np.sum(w * z), np.sum(w * z * z)
            det = h_aa * h_bb - h_ab * h_ab
            if det <= 1e-12:
                break
            da = (h_bb * g_a - h_ab * g_b) / det
            db = (h_aa * g_b - h_ab * g_a) / det
        else:
            da, db = g_a / h_aa, 0.0
        # A full Newton step can overshoot when the starting point is far off; halve it until it helps.
        scale = 1.0
        while scale > 1e-6:
            trial = _log_likelihood(a + scale * da, b + scale * db, z, y)
            if trial >= best:
                break
            scale /= 2
        a, b = a + scale * da, b + scale * db
        if trial - best < 1e-12:
            break
        best = trial
    return float(a), float(b)


def apply_map(p: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.clip(expit(a + b * logit(p)), EPS, 1 - EPS)


def trailing(
    frame: pd.DataFrame,
    raw: pd.Series,
    label: str,
    horizon: pd.Timedelta,
    window: pd.Timedelta = WINDOW,
    slope: bool = True,
    min_rows: int = 2000,
) -> pd.Series:
    """Recalibrate each day's forecasts on the settled outcomes of the days just before it.

    ``raw`` holds out-of-time forecasts (missing where none was made). For a day ``d`` the map is fitted on
    rows whose own day ``t`` satisfies ``d - horizon - window <= t <= d - horizon``: their horizon had
    fully elapsed by ``d``, and they are the freshest such rows. Days without enough settled rows keep
    their raw forecast.
    """
    out = raw.copy()
    have = raw.notna() & frame[label].notna()
    days = sorted(frame.loc[raw.notna(), "landmark"].unique())
    for day in days:
        day = pd.Timestamp(day)
        settled = have & (frame["landmark"] <= day - horizon) & (frame["landmark"] >= day - horizon - window)
        if settled.sum() < min_rows:
            continue
        a, b = fit_map(raw[settled].to_numpy(), frame.loc[settled, label].astype(int).to_numpy(), slope)
        today = (frame["landmark"] == day) & raw.notna()
        out[today] = apply_map(raw[today].to_numpy(), a, b)
    return out
