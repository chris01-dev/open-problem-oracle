"""Forward-in-time evaluation of solve forecasts.

For each test day the model is fitted only on rows whose label was already settled by that day, then asked
about the nodes open on that day. Scores are computed on the pooled test predictions. A forecaster is only
as good as its margin over simple references, so every score comes with three of them: the recent base
rate, age alone, and the heuristic difficulty-free metadata.

Calibration is judged by a reliability table: among nodes given about p, the share that were solved.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

EPS = 1e-6
Model = Callable[[pd.DataFrame, np.ndarray, pd.DataFrame], np.ndarray]


@dataclass(frozen=True)
class Fold:
    day: pd.Timestamp
    train: np.ndarray
    test: np.ndarray


def forward_folds(
    frame: pd.DataFrame, label: str, horizon: pd.Timedelta, min_train_days: int = 3
) -> list[Fold]:
    """One fold per test day. Training rows are those whose horizon had fully elapsed by that day."""
    labelled = frame[label].notna().to_numpy()
    days = sorted(frame.loc[labelled, "landmark"].unique())
    landmark = frame["landmark"].to_numpy()
    folds = []
    for day in days:
        known = labelled & (frame["landmark"] + horizon <= day).to_numpy()
        if len(np.unique(landmark[known])) < min_train_days:
            continue
        test = labelled & (landmark == day)
        if test.any():
            folds.append(Fold(pd.Timestamp(day), np.flatnonzero(known), np.flatnonzero(test)))
    return folds


def run(
    frame: pd.DataFrame, label: str, horizon: pd.Timedelta, model: Model, min_train_days: int = 3
) -> pd.Series:
    """Out-of-time predictions for every test row; rows never tested are missing."""
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    for fold in forward_folds(frame, label, horizon, min_train_days):
        train = frame.iloc[fold.train]
        y = train[label].astype(int).to_numpy()
        out.iloc[fold.test] = np.clip(model(train, y, frame.iloc[fold.test]), EPS, 1 - EPS)
    return out


def scores(y: np.ndarray, p: np.ndarray, reference: np.ndarray | None = None) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    out = {
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "ap": float(average_precision_score(y, p)) if y.sum() else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_forecast": float(p.mean()),
    }
    if reference is not None:
        ref = brier_score_loss(y, np.clip(reference, EPS, 1 - EPS))
        out["brier_skill"] = float(1 - out["brier"] / ref) if ref > 0 else float("nan")
    return out


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Equal-count bins of the forecast: mean forecast against the share actually solved."""
    frame = pd.DataFrame({"y": np.asarray(y, dtype=int), "p": np.asarray(p, dtype=float)})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), q=min(bins, len(frame)), labels=False)
    table = (
        frame.groupby("bin").agg(n=("y", "size"), forecast=("p", "mean"), solved=("y", "mean")).reset_index()
    )
    table["gap"] = table["solved"] - table["forecast"]
    return table


def calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Mean absolute gap between forecast and outcome over equal-count bins, weighted by bin size."""
    table = reliability(y, p, bins)
    return float((table["n"] * table["gap"].abs()).sum() / table["n"].sum())


def bootstrap_gain(
    y: np.ndarray,
    worse: np.ndarray,
    better: np.ndarray,
    groups: np.ndarray,
    samples: int = 300,
    seed: int = 0,
) -> dict[str, tuple[float, float, float]]:
    """Gain of one forecast over another in Brier and AUC, resampling whole groups (root problems)."""
    y = np.asarray(y, dtype=int)
    codes, _ = pd.factorize(groups)
    order = np.argsort(codes, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(codes))])
    rng = np.random.default_rng(seed)
    brier, auc = [], []
    for _ in range(samples):
        picks = rng.integers(0, len(bounds) - 1, len(bounds) - 1)
        idx = np.concatenate([order[bounds[g] : bounds[g + 1]] for g in picks])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        brier.append(brier_score_loss(yy, worse[idx]) - brier_score_loss(yy, better[idx]))
        auc.append(roc_auc_score(yy, better[idx]) - roc_auc_score(yy, worse[idx]))

    def summary(values: list[float]) -> tuple[float, float, float]:
        low, mid, high = np.percentile(values, [2.5, 50, 97.5])
        return float(low), float(mid), float(high)

    return {"brier_gain": summary(brier), "auc_gain": summary(auc)}
