"""Forecasters with one calling convention: fit on past rows, return probabilities for the asked rows.

The simple ones exist to be beaten. A forecast that cannot beat "the recent base rate" or "older nodes are
solved less often" has learned nothing worth showing.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from opo.predict.dataset import feature_columns

ACTIVITY = [
    "hours_with_target", "pulls_opened", "pulls_closed_unmerged", "pulls_last_day", "open_pulls",
    "reductions", "hours_since_event",
]  # fmt: skip


def base_rate(train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame) -> np.ndarray:
    """The solve rate of the most recent settled days, the same for every node."""
    recent = train["landmark"] >= train["landmark"].max() - pd.Timedelta(days=2)
    rate = y[recent.to_numpy()].mean() if recent.any() else y.mean()
    return np.full(len(test), rate)


def age_only(train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame) -> np.ndarray:
    """How long the node has been open and whether it is a step: nothing else."""

    def design(frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack([np.log1p(frame["hours_with_target"].fillna(0)), frame["kind"] == "step"])

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(design(train), y)
    return model.predict_proba(design(test))[:, 1]


def _recency_weights(train: pd.DataFrame, half_life_days: float) -> np.ndarray:
    age = (train["landmark"].max() - train["landmark"]).dt.total_seconds() / 86400.0
    return np.power(0.5, age / half_life_days).to_numpy()


def boosted(
    columns: list[str] | None = None,
    half_life_days: float | None = 5.0,
    trees: int = 300,
    seed: int = 0,
):
    """Gradient-boosted trees on the given columns, with recent days weighted more."""

    def model(train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame) -> np.ndarray:
        cols = columns or feature_columns(train)
        clf = lgb.LGBMClassifier(
            n_estimators=trees,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=seed,
            verbose=-1,
            n_jobs=8,
        )
        weights = _recency_weights(train, half_life_days) if half_life_days else None
        clf.fit(train[cols], y, sample_weight=weights)
        return clf.predict_proba(test[cols])[:, 1]

    return model
