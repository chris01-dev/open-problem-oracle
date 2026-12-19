"""If a system takes a problem on, does it finish it?

The solve forecast mixes two things: whether anyone gets round to a problem, and whether they succeed
once they do. This module separates out the second for each system, as far as the public record allows.

A system *takes a problem on* the first time it submits anything in the problem's tree while the problem
is open: a proof, a reduction, a step of a reduction, or a pull request that is later closed unmerged. It
*finishes* if the problem is then solved, with that system credited, within the window. In the record only
about one such start in sixteen is an immediate success; the rest are reductions that may or may not
close, and attempts that are turned down.

What this cannot see is the attempt that ends with nothing submitted at all. Those records are private by
the site's own choice. So the number here is the chance of finishing *given that the system got far enough
to submit something*: an upper view of what a system can do with a problem, to be read next to the solve
forecast and not in place of it.
"""

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from opo.predict.dataset import feature_columns
from opo.predict.solvers import OTHER, SolverRecord

DAY = pd.Timedelta(days=1)
WINDOW_DAYS = 7
WHO = "taken_on_by"
LABEL = "finished"
PREFIX = "finish:"
MIN_ROWS = 500


def engagements(
    record: SolverRecord,
    problems: pd.DataFrame,
    known_until: pd.Timestamp | None = None,
    window_days: int = WINDOW_DAYS,
) -> pd.DataFrame:
    """Every first submission by a system in the tree of a problem that was open at the time.

    ``problems``: id, target_at, solved_at of catalogue problems. Returns root, system, started_at,
    landmark (the midnight before), finished (solved within the window with that system credited),
    solved (solved within the window by anyone) and closes_at (when the window ends). Where the record
    does not yet reach the end of the window (``known_until``), finished and solved are left empty.
    """
    first = record.pulls.sort_values("created_at").drop_duplicates(["root", "system"])
    first = first.rename(columns={"created_at": "started_at"})[["root", "system", "started_at"]]
    facts = problems.drop_duplicates("id").set_index("id")
    target = pd.to_datetime(first["root"].map(facts["target_at"]), utc=True)
    solved = pd.to_datetime(first["root"].map(facts["solved_at"]), utc=True)
    was_open = (
        target.notna() & (first["started_at"] >= target) & (solved.isna() | (solved > first["started_at"]))
    )
    first, solved = first[was_open].copy(), solved[was_open]
    credited = record.solved.drop_duplicates("id").set_index("id")["system"]
    first["closes_at"] = first["started_at"] + window_days * DAY
    first["solved"] = (solved <= first["closes_at"]).fillna(False).to_numpy()
    first[LABEL] = first["solved"] & (first["root"].map(credited) == first["system"]).to_numpy()
    first["solved"], first[LABEL] = first["solved"].astype(float), first[LABEL].astype(float)
    if known_until is not None:
        settled = first["closes_at"] <= pd.Timestamp(known_until)
        for column in ("solved", LABEL):
            first[column] = first[column].astype(float).where(settled)
    first["landmark"] = first["started_at"].dt.floor("D")
    return first.reset_index(drop=True)


def with_rows(started: pd.DataFrame, frame: pd.DataFrame, systems: list[str]) -> pd.DataFrame:
    """Join each start to the point-in-time row of its problem at the midnight before it.

    A problem that appeared after that midnight has no such row and is left out, here and when the model
    is used: forecasts are made for problems open in the morning.
    """
    rows = frame[frame["kind"] == "problem"].drop(columns=["root"])
    out = started.merge(rows, left_on=["root", "landmark"], right_on=["id", "landmark"], how="inner")
    out[WHO] = pd.Categorical(out["system"], categories=systems)
    return out


@dataclass
class FinishModel:
    """Chance that the system taking a problem on finishes it within the window."""

    systems: list[str]
    # Features left out. A window takes a week to close, so the model only ever learns from problems a
    # week younger than those it is asked about; anything that counts hours would be read out of range.
    without: tuple[str, ...] = ("hours_with_target", "hours_since_event")
    shift: float = 0.0
    trees: int = 200
    half_life_days: float = 7.0
    seed: int = 0
    features: list[str] = field(default_factory=list)
    model: lgb.LGBMClassifier | None = None
    rates: dict[str, float] = field(default_factory=dict)
    overall: float = 0.0
    rows_used: int = 0

    def fit(self, rows: pd.DataFrame) -> "FinishModel":
        """``rows``: starts whose window has closed, joined to their problem rows."""
        self.rows_used = len(rows)
        y = rows[LABEL].astype(int)
        self.overall = float((y.sum() + 1.0) / (len(y) + 2.0))
        grouped = y.groupby(rows["system"])
        # A system with few starts leans on the overall rate.
        self.rates = ((grouped.sum() + 10 * self.overall) / (grouped.count() + 10)).to_dict()
        apart = {LABEL, WHO, "solved", "system", "started_at", "closes_at", *self.without}
        self.features = [*[c for c in feature_columns(rows) if c not in apart], WHO]
        if len(rows) < MIN_ROWS or y.nunique() < 2:
            self.model = None
            return self
        age = (rows["started_at"].max() - rows["started_at"]).dt.total_seconds() / 86400.0
        self.model = lgb.LGBMClassifier(
            n_estimators=self.trees,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=self.seed,
            verbose=-1,
            n_jobs=8,
        )
        weights = np.power(0.5, age / self.half_life_days).to_numpy()
        self.model.fit(rows[self.features], y, sample_weight=weights)
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Chance of finishing for rows that carry the problem's features and who takes it on."""
        if self.model is None:
            named = rows[WHO].astype(str).map(self.rates)
            return named.fillna(self.overall).to_numpy(dtype=float)
        raw = np.clip(self.model.predict_proba(rows[self.features])[:, 1], 1e-6, 1 - 1e-6)
        return 1.0 / (1.0 + np.exp(-(np.log(raw / (1 - raw)) + self.shift)))

    def anchor(self, recent: pd.DataFrame, rate: float) -> "FinishModel":
        """Shift the level so that the average over recent starts equals the rate last seen.

        ``recent`` holds the newest starts, whose windows are still open; ``rate`` is the share finished
        among the starts whose windows closed most recently. The model keeps its ordering of problems and
        takes its level from what was last measured.
        """
        if self.model is None or recent.empty or not 0 < rate < 1:
            return self
        self.shift = 0.0
        raw = self.predict(recent)
        z = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
        low, high = -10.0, 10.0
        for _ in range(60):
            middle = (low + high) / 2
            if float(np.mean(1.0 / (1.0 + np.exp(-(z + middle))))) < rate:
                low = middle
            else:
                high = middle
        self.shift = (low + high) / 2
        return self

    def for_systems(self, problems: pd.DataFrame, systems: list[str]) -> pd.DataFrame:
        """One column per system: its chance of finishing each of these problems if it took it on today."""
        out = pd.DataFrame(index=problems.index)
        for system in systems:
            who = system if system in self.systems else OTHER
            asked = problems.assign(**{WHO: pd.Categorical([who] * len(problems), categories=self.systems)})
            out[f"{PREFIX}{system}"] = self.predict(asked).astype("float32")
        return out


ANCHOR_DAYS = 3


def fitted(rows: pd.DataFrame, systems: list[str], day: pd.Timestamp, **options) -> FinishModel | None:
    """The model as it could be built on the morning of ``day``: fitted on closed windows, level anchored."""
    known = rows[(rows["closes_at"] <= day) & rows[LABEL].notna()]
    if known["landmark"].nunique() < 3:
        return None
    model = FinishModel(systems, **options).fit(known)
    # The level comes from every closed window: the newest few alone are one cohort and swing too much.
    recent = rows[(rows["landmark"] < day) & (rows["landmark"] >= day - ANCHOR_DAYS * DAY)]
    if len(recent) >= 100:
        model.anchor(recent, model.overall)
    return model


def backtest(rows: pd.DataFrame, systems: list[str], **options) -> pd.DataFrame:
    """Score every day's starts with the model as it could have been built that morning."""
    out = []
    for day in sorted(rows["landmark"].unique()):
        day = pd.Timestamp(day)
        today = rows[(rows["landmark"] == day) & rows[LABEL].notna()]
        model = fitted(rows, systems, day, **options)
        if model is None or today.empty:
            continue
        out.append(
            today[["root", "system", "landmark", "started_at", "closes_at", LABEL, "solved"]].assign(
                forecast=model.predict(today),
                by_system=today["system"].map(model.rates).fillna(model.overall).to_numpy(),
                overall=model.overall,
            )
        )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
