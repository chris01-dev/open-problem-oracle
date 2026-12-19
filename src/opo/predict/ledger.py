"""The forecast ledger: what was forecast, when, and how it turned out.

Every run appends one file of forecasts and one line to a chain. Each line carries the hash of its file and
the hash of the line before it, so a forecast cannot be quietly changed after the outcome is known without
breaking every later line. Scoring only ever reads forecasts from here, never from a model re-run.
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from opo.predict import evaluate as ev

CHAIN = "chain.jsonl"
GENESIS = "0" * 64
HORIZONS = (1, 3, 7, 14)
# The window the headline number and every per-system figure refer to.
HEADLINE = 7
# Columns kept beside the forecasts: how long the node had been open, and each system's share.
EXTRA = ("hours_open",)
SHARE = "share:"
# Each system's chance of finishing a problem it takes on.
FINISH = "finish:"


@dataclass(frozen=True)
class Entry:
    landmark: str
    made_at: str
    file: str
    rows: int
    sha256: str
    prev: str
    note: str = ""

    def line(self) -> str:
        return json.dumps(self.__dict__, sort_keys=True)

    def digest(self) -> str:
        return hashlib.sha256(self.line().encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Ledger:
    def __init__(self, root: Path) -> None:
        self.root = root

    def entries(self) -> list[Entry]:
        path = self.root / CHAIN
        if not path.exists():
            return []
        return [
            Entry(**json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def has(self, landmark: datetime) -> bool:
        stamp = landmark.astimezone(UTC).isoformat()
        return any(e.landmark == stamp for e in self.entries())

    def append(
        self, forecasts: pd.DataFrame, landmark: datetime, made_at: datetime | None = None, note: str = ""
    ) -> Entry:
        """Record one run. A landmark is forecast once; a second run for it is refused."""
        if self.has(landmark):
            raise ValueError(f"forecasts for {landmark.isoformat()} are already recorded")
        self.root.mkdir(parents=True, exist_ok=True)
        made_at = made_at or datetime.now(UTC)
        name = f"{landmark.astimezone(UTC).strftime('%Y%m%dT%H%M%SZ')}.parquet"
        columns = ["id", "raw_1d", *[f"p_{h}d" for h in HORIZONS if f"p_{h}d" in forecasts]]
        columns += [c for c in forecasts.columns if c in EXTRA or c.startswith((SHARE, FINISH))]
        forecasts[columns].sort_values("id").reset_index(drop=True).to_parquet(self.root / name, index=False)
        chain = self.entries()
        entry = Entry(
            landmark=landmark.astimezone(UTC).isoformat(),
            made_at=made_at.astimezone(UTC).isoformat(),
            file=name,
            rows=len(forecasts),
            sha256=_file_hash(self.root / name),
            prev=chain[-1].digest() if chain else GENESIS,
            note=note,
        )
        with open(self.root / CHAIN, "a", encoding="utf-8", newline="\n") as f:
            f.write(entry.line() + "\n")
        return entry

    def verify(self) -> list[str]:
        """Problems found in the chain; empty when every file and every link is intact."""
        problems, prev = [], GENESIS
        for i, e in enumerate(self.entries()):
            if e.prev != prev:
                problems.append(f"entry {i} ({e.landmark}): broken link")
            path = self.root / e.file
            if not path.exists():
                problems.append(f"entry {i} ({e.landmark}): file missing")
            elif _file_hash(path) != e.sha256:
                problems.append(f"entry {i} ({e.landmark}): file changed")
            prev = e.digest()
        return problems

    def load(self) -> pd.DataFrame:
        frames = []
        for e in self.entries():
            frame = pd.read_parquet(self.root / e.file)
            frame["landmark"] = pd.Timestamp(e.landmark)
            frame["made_at"] = pd.Timestamp(e.made_at)
            frames.append(frame)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def latest(self) -> pd.DataFrame:
        chain = self.entries()
        if not chain:
            return pd.DataFrame()
        frame = pd.read_parquet(self.root / chain[-1].file)
        frame["landmark"] = pd.Timestamp(chain[-1].landmark)
        return frame


def score(forecasts: pd.DataFrame, solved_at: pd.Series, known_until: datetime) -> pd.DataFrame:
    """One row per forecast day and horizon whose window has fully passed.

    ``solved_at`` maps node id to the moment it fell (missing if it has not). A horizon is scored for a day
    only when the record reaches the end of its window, so nothing unfinished is counted as a miss.
    """
    rows = []
    if forecasts.empty:
        return pd.DataFrame(rows)
    known_until = pd.Timestamp(known_until)
    fell = forecasts["id"].map(solved_at)
    for landmark, idx in forecasts.groupby("landmark").groups.items():
        part = forecasts.loc[idx]
        when = fell.loc[idx]
        for h in HORIZONS:
            column = f"p_{h}d"
            end = landmark + pd.Timedelta(days=h)
            if column not in part or end > known_until:
                continue
            y = ((when > landmark) & (when <= end)).fillna(False).astype(int).to_numpy()
            p = part[column].to_numpy()
            s = ev.scores(y, p)
            rows.append(
                {
                    "landmark": landmark,
                    "horizon_days": h,
                    "n": len(y),
                    "solved": float(y.mean()),
                    "forecast": float(p.mean()),
                    "auc": s["auc"],
                    "brier": s["brier"],
                    "brier_skill": float(1 - s["brier"] / max(y.mean() * (1 - y.mean()), 1e-9)),
                    "calibration_error": ev.calibration_error(y, p) if len(y) >= 100 else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def reliability(
    forecasts: pd.DataFrame, solved_at: pd.Series, known_until: datetime, horizon: int
) -> pd.DataFrame:
    """Forecast against outcome in ten equal groups, pooled over every day whose window has passed."""
    known_until = pd.Timestamp(known_until)
    column = f"p_{horizon}d"
    done = forecasts[forecasts["landmark"] + pd.Timedelta(days=horizon) <= known_until]
    if done.empty or column not in done:
        return pd.DataFrame()
    fell = done["id"].map(solved_at)
    end = done["landmark"] + pd.Timedelta(days=horizon)
    y = ((fell > done["landmark"]) & (fell <= end)).fillna(False).astype(int).to_numpy()
    return ev.reliability(y, np.asarray(done[column], dtype=float))
