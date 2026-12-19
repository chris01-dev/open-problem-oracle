"""From the warehouse to recorded forecasts and a scoreboard.

One run does four things: builds the point-in-time rows, replays every past day as it would have been
forecast at the time, records today's forecast in the live ledger, and scores everything whose window has
closed. Replayed days and live days are kept in separate ledgers and are labelled as such wherever they
are shown: a replay is a reconstruction, a live entry was written before its outcome existed.
"""

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from opo.predict import attempts, dataset, engagement, neighbours, solvers
from opo.predict import evaluate as ev
from opo.predict.forecaster import DAY, ForecastConfig, HazardForecaster
from opo.predict.ledger import HORIZONS, SHARE, Ledger
from opo.store.warehouse import Warehouse

EDGES = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)
AGES = (
    (0, 24, "under a day"),
    (24, 72, "1 to 3 days"),
    (72, 168, "3 to 7 days"),
    (168, 336, "1 to 2 weeks"),
    (336, None, "over 2 weeks"),
)
MIN_SCORED = 50
GRAPH = "neighbours.npz"
FINISH_FILE = "finish.parquet"


def all_landmarks(w: Warehouse, end: datetime) -> list[datetime]:
    """Every midnight from the second day of the record to the last one the record reaches."""
    first = w.con.execute("SELECT min(target_at) FROM nodes WHERE target_at IS NOT NULL").fetchall()[0][0]
    if first is None:
        return []
    start = first.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=2)
    return dataset.landmarks(start, end)


def load_rows(w: Warehouse, folder: Path, refresh: bool = False) -> pd.DataFrame:
    """The landmark rows, rebuilt only when the record has moved on since they were cached."""
    end = dataset.data_end(w)
    cache, stamp = folder / "rows.parquet", folder / "rows.json"
    fresh = not refresh and cache.exists() and stamp.exists()
    if fresh and json.loads(stamp.read_text(encoding="utf-8")).get("data_end") == end.isoformat():
        frame = pd.read_parquet(cache)
        for column in dataset.CATEGORICAL:
            frame[column] = frame[column].astype("category")
        return frame
    frame = dataset.build(w, all_landmarks(w, end))
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache, index=False)
    stamp.write_text(json.dumps({"data_end": end.isoformat(), "rows": len(frame)}), encoding="utf-8")
    return frame


def attach_systems(frame: pd.DataFrame, record: solvers.SolverRecord) -> pd.DataFrame:
    frame = pd.concat([frame, solvers.system_features(record, frame)], axis=1)
    by = solvers.delivered_by(record, frame, days=1)
    frame[solvers.LABEL] = by.where(frame["solved_1d"].notna(), None)
    return frame


def forecast_day(
    frame: pd.DataFrame,
    record: solvers.SolverRecord,
    day: pd.Timestamp,
    config: ForecastConfig,
    memory: list[pd.DataFrame] | None = None,
) -> pd.DataFrame | None:
    """Forecast one landmark from what was settled by its morning; nothing if there is too little history."""
    known = frame[(frame["landmark"] + DAY <= day) & frame["solved_1d"].notna()]
    if known["landmark"].nunique() < config.min_train_days + config.level_days:
        return None
    today = frame[frame["landmark"] == day]
    if today.empty:
        return None
    forecaster = HazardForecaster(config).fit_with_level(known, memory)
    if memory is not None and forecaster.residuals is not None:
        memory.append(forecaster.residuals)
    made = forecaster.forecast(today)
    made["hours_open"] = today["hours_with_target"].to_numpy()
    shares = solvers.ShareModel(record.columns, seed=config.seed).fit(known).shares(today)
    for system in record.columns:
        made[f"{SHARE}{system}"] = shares[system].astype("float32").to_numpy()
    return made


def _bins(y: np.ndarray, p: np.ndarray) -> list[dict]:
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:], strict=True):
        inside = (p >= lo) & ((p < hi) | (hi == 1.0))
        if inside.sum():
            out.append(
                {
                    "low": lo,
                    "high": hi,
                    "n": int(inside.sum()),
                    "forecast": float(p[inside].mean()),
                    "solved": float(y[inside].mean()),
                }
            )
    return out


def _summary(y: np.ndarray, p: np.ndarray) -> dict:
    s = ev.scores(y, p)
    spread = float(y.mean() * (1 - y.mean()))
    return {
        "n": len(y),
        "solved": float(y.mean()),
        "forecast": float(p.mean()),
        "auc": float(s["auc"]),
        "brier": float(s["brier"]),
        "brier_skill": float(1 - s["brier"] / spread) if spread > 0 else None,
        "calibration_error": float(ev.calibration_error(y, p)),
    }


def score_group(
    forecasts: pd.DataFrame, record: solvers.SolverRecord, known_until: datetime, group: list[str]
) -> dict:
    """How well the chance that one of ``group`` delivers the proof has matched what happened."""
    known_until = pd.Timestamp(known_until)
    solved = record.solved.drop_duplicates("id").set_index("id")
    when, who = forecasts["id"].map(solved["solved_at"]), forecasts["id"].map(solved["system"])
    columns = [f"{SHARE}{system}" for system in group if f"{SHARE}{system}" in forecasts]
    out: dict = {"systems": group, "names": [record.names.get(g, g) for g in group], "horizons": {}}
    if not columns:
        return out
    share = forecasts[columns].fillna(0).sum(axis=1).to_numpy(dtype=float)
    for h in HORIZONS:
        end = forecasts["landmark"] + h * DAY
        done = (end <= known_until).to_numpy()
        if f"p_{h}d" not in forecasts or done.sum() < MIN_SCORED:
            continue
        part = forecasts[done]
        fell = ((when[done] > part["landmark"]) & (when[done] <= end[done])).fillna(False).to_numpy()
        y = (fell & who[done].isin(group).to_numpy()).astype(int)
        p = part[f"p_{h}d"].to_numpy(dtype=float) * share[done]
        if y.min() == y.max():
            continue
        days = [
            {
                "landmark": landmark.isoformat(),
                "n": len(idx),
                "delivered": float(y[idx].mean()),
                "forecast": float(p[idx].mean()),
            }
            for landmark, idx in part.groupby("landmark").indices.items()
        ]
        out["horizons"][str(h)] = {
            "n": len(y),
            "delivered": float(y.mean()),
            "forecast": float(p.mean()),
            "auc": float(ev.scores(y, p)["auc"]),
            "calibration_error": float(ev.calibration_error(y, p)),
            "bins": _bins(y, p),
            "days": days,
        }
    return out


def score_finish(made: pd.DataFrame, record: solvers.SolverRecord) -> dict:
    """How the chance of finishing a problem once taken on has matched what happened, from the replay."""
    if made.empty or made[engagement.LABEL].nunique() < 2:
        return {}
    y = made[engagement.LABEL].astype(int).to_numpy()
    p = made["forecast"].to_numpy(dtype=float)
    plain = made["by_system"].to_numpy(dtype=float)
    systems = []
    for system, part in made.groupby("system"):
        if len(part) >= MIN_SCORED:
            systems.append(
                {
                    "system": system,
                    "name": record.names.get(system, system),
                    "starts": len(part),
                    "finished": float(part[engagement.LABEL].mean()),
                    "forecast": float(part["forecast"].mean()),
                }
            )
    return {
        **_summary(y, p),
        "window_days": engagement.WINDOW_DAYS,
        "days": int(made["landmark"].nunique()),
        "brier_of_system_averages": float(ev.scores(y, plain)["brier"]),
        "auc_of_system_averages": float(ev.scores(y, plain)["auc"]),
        "bins": _bins(y, p),
        "systems": sorted(systems, key=lambda row: -row["starts"]),
    }


def scoreboard(forecasts: pd.DataFrame, record: solvers.SolverRecord, known_until: datetime) -> dict:
    """Everything the scoreboard page shows, from recorded forecasts whose windows have closed."""
    known_until = pd.Timestamp(known_until)
    solved = record.solved.drop_duplicates("id").set_index("id")
    when, who = forecasts["id"].map(solved["solved_at"]), forecasts["id"].map(solved["system"])
    out: dict = {"known_until": known_until.isoformat(), "horizons": {}, "systems": []}
    for h in HORIZONS:
        column = f"p_{h}d"
        end = forecasts["landmark"] + h * DAY
        done = (end <= known_until).to_numpy()
        if column not in forecasts or done.sum() < MIN_SCORED:
            continue
        part = forecasts[done]
        y = ((when[done] > part["landmark"]) & (when[done] <= end[done])).fillna(False).astype(int).to_numpy()
        p = part[column].to_numpy(dtype=float)
        if y.min() == y.max():
            continue
        days = []
        for landmark, idx in part.groupby("landmark").indices.items():
            days.append(
                {
                    "landmark": landmark.isoformat(),
                    "live": bool(part["live"].iloc[idx].all()),
                    "n": len(idx),
                    "solved": float(y[idx].mean()),
                    "forecast": float(p[idx].mean()),
                }
            )
        ages = []
        hours = part["hours_open"].to_numpy(dtype=float)
        for lo, hi, name in AGES:
            inside = (hours >= lo) & ((hours < hi) if hi is not None else True)
            if inside.sum() >= MIN_SCORED:
                ages.append(
                    {
                        "age": name,
                        "n": int(inside.sum()),
                        "solved": float(y[inside].mean()),
                        "forecast": float(p[inside].mean()),
                    }
                )
        out["horizons"][str(h)] = {**_summary(y, p), "days": days, "bins": _bins(y, p), "ages": ages}
        for system in record.columns:
            share = f"{SHARE}{system}"
            if share not in part:
                continue
            mine = (y.astype(bool) & (who[done] == system).to_numpy()).astype(int)
            if mine.sum() < MIN_SCORED:
                continue
            q = p * part[share].fillna(0).to_numpy(dtype=float)
            out["systems"].append(
                {
                    "system": system,
                    "name": record.names.get(system, system),
                    "horizon_days": h,
                    "n": len(mine),
                    "delivered": float(mine.mean()),
                    "forecast": float(q.mean()),
                    "auc": float(ev.scores(mine, q)["auc"]),
                }
            )
    return out


def run(
    w: Warehouse,
    folder: Path,
    config: ForecastConfig | None = None,
    refresh: bool = False,
    progress=None,
    focus: list[str] | None = None,
    attempt_log: Path | None = None,
) -> dict:
    """Replay the past, record today, score what has closed. Returns the scoreboard."""
    config = config or ForecastConfig()
    end = dataset.data_end(w)
    record = solvers.read_record(w)
    frame = load_rows(w, folder, refresh)
    graph_path = folder / GRAPH
    if graph_path.exists():
        graph = neighbours.Graph.load(graph_path)
        frame = pd.concat(
            [frame, neighbours.features(graph, neighbours.read_history(w, graph), frame)], axis=1
        )
    problems = w.con.execute("SELECT id, target_at, solved_at FROM nodes WHERE kind = 'problem'").df()
    started = engagement.with_rows(engagement.engagements(record, problems, end), frame, record.columns)
    frame = attach_systems(frame, record)
    days = [pd.Timestamp(d) for d in sorted(frame["landmark"].unique())]
    live, replay_dir = Ledger(folder / "live"), folder / "replay"
    if replay_dir.exists():
        shutil.rmtree(replay_dir)
    replay = Ledger(replay_dir)
    newest = days[-1] if days else None
    memory: list[pd.DataFrame] = []
    for i, day in enumerate(days):
        if progress:
            progress(i + 1, len(days))
        is_newest = day == newest and frame.loc[frame["landmark"] == day, "solved_1d"].isna().all()
        made = forecast_day(frame, record, day, config, memory)
        finish = None
        if is_newest:
            finisher = engagement.fitted(started, record.columns, day)
            today = frame[(frame["landmark"] == day) & (frame["kind"] == "problem")]
            if finisher is not None and not today.empty:
                finish = finisher.for_systems(today, record.columns)
                # Also kept beside the ledger, so a day recorded before this existed can still show it.
                beside = finish.assign(id=today["id"].to_numpy(), landmark=day)
                beside.to_parquet(folder / "finish.parquet.partial", index=False)
                (folder / "finish.parquet.partial").replace(folder / FINISH_FILE)
        if is_newest and live.has(day.to_pydatetime()):
            continue
        if made is None:
            continue
        if is_newest:
            if finish is not None:
                made = made.join(finish)
            live.append(made, day.to_pydatetime())
        else:
            replay.append(made, day.to_pydatetime(), made_at=end, note="replay")
    recorded = live.load().assign(live=True)
    replayed = replay.load().assign(live=False)
    if not recorded.empty and not replayed.empty:
        replayed = replayed[~replayed["landmark"].isin(set(recorded["landmark"]))]
    forecasts = pd.concat([f for f in (replayed, recorded) if not f.empty], ignore_index=True)
    board = scoreboard(forecasts, record, end) if not forecasts.empty else {"horizons": {}, "systems": []}
    board["made_at"] = datetime.now(UTC).isoformat()
    board["live_days"] = len(live.entries())
    board["replayed_days"] = len(replay.entries())
    board["ledger_problems"] = live.verify()
    board["systems_named"] = {key: record.names.get(key, key) for key in record.columns}
    board["latest"] = newest.isoformat() if newest is not None else None
    board["neighbour_evidence"] = graph_path.exists()
    board["finish"] = score_finish(engagement.backtest(started, record.columns), record)
    logged = attempts.read_log(attempt_log) if attempt_log is not None else pd.DataFrame()
    board["attempts"] = attempts.submission_rates(logged, record.columns) if len(logged) else {}
    board["profiles"] = solvers.profiles(record, w.con.execute(solvers.FACTS_SQL).df(), pd.Timestamp(end))
    group = solvers.resolve(focus or [], record.columns)
    board["focus"] = score_group(forecasts, record, end, group) if group and not forecasts.empty else None
    # Written beside its final name and moved into place, so a reader never sees half a file.
    partial = folder / "scoreboard.json.partial"
    partial.write_text(json.dumps(board, indent=1), encoding="utf-8")
    partial.replace(folder / "scoreboard.json")
    return board
