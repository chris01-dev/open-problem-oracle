"""Recorded forecasts and their track record, as the API serves them.

Nothing is computed here: the numbers are read from the ledger and the scoreboard that `opo forecast`
wrote, and reloaded when those files change.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from opo.predict.attempts import rate_for
from opo.predict.ledger import FINISH, HEADLINE, HORIZONS, SHARE, Ledger
from opo.predict.neighbours import Graph

GRAPH = "neighbours.npz"

SYSTEMS_SHOWN = 5


class ForecastStore:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._frame: pd.DataFrame | None = None
        self._meta: dict[str, Any] = {}
        self._board: dict[str, Any] | None = None
        self._stamp: tuple[float, ...] | None = None
        self._graph: Graph | None = None
        self._graph_stamp = 0.0
        self._position: dict[str, int] = {}

    def _mtime(self, path: Path) -> float:
        return path.stat().st_mtime if path.exists() else 0.0

    def _refresh(self) -> None:
        stamp = (
            max(
                self._mtime(self.folder / "live" / "chain.jsonl"),
                self._mtime(self.folder / "replay" / "chain.jsonl"),
            ),
            self._mtime(self.folder / "scoreboard.json"),
            self._mtime(self.folder / "finish.parquet"),
        )
        if stamp == self._stamp:
            return
        frame, meta = None, {}
        for name in ("live", "replay"):
            ledger = Ledger(self.folder / name)
            try:
                entries = ledger.entries()
                if entries:
                    frame = ledger.latest().set_index("id")
                    last = entries[-1]
                    meta = {"landmark": last.landmark, "made_at": last.made_at, "live": name == "live"}
                    break
            except (OSError, ValueError):
                # A run is rewriting this ledger right now; keep what was loaded before and look again.
                return
        beside = self.folder / "finish.parquet"
        if frame is not None and beside.exists():
            try:
                extra = pd.read_parquet(beside)
            except (OSError, ValueError):
                return
            # Only for the day the forecasts are for, and only what the ledger entry does not carry.
            if not extra.empty and str(pd.Timestamp(extra["landmark"].iloc[0])) == str(
                pd.Timestamp(meta["landmark"])
            ):
                extra = extra.drop(columns=["landmark"]).set_index("id")
                frame = frame.join(extra[[c for c in extra.columns if c not in frame.columns]])
        board = self.folder / "scoreboard.json"
        loaded = None
        if board.exists():
            try:
                loaded = json.loads(board.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
        self._stamp, self._frame, self._meta, self._board = stamp, frame, meta, loaded

    def board(self) -> dict[str, Any] | None:
        self._refresh()
        return self._board

    def focus_columns(self) -> list[str]:
        """Share columns of the focus systems, as the latest scoreboard resolved their names."""
        self._refresh()
        group = ((self._board or {}).get("focus") or {}).get("systems") or []
        if self._frame is None:
            return []
        return [f"{SHARE}{g}" for g in group if f"{SHARE}{g}" in self._frame.columns]

    def finish_chances(self) -> pd.DataFrame | None:
        """Node id and the best chance, among the focus systems, of finishing the problem if taken on.

        With no focus systems set, the best among all systems.
        """
        self._refresh()
        if self._frame is None:
            return None
        group = ((self._board or {}).get("focus") or {}).get("systems") or []
        columns = [f"{FINISH}{g}" for g in group if f"{FINISH}{g}" in self._frame.columns]
        columns = columns or [c for c in self._frame.columns if c.startswith(FINISH)]
        if not columns:
            return None
        table = self._frame[columns]
        rates = (self._board or {}).get("attempts") or {}
        if rates:
            # With an attempt log the chance is that of solving it if attempted, not only if submitted.
            table = table * [rate_for(rates, c[len(FINISH) :]) for c in columns]
        return table.max(axis=1).rename("chance").dropna().reset_index()

    def chances(self, focus: bool = False) -> pd.DataFrame | None:
        """Node id and seven-day chance of everything forecast in the latest run.

        With ``focus`` the chance is that of one of the focus systems delivering the proof.
        """
        self._refresh()
        if self._frame is None:
            return None
        column = f"p_{HEADLINE}d"
        out = self._frame[[column]].rename(columns={column: "chance"})
        columns = self.focus_columns() if focus else []
        if columns:
            out = out.assign(chance=out["chance"] * self._frame[columns].fillna(0).sum(axis=1))
        return out.reset_index()

    def _track(self, horizon: int, chance: float) -> dict[str, Any] | None:
        row = ((self._board or {}).get("horizons") or {}).get(str(horizon))
        if not row:
            return None
        for b in row["bins"]:
            if b["low"] <= chance < b["high"] or (b["high"] == 1.0 and chance == 1.0):
                return {k: b[k] for k in ("low", "high", "n", "solved")}
        return None

    def node(self, node_id: str) -> dict[str, Any] | None:
        self._refresh()
        if self._frame is None or node_id not in self._frame.index:
            return None
        row = self._frame.loc[node_id]
        horizons = []
        for h in HORIZONS:
            if f"p_{h}d" in row:
                chance = float(row[f"p_{h}d"])
                horizons.append({"days": h, "chance": chance, "track": self._track(h, chance)})
        names = (self._board or {}).get("systems_named") or {}
        longest = next((h["chance"] for h in horizons if h["days"] == HEADLINE), 0.0)
        systems = [
            {
                "system": column[len(SHARE) :],
                "name": names.get(column[len(SHARE) :], column[len(SHARE) :]),
                "share": float(row[column]),
                "chance": float(row[column]) * longest,
            }
            for column in self._frame.columns
            if column.startswith(SHARE) and float(row[column]) > 0
        ]
        systems.sort(key=lambda s: -s["share"])
        focus = None
        columns = self.focus_columns()
        if columns:
            share = float(sum(float(row[c]) for c in columns if not pd.isna(row[c])))
            focus = {
                "names": ((self._board or {}).get("focus") or {}).get("names") or [],
                "share": share,
                "horizons": [{"days": h["days"], "chance": h["chance"] * share} for h in horizons],
            }
        group = set(((self._board or {}).get("focus") or {}).get("systems") or [])
        finish = [
            {
                "system": column[len(FINISH) :],
                "name": names.get(column[len(FINISH) :], column[len(FINISH) :]),
                "chance": float(row[column]),
                "focus": column[len(FINISH) :] in group,
            }
            for column in self._frame.columns
            if column.startswith(FINISH) and not pd.isna(row[column])
        ]
        rates = (self._board or {}).get("attempts") or {}
        for entry in finish:
            rate = rate_for(rates, entry["system"])
            entry["if_attempted"] = None if rate is None else entry["chance"] * rate
            entry["own_log"] = entry["system"] in rates.get("systems", {})
        finish.sort(key=lambda f: (not f["focus"], -f["chance"]))
        hours = row.get("hours_open")
        return {
            **self._meta,
            "node": node_id,
            "hours_open": None if hours is None or pd.isna(hours) else float(hours),
            "horizons": horizons,
            "systems": systems[:SYSTEMS_SHOWN],
            "focus": focus,
            "finish": finish,
            "attempt_log": rates.get("all"),
        }

    def similar(self, node_id: str, limit: int = 8) -> list[dict[str, Any]] | None:
        """The claims most like this node's claim, nearest first; nothing if the graph was never built."""
        path = self.folder / GRAPH
        stamp = self._mtime(path)
        if stamp == 0.0:
            return None
        if stamp != self._graph_stamp:
            self._graph, self._graph_stamp = Graph.load(path), stamp
            self._position = {str(n): i for i, n in enumerate(self._graph.nodes)}
        at = self._position.get(node_id)
        if at is None or self._graph is None:
            return []
        near, sim = self._graph.index[at][:limit], self._graph.similarity[at][:limit]
        return [
            {"id": str(self._graph.nodes[j]), "similarity": float(s)} for j, s in zip(near, sim, strict=True)
        ]
