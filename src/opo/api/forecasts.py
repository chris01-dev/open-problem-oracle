"""Recorded forecasts and their track record, as the API serves them.

Nothing is computed here: the numbers are read from the ledger and the scoreboard that `opo forecast`
wrote, and reloaded when those files change.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from opo.predict.ledger import HORIZONS, SHARE, Ledger
from opo.predict.neighbours import Graph

GRAPH = "neighbours.npz"

SYSTEMS_SHOWN = 5


class ForecastStore:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._frame: pd.DataFrame | None = None
        self._meta: dict[str, Any] = {}
        self._board: dict[str, Any] | None = None
        self._stamp: tuple[float, float] | None = None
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

    def chances(self, focus: bool = False) -> pd.DataFrame | None:
        """Node id and seven-day chance of everything forecast in the latest run.

        With ``focus`` the chance is that of one of the focus systems delivering the proof.
        """
        self._refresh()
        if self._frame is None:
            return None
        column = f"p_{HORIZONS[-1]}d"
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
        longest = horizons[-1]["chance"] if horizons else 0.0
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
        hours = row.get("hours_open")
        return {
            **self._meta,
            "node": node_id,
            "hours_open": None if hours is None or pd.isna(hours) else float(hours),
            "horizons": horizons,
            "systems": systems[:SYSTEMS_SHOWN],
            "focus": focus,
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
