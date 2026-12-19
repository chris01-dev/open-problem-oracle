"""The world as it was known at one moment.

Everything downstream that learns from the past (retrieval features, training rows, evaluation) reads the
warehouse through this module and never through the raw tables, so that nothing recorded after the chosen
moment can leak into what is computed for it. A fact is visible at time ``t`` only if the time it became
true is at or before ``t``; facts whose time could not be established are never visible in the past.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

from opo.store.warehouse import Warehouse

_MACROS = """
CREATE OR REPLACE MACRO events_asof(t) AS TABLE
    SELECT * FROM events WHERE happened_at <= t;

CREATE OR REPLACE MACRO reductions_asof(t) AS TABLE
    SELECT r.id, r.target, r.root, r.idx, r.n_hypotheses, m.merged_at,
           (SELECT count(*) FROM nodes s WHERE s.reduction = r.id AND s.solved_at <= t) AS n_solved
    FROM reductions r
    JOIN (SELECT node, min(merged_at) AS merged_at FROM merges WHERE kind = 'reduction' GROUP BY node) m
      ON m.node = r.id
    WHERE m.merged_at <= t;

CREATE OR REPLACE MACRO nodes_asof(t) AS TABLE
    WITH activity AS (
        SELECT node,
               count(*) FILTER (WHERE type = 'pull_opened') AS pulls_opened,
               count(*) FILTER (WHERE type = 'pull_closed') AS pulls_closed_unmerged,
               count(*) FILTER (WHERE type = 'reduced') AS reductions,
               count(*) FILTER (
                   WHERE type = 'pull_opened' AND happened_at > t - INTERVAL 24 HOUR
               ) AS pulls_last_day,
               max(happened_at) AS last_event_at
        FROM events WHERE happened_at <= t GROUP BY node
    ),
    still_open AS (
        SELECT node, count(*) AS open_pulls FROM pulls
        WHERE node IS NOT NULL AND created_at <= t AND (closed_at IS NULL OR closed_at > t)
        GROUP BY node
    )
    SELECT n.id, n.kind, n.root, n.reduction, n.target, n.depth, n.claim,
           n.created_at, n.target_at,
           n.target_at IS NOT NULL AND n.target_at <= t AS has_target,
           n.solved_at IS NOT NULL AND n.solved_at <= t AS solved,
           CASE WHEN n.solved_at <= t THEN n.solved_at END AS solved_at,
           CASE WHEN n.target_at <= t
                THEN date_diff('minute', n.target_at, t) / 60.0 END AS hours_with_target,
           coalesce(a.pulls_opened, 0) AS pulls_opened,
           coalesce(a.pulls_closed_unmerged, 0) AS pulls_closed_unmerged,
           coalesce(a.pulls_last_day, 0) AS pulls_last_day,
           coalesce(a.reductions, 0) AS reductions,
           coalesce(o.open_pulls, 0) AS open_pulls,
           a.last_event_at
    FROM nodes n
    LEFT JOIN activity a ON a.node = n.id
    LEFT JOIN still_open o ON o.node = n.id
    WHERE coalesce(n.created_at, n.target_at) <= t;

CREATE OR REPLACE MACRO outcomes_after(t, horizon) AS TABLE
    SELECT id,
           solved_at IS NOT NULL AND solved_at > t AND solved_at <= t + horizon AS solved_within,
           CASE WHEN solved_at > t THEN date_diff('minute', t, solved_at) / 60.0 END AS hours_to_solve
    FROM nodes
    WHERE target_at <= t AND (solved_at IS NULL OR solved_at > t);
"""


def install(w: Warehouse) -> None:
    """Define the views. A read-only connection gets them for its own lifetime only."""
    text = _MACROS
    if getattr(w, "read_only", False):
        text = text.replace("CREATE OR REPLACE MACRO", "CREATE OR REPLACE TEMP MACRO")
    w.con.execute(text)


def _stamp(t: datetime | str) -> str:
    if isinstance(t, str):
        t = datetime.fromisoformat(t.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=UTC)
    return t.astimezone(UTC).isoformat()


class AsOf:
    def __init__(self, w: Warehouse, t: datetime | str) -> None:
        self.w = w
        self.t = _stamp(t)
        install(w)

    def _query(self, sql: str, *params: Any):
        return self.w.con.execute(sql, [self.t, *params])

    def nodes(self, where: str = "TRUE"):
        """Every node that existed, with its state and the activity seen so far."""
        return self._query(f"SELECT * FROM nodes_asof(?::TIMESTAMPTZ) WHERE {where}")

    def open_targets(self):
        """Nodes that could be worked on: they have a formal target and are not solved."""
        return self.nodes("has_target AND NOT solved")

    def events(self, node: str | None = None):
        if node is None:
            return self._query("SELECT * FROM events_asof(?::TIMESTAMPTZ) ORDER BY happened_at")
        return self._query(
            "SELECT * FROM events_asof(?::TIMESTAMPTZ) WHERE node = ? ORDER BY happened_at, type", node
        )

    def reductions(self, target: str | None = None):
        if target is None:
            return self._query("SELECT * FROM reductions_asof(?::TIMESTAMPTZ)")
        return self._query(
            "SELECT * FROM reductions_asof(?::TIMESTAMPTZ) WHERE target = ? ORDER BY idx", target
        )

    def outcomes(self, horizon: timedelta):
        """What happened next to each node that was open: the training label for this moment.

        This is the one place that looks past ``t``; it must only ever be joined onto features as a label.
        """
        return self._query(
            "SELECT * FROM outcomes_after(?::TIMESTAMPTZ, to_seconds(?))", int(horizon.total_seconds())
        )

    def counts(self) -> dict[str, int]:
        row = self._query(
            """
            SELECT count(*), count(*) FILTER (WHERE has_target), count(*) FILTER (WHERE solved),
                   count(*) FILTER (WHERE has_target AND NOT solved), count(*) FILTER (WHERE kind = 'step')
            FROM nodes_asof(?::TIMESTAMPTZ)
            """
        ).fetchall()[0]
        return dict(zip(("nodes", "with_target", "solved", "open_targets", "steps"), row, strict=True))
