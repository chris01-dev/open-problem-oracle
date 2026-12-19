"""Training rows for "will this node be solved?", built so that no row knows its own future.

A row is one node at one moment (a landmark): the node had a formal target and was unsolved then. Its
features are read through the point-in-time views as of that moment. Its labels say whether an accepted
proof arrived within each horizon after it, and a label is left empty when the record does not yet reach
that far, so an unfinished horizon is never mistaken for a failure.

Catalogue fields are a special risk: the catalogue is a snapshot of today, and some of its fields are
rewritten after a problem is solved and reviewed. Its ``kind`` turns to "known" once a review says so, and
its forum-post count keeps growing after a solve. Only fields fixed when the problem was listed are read
here: the source, the field of mathematics, the statement, the prize, the links to other collections, and
the category it was listed under (an open research problem, a result already in the literature, a textbook
result). The category was checked against a copy of the catalogue from three weeks earlier: among 3,910
problems in both it differed for one, while ``kind`` had changed for 333 as reviews came in.
"""

from datetime import UTC, datetime, timedelta

import pandas as pd

from opo.store import asof
from opo.store.warehouse import Warehouse

HORIZONS = {
    "1d": timedelta(days=1),
    "3d": timedelta(days=3),
    "7d": timedelta(days=7),
    "14d": timedelta(days=14),
}
SYMBOLS = {
    "forall": "∀",
    "exists": "∃",
    "iff": "↔",
    "implies": "→",
    "real": "ℝ",
    "nat": "ℕ",
    "sum": "∑",
    "not": "¬",
}

_SYMBOL_SQL = ",\n".join(
    f"           (len(o.claim) - len(replace(o.claim, '{s}', ''))) AS n_{name}" for name, s in SYMBOLS.items()
)

_FEATURES = f"""
WITH base AS MATERIALIZED (SELECT * FROM nodes_asof($t::TIMESTAMPTZ)),
open AS (SELECT * FROM base WHERE has_target AND NOT solved),
tree AS (
    SELECT root,
           count(*) FILTER (WHERE kind = 'step') AS root_steps,
           count(*) FILTER (WHERE kind = 'step' AND solved) AS root_steps_solved,
           coalesce(bool_or(kind = 'problem' AND solved), FALSE) AS root_solved,
           sum(pulls_opened) AS root_pulls
    FROM base GROUP BY root
),
siblings AS (
    SELECT reduction, count(*) AS siblings, count(*) FILTER (WHERE solved) AS siblings_solved
    FROM base WHERE kind = 'step' GROUP BY reduction
),
children AS (
    SELECT target, count(DISTINCT reduction) AS own_reductions, count(*) AS own_steps,
           count(*) FILTER (WHERE solved) AS own_steps_solved
    FROM base WHERE kind = 'step' GROUP BY target
),
per_reduction AS (
    SELECT target, reduction,
           count(*) FILTER (WHERE NOT solved) AS left_open,
           coalesce(sum(open_pulls) FILTER (WHERE NOT solved), 0) AS pulls_on_left
    FROM base WHERE kind = 'step' GROUP BY target, reduction
),
closing AS (
    SELECT target, min(left_open) AS min_left,
           count(*) FILTER (WHERE left_open = 1) AS reductions_one_left,
           coalesce(max(pulls_on_left) FILTER (WHERE left_open = 1), 0) AS pulls_on_last_step
    FROM per_reduction GROUP BY target
),
source AS (
    SELECT p.source,
           count(*) FILTER (WHERE b.has_target) AS source_targets,
           count(*) FILTER (WHERE b.solved) AS source_solved,
           count(*) FILTER (
               WHERE b.solved AND b.solved_at > $t::TIMESTAMPTZ - INTERVAL 72 HOUR
           ) AS source_recent
    FROM base b JOIN problems p ON p.id = b.root GROUP BY p.source
),
recent AS (
    SELECT count(*) FILTER (
               WHERE solved AND solved_at > $t::TIMESTAMPTZ - INTERVAL 24 HOUR
           ) AS solved_last_day,
           count(*) FILTER (WHERE has_target AND NOT solved) AS open_now
    FROM base
)
SELECT o.id, o.kind, o.root, o.depth,
       o.hours_with_target, o.pulls_opened, o.pulls_closed_unmerged, o.pulls_last_day, o.open_pulls,
       o.reductions,
       date_diff('minute', o.last_event_at, $t::TIMESTAMPTZ) / 60.0 AS hours_since_event,
       p.source, p.fields[1] AS field, p.category AS listed_as,
       p.prize IS NOT NULL AS has_prize, p.erdos IS NOT NULL AS is_erdos, p.formalized_here,
       len(o.claim) AS claim_len, len(p.statement) AS informal_len,
{_SYMBOL_SQL},
       t.root_steps, t.root_steps_solved, t.root_solved, t.root_pulls,
       coalesce(s.siblings, 0) AS siblings, coalesce(s.siblings_solved, 0) AS siblings_solved,
       coalesce(g.solved, FALSE) AS target_solved,
       coalesce(c.own_reductions, 0) AS own_reductions, coalesce(c.own_steps, 0) AS own_steps,
       coalesce(c.own_steps_solved, 0) AS own_steps_solved,
       cl.min_left, coalesce(cl.reductions_one_left, 0) AS reductions_one_left,
       coalesce(cl.pulls_on_last_step, 0) AS pulls_on_last_step,
       src.source_solved / greatest(src.source_targets, 1) AS source_solved_rate,
       src.source_recent / greatest(src.source_targets - src.source_solved, 1) AS source_recent_rate,
       r.solved_last_day / greatest(r.open_now, 1) AS global_recent_rate
FROM open o
JOIN problems p ON p.id = o.root
JOIN tree t ON t.root = o.root
LEFT JOIN siblings s ON s.reduction = o.reduction
LEFT JOIN base g ON g.id = o.target
LEFT JOIN children c ON c.target = o.id
LEFT JOIN closing cl ON cl.target = o.id
LEFT JOIN source src ON src.source IS NOT DISTINCT FROM p.source
CROSS JOIN recent r
"""

CATEGORICAL = ["kind", "source", "field", "listed_as"]
IDENTITY = ["id", "root", "landmark"]


def data_end(w: Warehouse) -> datetime:
    """The last moment the record covers: nothing after it is known."""
    stamp = w.meta("content_time") or w.meta("site_snapshot")
    if stamp:
        return datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).astimezone(UTC)
    return w.con.execute("SELECT max(happened_at) FROM events").fetchall()[0][0].astimezone(UTC)


def rows_at(w: Warehouse, t: datetime, end: datetime | None = None) -> pd.DataFrame:
    """Open nodes at ``t`` with their features and whichever labels the record already settles."""
    asof.install(w)
    end = end or data_end(w)
    stamp = t.astimezone(UTC).isoformat()
    frame = w.con.execute(_FEATURES, {"t": stamp}).df()
    frame["landmark"] = pd.Timestamp(t).tz_convert("UTC")
    for name, horizon in HORIZONS.items():
        column = f"solved_{name}"
        if t + horizon > end:
            frame[column] = pd.NA
            continue
        out = w.con.execute(
            "SELECT id, solved_within FROM outcomes_after($t::TIMESTAMPTZ, to_seconds($h))",
            {"t": stamp, "h": int(horizon.total_seconds())},
        ).df()
        frame = frame.merge(out.rename(columns={"solved_within": column}), on="id", how="left")
    for column in CATEGORICAL:
        frame[column] = frame[column].astype("category")
    return frame


def landmarks(start: datetime, end: datetime, step: timedelta = timedelta(days=1)) -> list[datetime]:
    out, t = [], start
    while t <= end:
        out.append(t)
        t += step
    return out


def build(w: Warehouse, times: list[datetime]) -> pd.DataFrame:
    end = data_end(w)
    frames = [rows_at(w, t, end) for t in times]
    frame = pd.concat(frames, ignore_index=True)
    for column in CATEGORICAL:
        frame[column] = frame[column].astype("category")
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Columns the solve model may read: not identity, not outcomes, not the per-system columns."""
    return [c for c in frame.columns if c not in IDENTITY and not c.startswith(("solved_", "system_"))]
