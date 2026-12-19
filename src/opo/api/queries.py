"""Read queries behind the API. Each takes a database connection and returns plain data."""

from datetime import UTC, datetime
from typing import Any

import duckdb

from opo.predict.outcome import source_record

SORTS = {
    "recent": "last_event_at DESC NULLS LAST, id",
    "active": "pulls DESC, id",
    "title": "title, id",
    "steps": "open_steps DESC, id",
    "likely": "chance DESC NULLS LAST, id",
    "focus": "chance DESC NULLS LAST, id",
    "finish": "chance DESC NULLS LAST, id",
}
NO_FORECASTS = "(SELECT NULL::VARCHAR AS id, NULL::DOUBLE AS chance WHERE FALSE)"
STATES = {
    "open": "n.target_at IS NOT NULL AND n.solved_at IS NULL",
    "solved": "n.solved_at IS NOT NULL",
    "no_target": "n.target_at IS NULL",
}


def _utc(value: Any) -> Any:
    # Times leave the database in the session's zone; the API always answers in UTC.
    return value.astimezone(UTC) if isinstance(value, datetime) and value.tzinfo else value


def _dicts(cur: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, (_utc(v) for v in row), strict=True)) for row in cur.fetchall()]


def status(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
    nodes = _dicts(
        con.execute(
            """
            SELECT kind, count(*) AS total, count(target_at) AS with_target, count(solved_at) AS solved,
                   count(*) FILTER (WHERE target_at IS NOT NULL AND solved_at IS NULL) AS open
            FROM nodes GROUP BY kind ORDER BY kind
            """
        )
    )
    last = con.execute("SELECT max(happened_at) FROM events").fetchall()[0][0]
    return {"sources": meta, "nodes": nodes, "last_event_at": _utc(last)}


def facets(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    return {
        "sources": _dicts(
            con.execute("SELECT source AS name, count(*) AS n FROM problems GROUP BY 1 ORDER BY 2 DESC")
        ),
        "kinds": _dicts(
            con.execute("SELECT kind AS name, count(*) AS n FROM problems GROUP BY 1 ORDER BY 2 DESC")
        ),
        "fields": _dicts(
            con.execute(
                "SELECT f AS name, count(*) AS n FROM problems, unnest(fields) AS t(f) "
                "GROUP BY 1 ORDER BY 2 DESC"
            )
        ),
    }


def list_problems(
    con: duckdb.DuckDBPyConnection,
    q: str | None = None,
    kind: str | None = None,
    source: str | None = None,
    field: str | None = None,
    state: str | None = None,
    sort: str = "recent",
    limit: int = 30,
    offset: int = 0,
    chances: Any = None,
) -> dict[str, Any]:
    """Catalogue problems, filtered and sorted. ``chances`` (id, chance) adds the latest solve forecast."""
    forecast = NO_FORECASTS
    if chances is not None:
        con.register("forecast_now", chances)
        forecast = "forecast_now"
    where, params = ["TRUE"], []
    if q:
        where.append("(p.id ILIKE ? OR p.title ILIKE ? OR p.statement ILIKE ?)")
        params += [f"%{q}%"] * 3
    if kind:
        where.append("p.kind = ?")
        params.append(kind)
    if source:
        where.append("p.source = ?")
        params.append(source)
    if field:
        where.append("list_contains(p.fields, ?)")
        params.append(field)
    if state in STATES:
        where.append(STATES[state])
    clause = " AND ".join(where)
    total = con.execute(
        f"SELECT count(*) FROM problems p JOIN nodes n ON n.id = p.id WHERE {clause}", params
    ).fetchall()[0][0]
    items = _dicts(
        con.execute(
            f"""
            WITH tree AS (
                SELECT root, count(*) AS steps, count(*) FILTER (WHERE solved_at IS NULL) AS open_steps
                FROM nodes WHERE kind = 'step' GROUP BY root
            ),
            activity AS (
                SELECT node, count(*) FILTER (WHERE type = 'pull_opened') AS pulls,
                       max(happened_at) AS last_event_at
                FROM events GROUP BY node
            )
            SELECT p.id, p.title, p.source, p.kind, p.fields, left(p.statement, 280) AS excerpt,
                   n.target_at IS NOT NULL AS has_target, n.solved_at, s.outcome,
                   coalesce(t.steps, 0) AS steps, coalesce(t.open_steps, 0) AS open_steps,
                   coalesce(a.pulls, 0) AS pulls, a.last_event_at, f.chance
            FROM problems p
            JOIN nodes n ON n.id = p.id
            LEFT JOIN {forecast} f ON f.id = p.id
            LEFT JOIN tree t ON t.root = p.id
            LEFT JOIN activity a ON a.node = p.id
            LEFT JOIN (
                SELECT node, any_value(outcome) AS outcome FROM solves GROUP BY node
            ) s ON s.node = p.id
            WHERE {clause}
            ORDER BY {SORTS.get(sort, SORTS["recent"])}
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        )
    )
    return {"total": total, "items": items}


def node(con: duckdb.DuckDBPyConnection, node_id: str) -> dict[str, Any] | None:
    rows = _dicts(
        con.execute(
            """
            SELECT n.*, p.title, p.source, p.kind AS catalogue_kind, p.fields, p.statement, p.ref, p.prize,
                   p.difficulty, p.erdos, st.context, st.module_doc, st.claim_doc, st.credit AS stated_by,
                   h.doc AS role, h.k
            FROM nodes n
            LEFT JOIN problems p ON p.id = n.id
            LEFT JOIN statements st ON st.node = n.id
            LEFT JOIN hypotheses h ON h.id = n.id
            WHERE n.id = ?
            """,
            [node_id],
        )
    )
    if not rows:
        return None
    out = rows[0]
    out["solves"] = _dicts(
        con.execute(
            "SELECT pr, handle, agent, model, polarity, solved_at, outcome FROM solves "
            "WHERE node = ? ORDER BY solved_at",
            [node_id],
        )
    )
    out["reviews"] = _dicts(
        con.execute(
            "SELECT verdict, reviewer, reviewed_on, reason, evidence FROM reviews "
            "WHERE node = ? ORDER BY reviewed_on",
            [node_id],
        )
    )
    out["reductions"] = _dicts(
        con.execute(
            """
            SELECT r.id, r.idx, r.strategy, r.credit, r.n_hypotheses,
                   (SELECT min(merged_at) FROM merges m
                    WHERE m.node = r.id AND m.kind = 'reduction') AS merged_at,
                   (SELECT count(*) FROM nodes s
                    WHERE s.reduction = r.id AND s.solved_at IS NOT NULL) AS n_solved
            FROM reductions r WHERE r.target = ? ORDER BY r.idx
            """,
            [node_id],
        )
    )
    out["pulls"] = _dicts(
        con.execute(
            """
            SELECT number, title, state, author, created_at, merged_at, closed_at, model_family
            FROM pulls WHERE node = ? ORDER BY created_at DESC LIMIT 50
            """,
            [node_id],
        )
    )
    proof = _dicts(
        con.execute("SELECT polarity, credit, lines, tactics FROM proofs WHERE node = ?", [node_id])
    )
    out["proof"] = proof[0] if proof else None
    out["source_record"] = source_record(con, out.get("source")) if out.get("source") else None
    return out


MAX_TREE = 600
TREE_LEVELS = 2


def tree(con: duckdb.DuckDBPyConnection, root: str, under: str | None = None) -> dict[str, Any]:
    """Provable nodes under a root, each with the reduction it belongs to and whether it has fallen.

    Small trees come whole. A large one comes in part: the path from the root down to ``under``, the steps
    beside that path, and a few levels below it. Every node says how many steps lie beneath it, so the
    reader can tell what was left out and ask for it.
    """
    total = con.execute("SELECT count(*) FROM nodes WHERE root = ?", [root]).fetchall()[0][0]
    focus = under or root
    partial = total > MAX_TREE
    where, params = "n.root = ?", [root]
    if partial:
        depth = con.execute("SELECT depth FROM nodes WHERE id = ?", [focus]).fetchall()
        focus_depth = depth[0][0] if depth else 0
        # On the path: the focus is the node itself or lies beneath it. Beside the path: its target is.
        where += """ AND (
            n.id = ? OR starts_with(?, n.id || '.') OR n.target = ? OR starts_with(?, n.target || '.')
            OR (starts_with(n.id, ? || '.') AND n.depth <= ?)
        )"""
        params += [focus, focus, focus, focus, focus, focus_depth + TREE_LEVELS]
    nodes = _dicts(
        con.execute(
            f"""
            SELECT n.id, n.kind, n.target, n.reduction, n.depth, n.claim, n.created_at, n.solved_at,
                   h.doc AS role, h.k,
                   (SELECT count(*) FROM nodes d
                    WHERE d.root = n.root AND starts_with(d.id, n.id || '.')) AS below,
                   (SELECT count(*) FROM nodes d
                    WHERE d.root = n.root AND starts_with(d.id, n.id || '.')
                      AND d.solved_at IS NULL) AS open_below
            FROM nodes n LEFT JOIN hypotheses h ON h.id = n.id
            WHERE {where}
            ORDER BY n.depth, n.id
            """,
            params,
        )
    )
    return {"root": root, "total": total, "partial": partial, "focus": focus, "nodes": nodes}


def events(con: duckdb.DuckDBPyConnection, node_id: str, limit: int = 200) -> list[dict[str, Any]]:
    return _dicts(
        con.execute(
            "SELECT happened_at, type, pr, detail FROM events WHERE node = ? "
            "ORDER BY happened_at DESC, type LIMIT ?",
            [node_id, limit],
        )
    )


def brief(con: duckdb.DuckDBPyConnection, ids: list[str]) -> dict[str, dict[str, Any]]:
    """A few facts about each of some nodes, for lists of search results and similar claims."""
    if not ids:
        return {}
    marks = ", ".join("?" for _ in ids)
    rows = _dicts(
        con.execute(
            f"""
            SELECT n.id, n.kind, n.root, n.target_at, n.solved_at, p.title, p.source, h.doc AS role,
                   (SELECT any_value(outcome) FROM solves s WHERE s.node = n.id) AS outcome
            FROM nodes n
            LEFT JOIN problems p ON p.id = n.root
            LEFT JOIN hypotheses h ON h.id = n.id
            WHERE n.id IN ({marks})
            """,
            ids,
        )
    )
    return {r["id"]: r for r in rows}


TRIAGE_SORTS = {
    "likely": "chance DESC NULLS LAST, id",
    "unlikely": "chance ASC NULLS LAST, id",
    "oldest": "target_at ASC NULLS LAST, id",
}


def triage(
    con: duckdb.DuckDBPyConnection,
    chances: Any = None,
    closes: str = "any",
    sort: str = "likely",
    limit: int = 30,
    offset: int = 0,
) -> dict[str, Any]:
    """Open steps that are the last unproved hypothesis of their reduction.

    Proving such a step completes the reduction, which settles the node the reduction was for. With
    ``closes="problem"`` only steps whose reduction is of a catalogue problem itself are listed.
    """
    forecast = NO_FORECASTS
    if chances is not None:
        con.register("forecast_now", chances)
        forecast = "forecast_now"
    where = "TRUE" if closes != "problem" else "t.kind = 'problem'"
    base = f"""
        WITH last AS (
            SELECT reduction FROM nodes WHERE kind = 'step'
            GROUP BY reduction
            HAVING count(*) FILTER (WHERE solved_at IS NULL) = 1
        )
        SELECT s.id, s.kind, s.root, s.target, s.target_at, s.solved_at, p.title, p.source, h.doc AS role,
               t.kind = 'problem' AS closes_problem,
               (SELECT count(*) FROM nodes x WHERE x.reduction = s.reduction) AS hypotheses,
               f.chance
        FROM nodes s
        JOIN last ON last.reduction = s.reduction
        JOIN nodes t ON t.id = s.target
        LEFT JOIN problems p ON p.id = s.root
        LEFT JOIN hypotheses h ON h.id = s.id
        LEFT JOIN {forecast} f ON f.id = s.id
        WHERE s.kind = 'step' AND s.solved_at IS NULL AND s.target_at IS NOT NULL
              AND t.solved_at IS NULL AND {where}
    """
    total = con.execute(f"SELECT count(*) FROM ({base})").fetchall()[0][0]
    order = TRIAGE_SORTS.get(sort, TRIAGE_SORTS["likely"])
    items = _dicts(con.execute(f"{base} ORDER BY {order} LIMIT ? OFFSET ?", [limit, offset]))
    return {"total": total, "items": items}


def lemmas(
    con: duckdb.DuckDBPyConnection, proved: list[tuple[str, float]], limit: int = 15
) -> list[dict[str, Any]]:
    """Library lemmas cited by the accepted proofs of some nodes, most supported first.

    ``proved`` pairs each node with its similarity to the node being asked about; a lemma's weight is the
    summed similarity of the proofs that cite it.
    """
    if not proved:
        return []
    weight = dict(proved)
    marks = ", ".join("?" for _ in weight)
    rows = con.execute(f"SELECT node, name FROM proof_uses WHERE node IN ({marks})", list(weight)).fetchall()
    score: dict[str, float] = {}
    count: dict[str, int] = {}
    for node, name in rows:
        score[name] = score.get(name, 0.0) + weight[node]
        count[name] = count.get(name, 0) + 1
    best = sorted(score, key=lambda name: (-score[name], name))[:limit]
    return [{"name": name, "proofs": count[name], "of": len(weight)} for name in best]
