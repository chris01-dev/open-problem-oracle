"""How complete and how consistent the warehouse is.

The report counts what each source delivered, how much of the timeline rests on each kind of evidence, and
where the data contradicts itself. A handful of ratios are held to limits; the build is not to be trusted
for training or evaluation while any of them fails.
"""

from typing import Any

from opo.store.warehouse import FOLDER_KIND, Warehouse

# name -> (query giving a ratio between 0 and 1, the largest acceptable value, what it means)
CHECKS: dict[str, tuple[str, float, str]] = {
    "statements_without_claim": (
        "SELECT count(*) FILTER (WHERE claim IS NULL OR claim = '') / greatest(count(*), 1) FROM statements",
        0.01,
        "statement files from which no main claim could be read",
    ),
    "reductions_without_hypotheses": (
        "SELECT count(*) FILTER (WHERE n_hypotheses = 0) / greatest(count(*), 1) FROM reductions",
        0.01,
        "reduction files with no hypothesis",
    ),
    "steps_without_start": (
        """SELECT count(*) FILTER (WHERE created_at IS NULL) / greatest(count(*), 1)
           FROM nodes WHERE kind = 'step'""",
        0.02,
        "steps whose reduction could not be dated",
    ),
    "site_statements_without_date": (
        """SELECT count(*) FILTER (WHERE n.target_at IS NULL) / greatest(count(*), 1)
           FROM statements s JOIN nodes n ON n.id = s.node""",
        0.01,
        "problems formalised on the site whose statement could not be dated",
    ),
    "dated_by_first_evidence": (
        """SELECT count(*) FILTER (WHERE target_basis = 'first evidence') / greatest(count(*), 1)
           FROM nodes WHERE target_at IS NOT NULL""",
        0.05,
        "nodes whose start is only an upper bound (the first sign that they existed)",
    ),
    "solved_before_target": (
        """SELECT count(*) FILTER (WHERE solved_at < target_at - INTERVAL 5 MINUTE) / greatest(count(*), 1)
           FROM nodes WHERE solved_at IS NOT NULL AND target_at IS NOT NULL""",
        0.005,
        "nodes recorded as solved before they could be worked on",
    ),
    "solved_without_target_date": (
        """SELECT count(*) FILTER (WHERE target_at IS NULL) / greatest(count(*), 1)
           FROM nodes WHERE solved_at IS NOT NULL""",
        0.02,
        "solved nodes with no known start, which cannot be used as training rows",
    ),
    "credits_for_unknown_nodes": (
        """SELECT count(*) FILTER (WHERE NOT EXISTS (SELECT 1 FROM nodes n WHERE n.id = s.node))
                  / greatest(count(*), 1) FROM solves s""",
        0.05,
        "credited results whose node is not in the warehouse",
    ),
    "merged_pulls_without_commit": (
        """SELECT count(*) FILTER (WHERE NOT EXISTS (SELECT 1 FROM commits c WHERE c.pr = p.number))
                  / greatest(count(*), 1) FROM pulls p WHERE merged_at IS NOT NULL""",
        0.12,
        "merged pull requests with no mainline commit carrying their number",
    ),
}


def _rows(w: Warehouse, sql: str) -> list[tuple]:
    return w.con.execute(sql).fetchall()


def report(w: Warehouse) -> dict[str, Any]:
    kind = FOLDER_KIND.format(col="f.folder")
    out: dict[str, Any] = {
        "sources": {
            k: w.meta(k)
            for k in (
                "site_snapshot",
                "reviews_snapshot",
                "library_snapshot",
                "content_time",
                "content_commit",
            )
        },
        "tables": {
            t: w.count(t)
            for t in (
                "problems",
                "solves",
                "reviews",
                "pulls",
                "commits",
                "mentions",
                "files",
                "statements",
                "reductions",
                "hypotheses",
                "proofs",
                "library",
                "catalogue_span",
                "file_dates",
                "merges",
                "nodes",
                "events",
                "proof_uses",
            )
        },  # fmt: skip
    }
    out["nodes"] = {
        k: {"total": n, "with_start": c, "with_target": t, "solved": s}
        for k, n, c, t, s in _rows(
            w,
            "SELECT kind, count(*), count(created_at), count(target_at), count(solved_at) "
            "FROM nodes GROUP BY 1",
        )
    }
    out["target_basis"] = dict(
        _rows(w, "SELECT coalesce(target_basis, 'none'), count(*) FROM nodes GROUP BY 1")
    )
    out["merge_basis"] = {
        f"{k}/{b}": n
        for k, b, n in _rows(w, "SELECT kind, basis, count(*) FROM merges GROUP BY 1, 2 ORDER BY 1, 3 DESC")
    }
    out["files"] = {
        folder: {"files": n, "dated": d}
        for folder, n, d in _rows(
            w,
            f"""
            SELECT f.folder, count(*),
                   count(*) FILTER (WHERE EXISTS (
                       SELECT 1 FROM merges m WHERE m.node = f.node AND m.kind = {kind}))
            FROM files f GROUP BY 1 ORDER BY 1
            """,
        )
    }
    out["pulls"] = {
        "total": w.count("pulls"),
        "with_node": _rows(w, "SELECT count(node) FROM pulls")[0][0],
        "merged": _rows(w, "SELECT count(merged_at) FROM pulls")[0][0],
        "node_from": dict(_rows(w, "SELECT coalesce(node_source, 'none'), count(*) FROM pulls GROUP BY 1")),
    }
    out["outcomes"] = dict(_rows(w, "SELECT coalesce(outcome, 'none'), count(*) FROM solves GROUP BY 1"))
    out["events"] = dict(_rows(w, "SELECT type, count(*) FROM events GROUP BY 1 ORDER BY 2 DESC"))
    span = _rows(w, "SELECT min(happened_at), max(happened_at) FROM events")[0]
    out["timeline"] = {"first": str(span[0]), "last": str(span[1])}

    checks = {}
    for name, (sql, limit, meaning) in CHECKS.items():
        value = float(_rows(w, sql)[0][0] or 0.0)
        checks[name] = {"value": round(value, 5), "limit": limit, "ok": value <= limit, "meaning": meaning}
    out["checks"] = checks
    out["ok"] = all(c["ok"] for c in checks.values())
    return out
