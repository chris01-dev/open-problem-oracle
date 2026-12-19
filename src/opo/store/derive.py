"""Turn the raw tables into dated facts: what was merged when, when each node appeared and when it fell.

The source repository's history cannot be read file by file at a workable cost, so the file behind each
mainline commit is worked out from weaker signals. Where the node comes from, strongest first:

    path    the commit lists file paths (batch and site commits)
    pull    the title of the merged pull request, which names the file ("pull merged" when no mainline
            commit carries the pull request's number and its own merge time is used)
    commit  the commit subject, for commits whose pull request is unknown

and what kind of file it was:

    a path gives the folder; an id ending in ``.R<n>`` is a reduction; a step id is a proof;
    for a problem formalised on the site, the first merge is its statement and later ones are proofs,
    whatever the commit was labelled (early merges were all labelled "proof").

A node can also fall without a proof file of its own, when every hypothesis of one of its reductions is
proved. The credit record gives that moment, so ``nodes.solved_at`` comes from it and not from merges.

Every derived row keeps the basis it rests on, so the quality report can say how much of the timeline is
certain and tests can check the reconstruction against a known past state.
"""

import logging
from collections import defaultdict
from typing import Any

from opo.parse.commits import hint_of
from opo.parse.ids import parse as parse_id
from opo.parse.ids import root_of
from opo.store.warehouse import FOLDER_KIND, Warehouse

log = logging.getLogger(__name__)


def derive(w: Warehouse) -> dict[str, int]:
    roots = w.roots()
    merges = _merges(w, roots)
    w.insert("merges", merges, replace=True)
    _merges_from_lookups(w)
    _proof_uses(w)
    nodes = _nodes(w, roots)
    w.insert("nodes", nodes, replace=True)
    _events(w)
    return {
        "merges": w.count("merges"),
        "nodes": len(nodes),
        "events": w.count("events"),
        "proof_uses": w.count("proof_uses"),
    }


def _merges(w: Warehouse, roots: set[str]) -> list[dict[str, Any]]:
    con = w.con
    has_statement = {
        r[0] for r in con.execute("SELECT node FROM files WHERE folder = 'statements'").fetchall()
    }
    reductions_of: dict[str, list[str]] = defaultdict(list)
    for rid, target in con.execute("SELECT id, target FROM reductions ORDER BY target, idx").fetchall():
        reductions_of[target].append(rid)
    pull_node = dict(con.execute("SELECT number, node FROM pulls WHERE node IS NOT NULL").fetchall())
    pull_hint = dict(con.execute("SELECT number, hint FROM pulls WHERE hint IS NOT NULL").fetchall())
    credited_by_pr: dict[int, list[str]] = defaultdict(list)
    credited: set[tuple[str, int]] = set()
    for n, pr in con.execute("SELECT node, pr FROM solves WHERE pr IS NOT NULL").fetchall():
        credited_by_pr[pr].append(n)
        credited.add((n, pr))

    mentions: dict[str, list[tuple[str, str | None, bool]]] = defaultdict(list)
    for sha, node, hint, exact in con.execute("SELECT sha, node, hint, exact FROM mentions").fetchall():
        mentions[sha].append((node, hint, exact))

    out: list[dict[str, Any]] = []
    stated: set[str] = set()
    dated_reductions: set[str] = set()
    pending: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def add(sha, at, pr, node, kind, basis):
        out.append({"sha": sha, "merged_at": at, "pr": pr, "node": node, "kind": kind, "basis": basis})
        if kind == "statement":
            stated.add(node)
        if kind == "reduction":
            dated_reductions.add(node)

    def classify(sha, at, pr, node, hint, basis):
        kind_of_id = parse_id(node, roots).kind
        if kind_of_id == "reduction":
            add(sha, at, pr, node, "reduction", basis)
        elif hint == "reduction":
            # "Reduce X ..." names the node being split; which R<n> it became is settled below.
            pending[node].append({"sha": sha, "merged_at": at, "pr": pr})
        elif hint == "shorter":
            add(sha, at, pr, node, "shorter", basis)
        elif kind_of_id == "step" or (node, pr) in credited:
            # A pull request that names a node and is credited with settling it merged that node's proof.
            add(sha, at, pr, node, "proof", basis)
        elif (node in has_statement and node not in stated) or hint == "statement":
            add(sha, at, pr, node, "statement", basis)
        else:
            add(sha, at, pr, node, "proof", basis)

    # On some days pull requests were merged by commits that do not carry their number. Those merges are
    # taken from the pull requests themselves and interleaved with the commits by time.
    rows = con.execute(
        """
        SELECT sha, committed_at, pr, subject, FALSE FROM commits
        UNION ALL
        SELECT NULL, p.merged_at, p.number, p.title, TRUE FROM pulls p
        WHERE p.merged_at IS NOT NULL AND p.node IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM commits c WHERE c.pr = p.number)
        ORDER BY 2
        """
    ).fetchall()
    for sha, at, pr, subject, from_pull in rows:
        found = mentions.get(sha, []) if sha else []
        exact = [m for m in found if m[2]]
        if exact:
            for node, hint, _ in exact:
                add(sha, at, pr, node, hint, "path")
        elif pr is None:
            # Without a pull request and without file paths a commit is maintenance, even if it names a node.
            continue
        elif pr in pull_node:
            classify(sha, at, pr, pull_node[pr], pull_hint.get(pr), "pull merged" if from_pull else "pull")
        elif found:
            for node, hint, _ in found:
                classify(sha, at, pr, node, hint, "commit")
        elif pr in credited_by_pr:
            # A descriptive title on an unknown branch: the credit record says which node this settled.
            wording = hint_of(subject)
            for node in credited_by_pr[pr]:
                if wording == "reduction":
                    pending[node].append({"sha": sha, "merged_at": at, "pr": pr})
                else:
                    add(sha, at, pr, node, "shorter" if wording == "shorter" else "proof", "credit")

    # Reductions announced by their target take the undated R<n> files of that target, lowest index first.
    for target, announced in pending.items():
        free = [r for r in reductions_of.get(target, []) if r not in dated_reductions]
        for rid, row in zip(free, announced, strict=False):
            add(row["sha"], row["merged_at"], row["pr"], rid, "reduction", "target")
    return out


def _merges_from_lookups(w: Warehouse) -> None:
    """Files that no commit message accounts for take the date of their first commit, looked up one by one."""
    kind = FOLDER_KIND.format(col="d.folder")
    w.con.execute(
        f"""
        INSERT INTO merges
        SELECT d.sha, d.first_commit_at, NULL, d.node, {kind}, 'lookup'
        FROM file_dates d
        WHERE d.first_commit_at IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM merges m WHERE m.node = d.node AND m.kind = {kind})
        """
    )


def _proof_uses(w: Warehouse) -> None:
    """Library declarations each accepted proof cites, by name."""
    w.con.execute("DELETE FROM proof_uses")
    w.con.execute(
        """
        INSERT INTO proof_uses
        SELECT p.node, u.name FROM proofs p, unnest(p.identifiers) AS u(name)
        JOIN library l ON l.name = u.name
        """
    )


def _nodes(w: Warehouse, roots: set[str]) -> list[dict[str, Any]]:
    con = w.con
    first: dict[tuple[str, str], tuple[Any, int | None, str]] = {}
    for node, kind, at, pr, basis in con.execute(
        "SELECT node, kind, merged_at, pr, basis FROM merges ORDER BY merged_at"
    ).fetchall():
        first.setdefault((node, kind), (at, pr, basis))
    credited: dict[str, tuple[Any, int | None]] = {}
    for node, at, pr in con.execute("SELECT node, solved_at, pr FROM solves ORDER BY solved_at").fetchall():
        credited.setdefault(node, (at, pr))
    seen_day = dict(con.execute("SELECT id, first_day::TIMESTAMPTZ FROM catalogue_span").fetchall())
    target_day = dict(
        con.execute(
            "SELECT id, target_day::TIMESTAMPTZ FROM catalogue_span WHERE target_day IS NOT NULL"
        ).fetchall()
    )
    epoch = con.execute("SELECT min(committed_at) FROM commits").fetchall()[0][0]
    statement_claim = dict(con.execute("SELECT node, claim FROM statements").fetchall())

    first_pull = dict(
        con.execute("SELECT node, min(created_at) FROM pulls WHERE node IS NOT NULL GROUP BY node").fetchall()
    )

    def first_evidence(*nodes: str) -> Any:
        """The earliest sign that any of these nodes existed: a pull request naming it, or its fall."""
        seen = [first_pull[n] for n in nodes if n in first_pull]
        seen += [credited[n][0] for n in nodes if n in credited]
        seen += [first[(n, "proof")][0] for n in nodes if (n, "proof") in first]
        return min(seen) if seen else None

    def solved(node: str) -> tuple[Any, int | None]:
        if node in credited:
            return credited[node]
        hit = first.get((node, "proof"))
        return (hit[0], hit[1]) if hit else (None, None)

    out = []
    for pid, lean, formalized_here in con.execute(
        "SELECT id, lean, formalized_here FROM problems"
    ).fetchall():
        created, created_basis = (seen_day[pid], "catalogue day") if pid in seen_day else (None, None)
        stmt = first.get((pid, "statement"))
        if stmt:
            target_at, target_basis = stmt[0], f"statement merge ({stmt[2]})"
        elif pid in target_day:
            target_at, target_basis = target_day[pid], "catalogue day"
        elif lean and not formalized_here:
            # A target that came with the upstream library was there from the first day.
            target_at, target_basis = created or epoch, "upstream"
        elif lean and first_evidence(pid) is not None:
            # The statement's merge left no trace. The node is shown from the first sign that it existed,
            # which is no earlier than the truth: it can hide part of the past, never reveal the future.
            target_at, target_basis = first_evidence(pid), "first evidence"
        else:
            target_at, target_basis = None, None
        at, pr = solved(pid)
        out.append(
            {
                "id": pid,
                "kind": "problem",
                "root": pid,
                "reduction": None,
                "target": None,
                "depth": 0,
                "claim": statement_claim.get(pid) or lean,
                "created_at": created,
                "created_basis": created_basis,
                "target_at": target_at,
                "target_basis": target_basis,
                "solved_at": at,
                "solved_pr": pr,
            }
        )
    siblings: dict[str, list[str]] = defaultdict(list)
    hypotheses = con.execute("SELECT id, reduction, target, root, depth, claim FROM hypotheses").fetchall()
    for sid, reduction, *_ in hypotheses:
        siblings[reduction].append(sid)
    for sid, reduction, target, root, depth, claim in hypotheses:
        merged = first.get((reduction, "reduction"))
        if merged is None:
            seen = first_evidence(*siblings[reduction])
            merged = (seen, None, "first evidence") if seen is not None else None
        at, pr = solved(sid)
        out.append(
            {
                "id": sid,
                "kind": "step",
                "root": root if root in roots else root_of(sid, roots),
                "reduction": reduction,
                "target": target,
                "depth": depth,
                "claim": claim,
                "created_at": merged[0] if merged else None,
                "created_basis": _step_basis(merged),
                "target_at": merged[0] if merged else None,
                "target_basis": _step_basis(merged),
                "solved_at": at,
                "solved_pr": pr,
            }
        )
    return out


def _step_basis(merged: tuple | None) -> str | None:
    if merged is None:
        return None
    return merged[2] if merged[2] == "first evidence" else f"reduction merge ({merged[2]})"


def _events(w: Warehouse) -> None:
    """One timeline for everything that happens to a node."""
    con = w.con
    con.execute("DELETE FROM events")
    con.execute(
        """
        INSERT INTO events
        SELECT id, created_at, 'created', NULL, created_basis FROM nodes WHERE created_at IS NOT NULL
        UNION ALL
        SELECT id, target_at, 'target', NULL, target_basis FROM nodes WHERE target_at IS NOT NULL
        UNION ALL
        SELECT id, solved_at, 'solved', solved_pr, NULL FROM nodes WHERE solved_at IS NOT NULL
        UNION ALL
        SELECT r.target, m.merged_at, 'reduced', m.pr, m.node
        FROM merges m JOIN reductions r ON r.id = m.node WHERE m.kind = 'reduction'
        UNION ALL
        SELECT node, merged_at, kind, pr, basis FROM merges WHERE kind IN ('proof', 'shorter')
        UNION ALL
        SELECT node, created_at, 'pull_opened', number, coalesce(model_family, agent) FROM pulls
        WHERE node IS NOT NULL
        UNION ALL
        SELECT node, closed_at, 'pull_closed', number, NULL FROM pulls
        WHERE node IS NOT NULL AND closed_at IS NOT NULL AND merged_at IS NULL
        UNION ALL
        -- A review dated on a day is taken to be known from the end of that day.
        SELECT node, (reviewed_on + INTERVAL 1 DAY)::TIMESTAMPTZ, 'review:' || verdict, pr, reviewer
        FROM reviews WHERE reviewed_on IS NOT NULL
        """
    )
