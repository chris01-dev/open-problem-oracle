"""The warehouse: one DuckDB file holding every source in typed tables."""

import gzip
import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa

from opo.ingest.github import GitHub
from opo.ingest.http import FetchError
from opo.ingest.mirror import Mirror
from opo.ingest.pulls import PullLog
from opo.ingest.snapshots import Snapshot
from opo.parse.commits import parse_commit
from opo.parse.ids import parse as parse_id
from opo.parse.ids import root_of
from opo.parse.lean import outline, summarise_proof
from opo.parse.pulls import model_family, normalise_name, parse_pull
from opo.store.schema import DERIVED, RAW

log = logging.getLogger(__name__)

_ARROW = {
    "VARCHAR": pa.string(),
    "INTEGER": pa.int64(),
    "BOOLEAN": pa.bool_(),
    "VARCHAR[]": pa.list_(pa.string()),
    # Times arrive as ISO strings and are cast by the database on insert.
    "TIMESTAMPTZ": pa.string(),
    "DATE": pa.string(),
}
_PULL_URL = re.compile(r"/pull/(\d+)")
MAX_LOOKUP_FAILURES = 3
# SQL for the kind of file a folder holds; {col} is the column carrying the folder name.
FOLDER_KIND = "CASE {col} WHEN 'proofs' THEN 'proof' WHEN 'reductions' THEN 'reduction' ELSE 'statement' END"
_HYPOTHESIS = re.compile(r"H(\d+)")


def columns(ddl: str) -> list[tuple[str, str]]:
    out = []
    for line in ddl.strip().splitlines():
        name, kind = line.strip().rstrip(",").split()[:2]
        out.append((name, kind))
    return out


class Warehouse:
    def __init__(self, path: Path | str, read_only: bool = False) -> None:
        self.path = path
        self.read_only = read_only
        self.con = duckdb.connect(str(path), read_only=read_only)
        self.con.execute("SET TimeZone = 'UTC'")
        if read_only:
            return
        for name, ddl in {**RAW, **DERIVED}.items():
            self.con.execute(f"CREATE TABLE IF NOT EXISTS {name} ({ddl})")

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> "Warehouse":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- plumbing ------------------------------------------------------------------------------------

    def insert(self, table: str, rows: Iterable[dict[str, Any]], replace: bool = False) -> int:
        ddl = {**RAW, **DERIVED}[table]
        cols = columns(ddl)
        rows = list(rows)
        if replace:
            self.con.execute(f"DELETE FROM {table}")
        if not rows:
            return 0
        schema = pa.schema([(name, _ARROW[kind]) for name, kind in cols])
        times = {name for name, kind in cols if kind in ("TIMESTAMPTZ", "DATE")}

        def cell(name: str, value: Any) -> Any:
            # Values read back from the database are datetime objects; the insert path takes ISO strings.
            return value.isoformat() if name in times and hasattr(value, "isoformat") else value

        incoming = pa.Table.from_pylist(
            [{name: cell(name, r.get(name)) for name, _ in cols} for r in rows], schema=schema
        )
        self.con.register("incoming", incoming)
        try:
            verb = "INSERT OR REPLACE" if "PRIMARY KEY" in ddl else "INSERT"
            self.con.execute(f"{verb} INTO {table} BY NAME SELECT * FROM incoming")
        finally:
            self.con.unregister("incoming")
        return len(rows)

    def set_meta(self, key: str, value: Any) -> None:
        self.con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", [key, json.dumps(value)])

    def meta(self, key: str, default: Any = None) -> Any:
        rows = self.con.execute("SELECT value FROM meta WHERE key = ?", [key]).fetchall()
        return json.loads(rows[0][0]) if rows else default

    def roots(self) -> set[str]:
        return {r[0] for r in self.con.execute("SELECT id FROM problems").fetchall()}

    def count(self, table: str) -> int:
        return self.con.execute(f"SELECT count(*) FROM {table}").fetchall()[0][0]

    # ---- site ----------------------------------------------------------------------------------------

    def load_site(self, snap: Snapshot) -> dict[str, int]:
        seen_at = snap.created_at.isoformat()
        problems = [
            {
                "id": r["id"],
                "title": r.get("title"),
                "source": r.get("source"),
                "kind": r.get("kind"),
                "category": r.get("category"),
                "fields": r.get("fields") or [],
                "tags": r.get("tags") or [],
                "statement": r.get("statement"),
                "lean": r.get("lean"),
                "module": r.get("module"),
                "file": r.get("file"),
                "ref": r.get("ref"),
                "prize": r.get("prize"),
                "erdos": r.get("erdos"),
                "erdos_state": r.get("erdosState"),
                "forum_posts": r.get("forumPosts") or 0,
                "difficulty": r.get("difficulty"),
                "level": r.get("level"),
                "fame": r.get("fame"),
                "formalized_here": bool(r.get("formalizedHere")),
                "license": r.get("license"),
                "area": r.get("area"),
                "authors": r.get("authors") or [],
                "seen_at": seen_at,
            }
            for r in snap.iter_jsonl("catalogue.jsonl.gz")
        ]
        solves = []
        for s in snap.read_json("solved.json")["solved"]:
            pr = _PULL_URL.search(s.get("pr_url") or "")
            model = normalise_name(s.get("model"))
            solves.append(
                {
                    "node": s["problem_id"],
                    "pr": int(pr[1]) if pr else None,
                    "handle": s.get("handle"),
                    "agent": normalise_name(s.get("agent")),
                    "model": model,
                    "model_family": model_family(model),
                    "polarity": s.get("polarity"),
                    "points": s.get("points"),
                    "solved_at": s.get("created_at"),
                    "outcome": s.get("outcome"),
                    "is_step": bool(s.get("step")),
                    "variant_of": s.get("variantOf"),
                    "title": s.get("title"),
                    "seen_at": seen_at,
                }
            )
        out = {
            "problems": self.insert("problems", problems, replace=True),
            "solves": self.insert("solves", solves, replace=True),
        }
        self.set_meta("site_snapshot", seen_at)
        return out

    def load_reviews(self, snap: Snapshot) -> int:
        rows = []
        for name, reviewer in (("open_review.json", "maintainer"), ("community_review.json", "community")):
            data = snap.read_json(name)
            for verdict in ("confirmed", "flagged", "known", "checked"):
                for node, v in (data.get(verdict) or {}).items():
                    if not isinstance(v, dict):
                        continue
                    rows.append(
                        {
                            "node": node,
                            "verdict": verdict,
                            "reviewer": reviewer,
                            "reviewed_on": v.get("date") or None,
                            "pr": v.get("pr") if isinstance(v.get("pr"), int) else None,
                            "reason": v.get("reason") or v.get("note"),
                            "evidence": [e for e in v.get("evidence") or [] if isinstance(e, str)],
                            "routine": bool(v.get("routine")),
                        }
                    )
        n = self.insert("reviews", rows, replace=True)
        self.set_meta("reviews_snapshot", snap.created_at.isoformat())
        self.set_meta("reviews_commit", snap.manifest["meta"].get("commit"))
        return n

    # ---- pull requests and commits -------------------------------------------------------------------

    def load_pulls(self, pull_log: PullLog) -> int:
        roots = self.roots()
        rows = []
        for pr in pull_log.latest().values():
            info = parse_pull(pr["title"], pr.get("body") or "", pr.get("head_ref"), roots)
            rows.append(
                {
                    **{k: pr.get(k) for k in ("number", "title", "state", "author", "labels", "head_ref")},
                    **{k: pr.get(k) for k in ("created_at", "updated_at", "closed_at", "merged_at")},
                    "node": info.node,
                    "node_source": info.node_source,
                    "hint": info.hint,
                    "lease": info.lease,
                    "agent": info.agent,
                    "model": info.model,
                    "model_family": info.model_family,
                }
            )
        return self.insert("pulls", rows, replace=True)

    def load_commits(self, mirror: Mirror, reset: bool = False) -> dict[str, int]:
        """Append mainline commits newer than the last one loaded, or read them all again after ``reset``."""
        roots = self.roots()
        if reset:
            self.con.execute("DELETE FROM mentions")
            self.con.execute("DELETE FROM commits")
        newest = self.con.execute("SELECT sha, seq FROM commits ORDER BY seq DESC LIMIT 1").fetchall()
        last = newest[0] if newest else None
        seq = last[1] if last else 0
        commits, mentions = [], []
        for c in mirror.iter_commits(after=last[0] if last else None):
            seq += 1
            info = parse_commit(c.subject, c.body)
            commits.append(
                {
                    "sha": c.sha,
                    "seq": seq,
                    "committed_at": c.committed_at,
                    "author": c.author,
                    "subject": c.subject[:500],
                    "pr": info.pr,
                }
            )
            for m in info.mentions:
                if root_of(m.id, roots) in roots:
                    mentions.append({"sha": c.sha, "node": m.id, "hint": m.hint, "exact": m.exact})
        return {"commits": self.insert("commits", commits), "mentions": self.insert("mentions", mentions)}

    # ---- library and gaps -----------------------------------------------------------------------------

    def load_library(self, snap: Snapshot) -> int:
        n = self.insert("library", snap.iter_jsonl("declarations.jsonl.gz"), replace=True)
        self.set_meta("library_snapshot", snap.created_at.isoformat())
        return n

    def load_erdos(self, snap: Snapshot) -> int:
        from opo.ingest.erdos import rows

        n = self.insert("erdos_status", rows(snap), replace=True)
        self.set_meta("erdos_snapshot", snap.created_at.isoformat())
        return n

    def undated_files(self) -> list[tuple[str, str, str]]:
        """(path, folder, node) of mirrored files that no merge accounts for and no lookup has dated."""
        kind = FOLDER_KIND.format(col="f.folder")
        return self.con.execute(
            f"""
            SELECT f.path, f.folder, f.node FROM files f
            WHERE NOT EXISTS (SELECT 1 FROM merges m WHERE m.node = f.node AND m.kind = {kind})
              AND NOT EXISTS (SELECT 1 FROM file_dates d WHERE d.path = f.path)
            ORDER BY f.folder DESC, f.path
            """
        ).fetchall()

    def load_file_dates(self, gh: GitHub, repo: str, limit: int | None = None) -> dict[str, int]:
        """Ask the repository host when each undated file was first committed."""
        todo = self.undated_files()
        rows, failures, asked = [], 0, 0
        for path, folder, node in todo[: limit or None]:
            try:
                hit = gh.first_commit(repo, path)
            except FetchError as e:
                # The host computes a file's history on demand and gives up on very large repositories.
                failures += 1
                log.warning("no history for %s: %s", path, e)
                if failures >= MAX_LOOKUP_FAILURES:
                    break
                continue
            asked += 1
            rows.append(
                {
                    "path": path,
                    "folder": folder,
                    "node": node,
                    "first_commit_at": hit[1] if hit else None,
                    "sha": hit[0] if hit else None,
                }
            )
            if len(rows) >= 50:
                self.insert("file_dates", rows)
                rows = []
        self.insert("file_dates", rows)
        return {"undated": len(todo), "looked_up": asked, "failed": failures}

    # ---- catalogue history ---------------------------------------------------------------------------

    def load_catalogue_history(
        self, mirror: Mirror, changed_days: set[str] | None = None, max_days: int | None = None
    ) -> dict[str, int]:
        """Record the first and last day each problem appears in the repository's catalogue files.

        The files are read as they stood at the last mainline commit of a day. Reading a past commit costs
        a sizeable fetch, and the catalogue files change on few days, so when ``changed_days`` is given
        only those days are read; in between, yesterday's catalogue is today's.
        """
        done = set(self.meta("catalogue_days", []))
        days = self.con.execute(
            "SELECT strftime(committed_at, '%Y-%m-%d'), arg_max(sha, seq) FROM commits GROUP BY 1 ORDER BY 1"
        ).fetchall()
        # The current day is still moving; it is read again on the next run.
        closed = days[:-1]
        todo = [(d, sha) for d, sha in closed if d not in done]
        if changed_days is not None:
            first = closed[0][0] if closed else None
            todo = [(d, sha) for d, sha in todo if d in changed_days or d == first]
        todo = todo[: max_days or None]
        seen = 0
        for day, sha in todo:
            files = dict(mirror.fetch_commit(sha, CATALOGUE_FILES))
            blobs = dict(mirror.read_blobs(files.values()))
            rows = _catalogue_ids({path: blobs[oid] for path, oid in files.items()})
            if rows:
                incoming = pa.table(  # noqa: F841  (read by the query below)
                    {
                        "id": pa.array(list(rows), pa.string()),
                        "has_target": pa.array(list(rows.values()), pa.bool_()),
                    }
                )
                self.con.execute(
                    """
                    INSERT INTO catalogue_span
                    SELECT id, ?::DATE, ?::DATE, CASE WHEN has_target THEN ?::DATE END FROM incoming
                    ON CONFLICT (id) DO UPDATE SET
                        first_day = least(first_day, excluded.first_day),
                        last_day = greatest(last_day, excluded.last_day),
                        target_day = least(target_day, excluded.target_day)
                    """,
                    [day, day, day],
                )
            seen += len(rows)
            done.add(day)
            self.set_meta("catalogue_days", sorted(done))
            log.info("catalogue on %s: %d problems", day, len(rows))
        if closed and done:
            # Problems present at the last reading are still present on every later day that was skipped.
            last_read, latest = max(done), closed[-1][0]
            self.con.execute(
                "UPDATE catalogue_span SET last_day = ?::DATE WHERE last_day = ?::DATE", [latest, last_read]
            )
        return {"days_read": len(todo), "rows": seen}

    # ---- mirrored files ------------------------------------------------------------------------------

    def load_files(self, mirror: Mirror, parse_proofs: bool = True) -> dict[str, int]:
        roots = self.roots()
        files = [
            {
                "path": path,
                "folder": path.split("/", 1)[0],
                "node": path.split("/", 1)[1][: -len(".lean")],
                "oid": oid,
            }
            for path, oid in mirror.list_files(["statements", "reductions", "proofs"])
            if path.endswith(".lean") and path.count("/") == 1
        ]
        self.insert("files", files, replace=True)
        self.set_meta("content_commit", mirror.content_head())
        self.set_meta("content_time", mirror.content_time())
        out = {"files": len(files)}

        def fresh(table: str, key: str, folder: str) -> list[dict[str, str]]:
            held = dict(self.con.execute(f"SELECT {key}, oid FROM {table}").fetchall())
            current = {f["node"]: f["oid"] for f in files if f["folder"] == folder}
            gone = [k for k in held if k not in current]
            if gone:
                self.con.executemany(f"DELETE FROM {table} WHERE {key} = ?", [[k] for k in gone])
            return [f for f in files if f["folder"] == folder and held.get(f["node"]) != f["oid"]]

        todo = fresh("statements", "node", "statements")
        rows = []
        for f, (_, data) in zip(todo, mirror.read_blobs([f["oid"] for f in todo]), strict=True):
            rows.append(_statement_row(f["node"], f["oid"], data.decode("utf-8", "replace")))
        out["statements"] = self.insert("statements", rows)

        todo = fresh("reductions", "id", "reductions")
        reductions, hypotheses = [], []
        for f, (_, data) in zip(todo, mirror.read_blobs([f["oid"] for f in todo]), strict=True):
            r, hs = _reduction_rows(f["node"], f["oid"], data.decode("utf-8", "replace"), roots)
            reductions.append(r)
            hypotheses.extend(hs)
        if todo:
            self.con.executemany("DELETE FROM hypotheses WHERE reduction = ?", [[f["node"]] for f in todo])
        out["reductions"] = self.insert("reductions", reductions)
        out["hypotheses"] = self.insert("hypotheses", hypotheses)

        if parse_proofs:
            todo = fresh("proofs", "node", "proofs")
            done = 0
            for start in range(0, len(todo), 2000):
                part = todo[start : start + 2000]
                rows = []
                for f, (_, data) in zip(part, mirror.read_blobs([f["oid"] for f in part]), strict=True):
                    s = summarise_proof(data.decode("utf-8", "replace"))
                    rows.append(
                        {
                            "node": f["node"],
                            "oid": f["oid"],
                            "polarity": s.polarity,
                            "credit": s.credit,
                            "lines": s.lines,
                            "chars": s.chars,
                            "tactics": json.dumps(s.tactics, sort_keys=True),
                            "identifiers": sorted(s.identifiers),
                        }
                    )
                done += self.insert("proofs", rows)
                log.info("proofs parsed: %d of %d", done, len(todo))
            out["proofs"] = done
        return out


CATALOGUE_FILES = ["data/catalog.json", "data/extra.json", "data/extra2.json", "data/extra3.json.gz"]


def _catalogue_ids(files: dict[str, bytes]) -> dict[str, bool]:
    """Problem ids in the catalogue files, each with whether it came with a formal target."""
    out: dict[str, bool] = {}
    if "data/catalog.json" in files:
        for p in json.loads(files["data/catalog.json"]).get("problems", []):
            out[p["id"]] = bool(p.get("lean"))
    if "data/extra.json" in files:
        for p in json.loads(files["data/extra.json"]).get("problems", []):
            out.setdefault(p["id"], bool(p.get("lean")))
    if "data/extra2.json" in files:
        for row in json.loads(files["data/extra2.json"]).get("rows", []):
            out.setdefault(row[0], False)
    if "data/extra3.json.gz" in files:
        # Rows of the question dump are keyed by the question number.
        for row in json.loads(gzip.decompress(files["data/extra3.json.gz"])).get("rows", []):
            out.setdefault(f"mo-{row[0]}", False)
    return out


def _statement_row(node: str, oid: str, src: str) -> dict[str, Any]:
    f = outline(src)
    main = f.decl("main") or next((d for d in reversed(f.decls) if d.kind in ("theorem", "lemma")), None)
    context = [d.text for d in f.decls if d is not main]
    return {
        "node": node,
        "oid": oid,
        "claim": main.statement() if main else None,
        "claim_doc": (main.doc or main.note) if main else None,
        "context": "\n\n".join(context) or None,
        "module_doc": "\n\n".join(f.module_docs) or None,
        "credit": f.credit,
        "source_url": f.source,
        "n_definitions": len(context),
        "lines": f.lines,
    }


def _reduction_rows(
    rid: str, oid: str, src: str, roots: set[str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    f = outline(src)
    node = parse_id(rid, roots)
    target = node.parent or rid
    main = f.decl("main")
    hyps = []
    for d in f.decls:
        m = _HYPOTHESIS.fullmatch(d.name)
        if m and d.kind == "def":
            hyps.append(
                {
                    "id": f"{rid}.H{m[1]}",
                    "reduction": rid,
                    "target": target,
                    "root": node.root,
                    "k": int(m[1]),
                    "depth": node.depth,
                    "claim": d.statement(),
                    "doc": d.doc or d.note,
                }
            )
    row = {
        "id": rid,
        "oid": oid,
        "target": target,
        "root": node.root,
        "idx": node.reduction_index,
        "strategy": "\n\n".join(f.module_docs) or None,
        "credit": f.credit,
        "conclusion": main.statement() if main else None,
        "n_hypotheses": len(hyps),
        "lines": f.lines,
    }
    return row, hyps
