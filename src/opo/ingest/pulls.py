"""Pull-request history, kept as an append-only log that can be resumed and topped up.

The first run walks every pull request in creation order, which is stable while new ones keep arriving at
the end. Later runs read the most recently updated ones until they reach what the log already covers. A
pull request can therefore appear in several parts; the newest ``updated_at`` wins when the log is loaded.
"""

import gzip
import json
import logging
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from opo.ingest.github import GitHub

log = logging.getLogger(__name__)

STATE = "state.json"
BODY_LIMIT = 4000
PAGES_PER_PART = 50
# The first top-up starts this long before the backfill began, so nothing updated around its start is missed.
BACKFILL_MARGIN = timedelta(minutes=10)


def _stamp(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def slim(pr: dict[str, Any]) -> dict[str, Any]:
    """The fields worth keeping from one listing entry."""
    return {
        "number": pr["number"],
        "title": pr.get("title") or "",
        "state": pr.get("state"),
        "author": (pr.get("user") or {}).get("login"),
        "created_at": pr.get("created_at"),
        "updated_at": pr.get("updated_at"),
        "closed_at": pr.get("closed_at"),
        "merged_at": pr.get("merged_at"),
        "draft": bool(pr.get("draft")),
        "labels": [x["name"] for x in pr.get("labels") or []],
        "body": (pr.get("body") or "")[:BODY_LIMIT],
        "head_ref": (pr.get("head") or {}).get("ref"),
        "head_sha": (pr.get("head") or {}).get("sha"),
    }


class PullLog:
    def __init__(self, root: Path, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.root = root
        self._now = now

    def _state(self) -> dict[str, Any]:
        p = self.root / STATE
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def _save_state(self, state: dict[str, Any]) -> None:
        tmp = self.root / (STATE + ".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(self.root / STATE)

    def _write_part(self, name: str, rows: list[dict[str, Any]]) -> None:
        tmp = self.root / (name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        tmp.replace(self.root / name)

    def parts(self) -> list[Path]:
        return sorted(self.root.glob("part-*.jsonl.gz"))

    def iter_rows(self) -> Iterator[dict[str, Any]]:
        for part in self.parts():
            with gzip.open(part, "rt", encoding="utf-8") as f:
                for line in f:
                    yield json.loads(line)

    def latest(self) -> dict[int, dict[str, Any]]:
        """One row per pull request: the most recently updated copy."""
        best: dict[int, dict[str, Any]] = {}
        for row in self.iter_rows():
            old = best.get(row["number"])
            if old is None or (row["updated_at"] or "") >= (old["updated_at"] or ""):
                best[row["number"]] = row
        return best

    def sync(
        self,
        gh: GitHub,
        repo: str,
        max_pages: int | None = None,
        progress: Callable[[str, int, int], None] | None = None,
    ) -> dict[str, Any]:
        self.root.mkdir(parents=True, exist_ok=True)
        state = self._state()
        if not state.get("backfill_done"):
            state = self._backfill(gh, repo, state, max_pages, progress)
        else:
            state = self._top_up(gh, repo, state, max_pages, progress)
        return state

    def _backfill(self, gh, repo, state, max_pages, progress) -> dict[str, Any]:
        # A pull request read early in the walk can change before the walk ends. The first top-up therefore
        # starts from when the walk began, not from the newest update it happened to see.
        state.setdefault("backfill_started", _stamp(self._now() - BACKFILL_MARGIN))
        page = int(state.get("next_page", 1))
        buffer: list[dict[str, Any]] = []
        first_in_buffer = page
        pages_done = 0
        finished = False
        for page_no, rows in gh.iter_pulls(repo, start_page=page):
            buffer.extend(slim(r) for r in rows)
            pages_done += 1
            if progress:
                progress("backfill", page_no, rows[-1]["number"])
            if (page_no - first_in_buffer + 1) >= PAGES_PER_PART:
                self._write_part(f"part-b{first_in_buffer:06d}.jsonl.gz", buffer)
                state["next_page"] = page_no + 1
                self._save_state(state)
                buffer, first_in_buffer = [], page_no + 1
            if max_pages and pages_done >= max_pages:
                break
        else:
            finished = True
        if buffer:
            self._write_part(f"part-b{first_in_buffer:06d}.jsonl.gz", buffer)
            state["next_page"] = page + pages_done
        if finished:
            state["backfill_done"] = True
            state["max_updated"] = state["backfill_started"]
        self._save_state(state)
        return state

    def _top_up(self, gh, repo, state, max_pages, progress) -> dict[str, Any]:
        horizon = state.get("max_updated", "")
        newest = horizon
        buffer: list[dict[str, Any]] = []
        pages_done = 0
        for page_no, rows in gh.iter_pulls(repo, sort="updated", direction="desc"):
            fresh = [r for r in rows if (r["updated_at"] or "") > horizon]
            buffer.extend(slim(r) for r in fresh)
            newest = max([newest] + [r["updated_at"] or "" for r in fresh])
            pages_done += 1
            if progress:
                progress("top-up", page_no, len(buffer))
            if len(fresh) < len(rows) or (max_pages and pages_done >= max_pages):
                break
        if buffer:
            stamp = newest.replace(":", "").replace("-", "")
            self._write_part(f"part-u{stamp}.jsonl.gz", buffer)
        # Only advance the horizon when the walk reached it; a capped run must be repeated from the top.
        if not max_pages or pages_done < max_pages:
            state["max_updated"] = newest
        state["last_top_up_rows"] = len(buffer)
        self._save_state(state)
        return state
