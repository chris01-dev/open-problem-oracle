from datetime import UTC, datetime

from opo.ingest import pulls
from opo.ingest.pulls import PullLog, slim


def pr(number: int, updated: str, state: str = "open", merged: str | None = None) -> dict:
    return {
        "number": number,
        "title": f"Problem.p{number}",
        "state": state,
        "user": {"login": "someone"},
        "created_at": f"2026-12-01T00:{number % 60:02d}:00Z",
        "updated_at": updated,
        "closed_at": merged,
        "merged_at": merged,
        "labels": [{"name": "checked"}],
        "body": "Lease: none\nAgent: x\n" + "z" * 9000,
        "head": {"ref": f"oma/p{number}", "sha": "abc"},
    }


class FakeGitHub:
    """Serves a mutable list of pull requests with the two orderings the log relies on."""

    def __init__(self, rows: list[dict], per_page: int = 2) -> None:
        self.rows = rows
        self.per_page = per_page
        self.calls: list[tuple[str, int]] = []

    def iter_pulls(self, repo, start_page=1, sort="created", direction="asc"):
        key = (lambda r: r["number"]) if sort == "created" else (lambda r: r["updated_at"])
        ordered = sorted(self.rows, key=key, reverse=direction == "desc")
        page = start_page
        while True:
            chunk = ordered[(page - 1) * self.per_page : page * self.per_page]
            if not chunk:
                return
            self.calls.append((sort, page))
            yield page, chunk
            page += 1


def clock():
    return datetime(2026, 12, 10, 12, 0, tzinfo=UTC)


def test_slim_keeps_what_matters():
    row = slim(pr(7, "2026-12-01T01:00:00Z", state="closed", merged="2026-12-01T01:00:00Z"))
    assert row["number"] == 7
    assert row["author"] == "someone"
    assert row["labels"] == ["checked"]
    assert len(row["body"]) == pulls.BODY_LIMIT
    assert row["merged_at"] == "2026-12-01T01:00:00Z"


def test_backfill_then_top_up(tmp_path, monkeypatch):
    monkeypatch.setattr(pulls, "PAGES_PER_PART", 2)
    rows = [pr(n, f"2026-12-0{n}T00:00:00Z") for n in range(1, 8)]
    gh = FakeGitHub(rows)
    log = PullLog(tmp_path, now=clock)
    state = log.sync(gh, "o/r")
    assert state["backfill_done"]
    assert sorted(log.latest()) == [1, 2, 3, 4, 5, 6, 7]
    assert len(log.parts()) == 2

    # One early pull request is merged after the walk and a new one is opened.
    rows[1] = pr(2, "2026-12-11T00:00:00Z", state="closed", merged="2026-12-11T00:00:00Z")
    rows.append(pr(8, "2026-12-11T00:05:00Z"))
    state = log.sync(gh, "o/r")
    latest = log.latest()
    assert latest[2]["merged_at"] == "2026-12-11T00:00:00Z"
    assert 8 in latest
    assert state["max_updated"] == "2026-12-11T00:05:00Z"

    # Nothing new: no part is added.
    before = len(log.parts())
    log.sync(gh, "o/r")
    assert len(log.parts()) == before


def test_first_top_up_covers_changes_made_during_the_walk(tmp_path):
    # The walk began at 12:00 on the 10th. A pull request read first was merged at 12:30, while later
    # ones carry newer timestamps; the merge must still be picked up.
    rows = [pr(1, "2026-12-09T00:00:00Z"), pr(2, "2026-12-10T13:00:00Z")]
    gh = FakeGitHub(rows)
    log = PullLog(tmp_path, now=clock)
    log.sync(gh, "o/r")
    rows[0] = pr(1, "2026-12-10T12:30:00Z", state="closed", merged="2026-12-10T12:30:00Z")
    log.sync(gh, "o/r")
    assert log.latest()[1]["merged_at"] == "2026-12-10T12:30:00Z"


def test_backfill_resumes_where_it_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(pulls, "PAGES_PER_PART", 2)
    rows = [pr(n, f"2026-12-0{n}T00:00:00Z") for n in range(1, 8)]
    gh = FakeGitHub(rows)
    log = PullLog(tmp_path, now=clock)
    state = log.sync(gh, "o/r", max_pages=3)
    assert not state.get("backfill_done")
    assert state["next_page"] == 4
    assert sorted(log.latest()) == [1, 2, 3, 4, 5, 6]
    state = log.sync(gh, "o/r")
    assert state["backfill_done"]
    assert sorted(log.latest()) == [1, 2, 3, 4, 5, 6, 7]
    assert ("created", 4) in gh.calls and gh.calls.count(("created", 1)) == 1
