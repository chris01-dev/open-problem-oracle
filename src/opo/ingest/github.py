"""The parts of the GitHub REST API this project reads: raw files and pull-request listings."""

from collections.abc import Iterator
from typing import Any

from opo.ingest.http import Fetcher

API = "https://api.github.com"


class GitHub:
    def __init__(self, fetcher: Fetcher, token: str | None = None) -> None:
        self._fetcher = fetcher
        self._headers = {"X-GitHub-Api-Version": "2022-11-28"}
        if token:
            self._headers["Authorization"] = f"Bearer {token}"

    def raw_file(self, repo: str, path: str, ref: str | None = None) -> tuple[bytes, str]:
        """Contents of one file and the URL it came from. Works for files up to 100 MB."""
        url = f"{API}/repos/{repo}/contents/{path}"
        res = self._fetcher.get(
            url,
            params={"ref": ref} if ref else None,
            headers={**self._headers, "Accept": "application/vnd.github.raw"},
        )
        return res.content, str(res.url)

    def head_commit(self, repo: str, branch: str = "main") -> str:
        data = self._fetcher.get_json(
            f"{API}/repos/{repo}/commits/{branch}",
            headers={**self._headers, "Accept": "application/vnd.github+json"},
        )
        return data["sha"]

    def first_commit(self, repo: str, path: str) -> tuple[str, str] | None:
        """(sha, commit time) of the oldest commit that touched a path, or None if there is none."""
        page, oldest = 1, None
        while True:
            rows = self._fetcher.get_json(
                f"{API}/repos/{repo}/commits",
                params={"path": path, "per_page": 100, "page": page},
                headers={**self._headers, "Accept": "application/vnd.github+json"},
            )
            if rows:
                last = rows[-1]
                oldest = (last["sha"], last["commit"]["committer"]["date"])
            if len(rows) < 100:
                return oldest
            page += 1

    def commit_days(self, repo: str, path: str) -> set[str]:
        """The days (YYYY-MM-DD, UTC) on which some commit touched a path."""
        days: set[str] = set()
        page = 1
        while True:
            rows = self._fetcher.get_json(
                f"{API}/repos/{repo}/commits",
                params={"path": path, "per_page": 100, "page": page},
                headers={**self._headers, "Accept": "application/vnd.github+json"},
            )
            days.update(r["commit"]["committer"]["date"][:10] for r in rows)
            if len(rows) < 100:
                return days
            page += 1

    def pulls_page(
        self, repo: str, page: int, sort: str = "created", direction: str = "asc", per_page: int = 100
    ) -> list[dict[str, Any]]:
        return self._fetcher.get_json(
            f"{API}/repos/{repo}/pulls",
            params={
                "state": "all",
                "sort": sort,
                "direction": direction,
                "per_page": per_page,
                "page": page,
            },
            headers={**self._headers, "Accept": "application/vnd.github+json"},
        )

    def iter_pulls(
        self, repo: str, start_page: int = 1, sort: str = "created", direction: str = "asc"
    ) -> Iterator[tuple[int, list[dict[str, Any]]]]:
        page = start_page
        while True:
            rows = self.pulls_page(repo, page, sort=sort, direction=direction)
            if not rows:
                return
            yield page, rows
            page += 1
