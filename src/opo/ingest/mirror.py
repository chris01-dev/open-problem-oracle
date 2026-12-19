"""Local mirror of the source repository, in the two shapes that are cheap to keep.

``history.git``  every commit, no trees or files: the mainline log with its timestamps (about 90 MB).
``content.git``  the newest commit only, with the files under chosen folders fetched in one batch and read
                 straight from the object store. Nothing is ever checked out: a working tree with more than
                 150,000 small files is slow to write and slower to scan.

A clone with per-commit file lists was measured and rejected: each commit rewrites the listing of a folder
with tens of thousands of entries, and the server did not finish preparing such a pack.
"""

import logging
import os
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

RECORD = "\x1e"
FIELD = "\x1f"
BRANCH = "main"


class GitError(RuntimeError):
    pass


@dataclass(frozen=True)
class Commit:
    sha: str
    committed_at: str
    author: str
    subject: str
    body: str


def _git(args: list[str], cwd: Path | None = None, stdin: bytes | None = None, lazy: bool = False) -> bytes:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    if not lazy:
        # Reads must never trigger one network round trip per missing object.
        env["GIT_NO_LAZY_FETCH"] = "1"
    res = subprocess.run(["git", *args], cwd=cwd, input=stdin, capture_output=True, env=env, check=False)
    if res.returncode != 0:
        raise GitError(f"git {' '.join(args[:3])}... failed: {res.stderr.decode('utf-8', 'replace')[-400:]}")
    return res.stdout


class Mirror:
    def __init__(self, root: Path, repo: str) -> None:
        self.root = root
        self.url = repo if "://" in repo or repo.endswith(".git") else f"https://github.com/{repo}.git"
        self.history = root / "history.git"
        self.content = root / "content.git"

    # ---- history -------------------------------------------------------------------------------------

    def sync_history(self) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.history.exists():
            _git(
                ["clone", "--quiet", "--bare", "--filter=tree:0", "--single-branch", "--branch", BRANCH,
                 self.url, str(self.history)],
                lazy=True,
            )  # fmt: skip
        else:
            _git(
                [
                    "fetch",
                    "--quiet",
                    "--filter=tree:0",
                    "origin",
                    f"+refs/heads/{BRANCH}:refs/heads/{BRANCH}",
                ],
                cwd=self.history,
                lazy=True,
            )
        return self.history_head()

    def history_head(self) -> str:
        return _git(["rev-parse", f"refs/heads/{BRANCH}"], cwd=self.history).decode().strip()

    def iter_commits(self, after: str | None = None) -> Iterator[Commit]:
        """Mainline commits, oldest first. ``after`` skips everything up to and including that commit."""
        rng = f"{after}..refs/heads/{BRANCH}" if after else f"refs/heads/{BRANCH}"
        fmt = RECORD + FIELD.join(["%H", "%cI", "%an", "%s", "%b"])
        out = _git(["log", "--first-parent", "--reverse", f"--format={fmt}", rng], cwd=self.history)
        for chunk in out.decode("utf-8", "replace").split(RECORD):
            if not chunk.strip():
                continue
            sha, when, author, subject, body = chunk.split(FIELD, 4)
            yield Commit(sha.strip(), when, author, subject, body.strip())

    # ---- content -------------------------------------------------------------------------------------

    def sync_content(self, prefixes: Iterable[str]) -> dict[str, int | str]:
        """Move to the newest commit and fetch the files under ``prefixes`` that are not held yet."""
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.content.exists():
            _git(
                ["clone", "--quiet", "--bare", "--depth", "1", "--filter=blob:none", "--single-branch",
                 "--branch", BRANCH, self.url, str(self.content)],
                lazy=True,
            )  # fmt: skip
        else:
            _git(
                ["fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin",
                 f"+refs/heads/{BRANCH}:refs/heads/{BRANCH}"],
                cwd=self.content,
                lazy=True,
            )  # fmt: skip
        files = self.list_files(prefixes)
        oids = sorted({oid for _, oid in files})
        missing = self._missing(oids)
        if missing:
            log.info("fetching %d of %d files", len(missing), len(oids))
            _git(
                ["-c", "fetch.negotiationAlgorithm=noop", "fetch", "--quiet", "origin", "--no-tags",
                 "--no-write-fetch-head", "--recurse-submodules=no", "--filter=blob:none", "--stdin"],
                cwd=self.content,
                stdin=("\n".join(missing) + "\n").encode(),
                lazy=True,
            )  # fmt: skip
        return {"commit": self.content_head(), "files": len(files), "fetched": len(missing)}

    def fetch_commit(self, sha: str, paths: Iterable[str]) -> list[tuple[str, str]]:
        """Bring in the given paths as they stood at one past commit and return (path, object id) pairs.

        Used to read the small data files of earlier days. The commit is fetched without its history and
        without file contents; only the asked files are then pulled, in one batch.
        """
        _git(
            ["fetch", "--quiet", "--depth", "1", "--filter=blob:none", "--no-tags", "--no-write-fetch-head",
             "origin", sha],
            cwd=self.content,
            lazy=True,
        )  # fmt: skip
        out = _git(["ls-tree", "-r", "-z", sha, "--", *paths], cwd=self.content, lazy=True)
        files = []
        for entry in out.decode("utf-8").split("\0"):
            if entry:
                meta, path = entry.split("\t", 1)
                if meta.split()[1] == "blob":
                    files.append((path, meta.split()[2]))
        missing = self._missing(sorted({oid for _, oid in files}))
        if missing:
            _git(
                ["-c", "fetch.negotiationAlgorithm=noop", "fetch", "--quiet", "origin", "--no-tags",
                 "--no-write-fetch-head", "--recurse-submodules=no", "--filter=blob:none", "--stdin"],
                cwd=self.content,
                stdin=("\n".join(missing) + "\n").encode(),
                lazy=True,
            )  # fmt: skip
        return files

    def content_head(self) -> str:
        return _git(["rev-parse", f"refs/heads/{BRANCH}"], cwd=self.content).decode().strip()

    def content_time(self) -> str:
        return _git(["log", "-1", "--format=%cI", f"refs/heads/{BRANCH}"], cwd=self.content).decode().strip()

    def list_files(self, prefixes: Iterable[str]) -> list[tuple[str, str]]:
        """(path, object id) for every file under the given folders or exact paths at the newest commit."""
        out = _git(
            ["ls-tree", "-r", "-z", f"refs/heads/{BRANCH}", "--", *prefixes],
            cwd=self.content,
            lazy=True,  # trees of a shallow partial clone are fetched on first use
        )
        files = []
        for entry in out.decode("utf-8").split("\0"):
            if not entry:
                continue
            meta, path = entry.split("\t", 1)
            mode, kind, oid = meta.split()
            if kind == "blob":
                files.append((path, oid))
        return files

    def _missing(self, oids: list[str]) -> list[str]:
        if not oids:
            return []
        out = _git(
            ["cat-file", "--batch-check=%(objectname) %(objecttype)", "--batch-all-objects"],
            cwd=self.content,
        )
        held = {line.split()[0] for line in out.decode().splitlines() if line.endswith(" blob")}
        return [o for o in oids if o not in held]

    def read_blobs(self, oids: Iterable[str], batch: int = 500) -> Iterator[tuple[str, bytes]]:
        """Contents of the given objects, in the order asked. All must have been fetched."""
        oids = list(oids)
        for start in range(0, len(oids), batch):
            group = oids[start : start + batch]
            out = _git(["cat-file", "--batch"], cwd=self.content, stdin=("\n".join(group) + "\n").encode())
            pos = 0
            for oid in group:
                end = out.index(b"\n", pos)
                header = out[pos:end].split()
                if len(header) != 3 or header[1] != b"blob":
                    raise GitError(f"object {oid} is not available: {out[pos:end]!r}")
                size = int(header[2])
                yield oid, out[end + 1 : end + 1 + size]
                pos = end + 1 + size + 1
