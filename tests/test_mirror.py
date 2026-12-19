import subprocess
from pathlib import Path

import pytest

from opo.ingest.mirror import GitError, Mirror


def git(cwd: Path, *args: str) -> str:
    env = {
        "GIT_AUTHOR_NAME": "Tester",
        "GIT_AUTHOR_EMAIL": "t@example.org",
        "GIT_COMMITTER_NAME": "Tester",
        "GIT_COMMITTER_EMAIL": "t@example.org",
        "GIT_CONFIG_GLOBAL": str(cwd / "no-global-config"),
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    import os

    res = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, env={**os.environ, **env}, check=True
    )
    return res.stdout.strip()


def commit(repo: Path, path: str, text: str, message: str) -> str:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def source(tmp_path: Path) -> Path:
    repo = tmp_path / "source"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "uploadpack.allowFilter", "true")
    git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    commit(repo, "README.txt", "hello\n", "Initial commit")
    commit(repo, "proofs/A.a.lean", "theorem a : True := trivial\n", "proof: A.a (#11)")
    # A side branch merged with a merge commit: its own commits are not mainline events.
    git(repo, "checkout", "-q", "-b", "side")
    commit(repo, "reductions/A.a.R1.lean", "def H1 : Prop := True\n", "wip on a fork")
    git(repo, "checkout", "-q", "main")
    commit(
        repo,
        "statements/B.lean",
        "theorem main : 1 = 1 := sorry\n",
        "statement: B (#12)\n\nReceipt: 1 statements/B.lean x y",
    )
    git(repo, "merge", "-q", "--no-ff", "side", "-m", "A.a.R1 (#13)")
    return repo


def test_history_is_the_mainline_oldest_first(tmp_path: Path, source: Path):
    m = Mirror(tmp_path / "mirror", source.as_uri())
    head = m.sync_history()
    commits = list(m.iter_commits())
    assert [c.subject for c in commits] == [
        "Initial commit",
        "proof: A.a (#11)",
        "statement: B (#12)",
        "A.a.R1 (#13)",
    ]
    assert commits[-1].sha == head
    assert commits[2].body.startswith("Receipt: 1 statements/B.lean")
    assert commits[0].committed_at[:4].isdigit()


def test_history_resumes_after_a_commit(tmp_path: Path, source: Path):
    m = Mirror(tmp_path / "mirror", source.as_uri())
    first = m.sync_history()
    commit(source, "proofs/B.lean", "theorem b : True := trivial\n", "B (#14)")
    second = m.sync_history()
    assert second != first
    assert [c.subject for c in m.iter_commits(after=first)] == ["B (#14)"]
    assert list(m.iter_commits(after=second)) == []


def test_content_fetches_only_what_is_asked(tmp_path: Path, source: Path):
    m = Mirror(tmp_path / "mirror", source.as_uri())
    state = m.sync_content(["proofs", "reductions"])
    assert state["files"] == 2 and state["fetched"] == 2
    files = dict(m.list_files(["proofs", "reductions"]))
    assert sorted(files) == ["proofs/A.a.lean", "reductions/A.a.R1.lean"]
    texts = dict(m.read_blobs(files.values()))
    assert texts[files["proofs/A.a.lean"]] == b"theorem a : True := trivial\n"
    # The statement was not asked for, so reading it fails instead of going to the network.
    other = dict(m.list_files(["statements"]))
    with pytest.raises(GitError):
        list(m.read_blobs(other.values()))


def test_content_update_fetches_new_files_only(tmp_path: Path, source: Path):
    m = Mirror(tmp_path / "mirror", source.as_uri())
    m.sync_content(["proofs"])
    commit(source, "proofs/C.lean", "theorem c : True := trivial\n", "C (#15)")
    state = m.sync_content(["proofs"])
    assert state["files"] == 2 and state["fetched"] == 1
    assert state["commit"] == git(source, "rev-parse", "HEAD")
    files = dict(m.list_files(["proofs"]))
    assert dict(m.read_blobs([files["proofs/C.lean"]]))[files["proofs/C.lean"]].startswith(b"theorem c")
