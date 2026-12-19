import gzip
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from opo.ingest.mirror import Mirror
from opo.ingest.pulls import PullLog
from opo.ingest.snapshots import SnapshotStore
from opo.store.derive import derive
from opo.store.warehouse import Warehouse


def git(cwd: Path, *args: str, date: str | None = None) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Tester",
        "GIT_AUTHOR_EMAIL": "t@example.org",
        "GIT_COMMITTER_NAME": "Tester",
        "GIT_COMMITTER_EMAIL": "t@example.org",
        "GIT_CONFIG_GLOBAL": str(cwd / "no-global-config"),
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    if date:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = date
    res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=env, check=True)
    return res.stdout.strip()


def commit(repo: Path, path: str, text: str, message: str, date: str | None = None) -> str:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message, date=date)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def new_repo(tmp_path: Path):
    """A function that creates an empty repository which allows partial clones."""

    def make(name: str = "source") -> Path:
        repo = tmp_path / name
        repo.mkdir()
        git(repo, "init", "-q", "-b", "main")
        git(repo, "config", "uploadpack.allowFilter", "true")
        git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
        return repo

    return make


STATEMENT = """import Mathlib

/-!
# A question about sums

Source: https://example.org/q/1
Credit: @alice
-/

namespace OMA.S_mo_1

/-- Partial sums. -/
def s (n : ℕ) : ℕ := n * (n + 1) / 2

/-- The sums grow. -/
theorem main : ∀ n : ℕ, s n ≤ s (n + 1) := by
  sorry

end OMA.S_mo_1
"""

REDUCTION = """import Upstream.A

/-! Split by parity.

Credit: @bob
-/
namespace OMA.R_A_a_R1

/-- The even case. -/
def H1 : Prop := ∀ n : ℕ, Even n → P n

/-- The odd case. -/
def H2 : Prop := ∀ n : ℕ, Odd n → P n

theorem main : H1 → H2 → type_of% @A.a := by
  intro h1 h2 n
  rcases Nat.even_or_odd n with h | h
  · exact h1 n h
  · exact h2 n h

end OMA.R_A_a_R1
"""

PROOF = """import Upstream.A

-- Credit: @carol
theorem OMA.solution : type_of% @OMA.R_A_a_R1.H1 := by
  intro n hn
  exact Nat.Even.pos hn |> fun _ => by simp
"""


def pr(number, title, created, merged=None, closed=None, body="", head=None):
    return {
        "number": number,
        "title": title,
        "state": "closed" if (merged or closed) else "open",
        "author": "someone",
        "created_at": created,
        "updated_at": merged or closed or created,
        "closed_at": merged or closed,
        "merged_at": merged,
        "draft": False,
        "labels": [],
        "body": body,
        "head_ref": head,
        "head_sha": "x",
    }


@pytest.fixture
def world(tmp_path: Path, new_repo):
    store = SnapshotStore(tmp_path / "snapshots")
    with store.new("site", at=datetime(2026, 12, 10, tzinfo=UTC)) as snap:
        with snap.jsonl("catalogue.jsonl.gz", "u") as sink:
            sink.write(
                {"id": "A.a", "title": "A", "kind": "open", "lean": "theorem a : ∀ n, P n", "source": "Up"}
            )
            sink.write(
                {
                    "id": "mo-1",
                    "title": "Sums",
                    "kind": "open",
                    "formalizedHere": True,
                    "lean": "theorem main : x",
                }
            )
            sink.write({"id": "mo-2", "title": "No target yet", "kind": "unformalized"})
        step = {
            "problem_id": "A.a.R1.H1",
            "pr_url": "https://x/pull/21",
            "created_at": "2026-12-03T10:00:05Z",
        }
        step.update(outcome="step", step=True, model="Atlas Large 5.5", agent="Prover CLI", polarity="proof")
        late = {"problem_id": "mo-1", "pr_url": "https://x/pull/30", "created_at": "2026-12-05T09:00:00Z"}
        late.update(outcome="misstated", model="nova-6", polarity="proof")
        solved = [step, late]
        snap.add_bytes("solved.json", json.dumps({"solved": solved}).encode(), "u")
    with store.new("reviews", at=datetime(2026, 12, 10, tzinfo=UTC)) as snap:
        review = {
            "flagged": {"mo-1": {"date": "2026-12-06", "pr": 30, "reason": "Hypotheses assume the content."}}
        }
        snap.add_bytes("open_review.json", json.dumps(review).encode(), "u")
        snap.add_bytes("community_review.json", b"{}", "u")
        snap.meta["commit"] = "abc"

    pulls_dir = tmp_path / "pulls"
    pulls_dir.mkdir()
    rows = [
        pr(10, "mo-1", "2026-12-01T08:00:00Z", merged="2026-12-01T09:00:00Z", head="oma/mo-1"),
        pr(20, "A.a.R1", "2026-12-02T08:00:00Z", merged="2026-12-02T09:00:00Z",
           body="Problem: https://lefttosolve.com/p/A.a\n"),
        pr(21, "A.a.R1.H1", "2026-12-03T09:00:00Z", merged="2026-12-03T10:00:00Z",
           body="Agent: Prover CLI\nModel: Atlas Large 5.5\n"),
        pr(22, "A.a.R1.H2", "2026-12-03T11:00:00Z", closed="2026-12-03T12:00:00Z"),
        pr(30, "mo-1", "2026-12-05T08:00:00Z", merged="2026-12-05T09:00:00Z"),
    ]  # fmt: skip
    with gzip.open(pulls_dir / "part-b000001.jsonl.gz", "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    repo = new_repo()
    commit(repo, "README.txt", "x\n", "Initial commit", date="2026-11-26T00:00:00Z")
    # Early merges were all labelled "proof", statements included.
    commit(repo, "statements/mo-1.lean", STATEMENT, "proof: mo-1 (#10)", date="2026-12-01T09:00:00Z")
    commit(repo, "reductions/A.a.R1.lean", REDUCTION, "Split A by parity (#20)", date="2026-12-02T09:00:00Z")
    commit(repo, "proofs/A.a.R1.H1.lean", PROOF, "A.a.R1.H1 (#21)", date="2026-12-03T10:00:00Z")
    commit(repo, "notes.txt", "n\n", "large_proofs: allow more room for mo-1", date="2026-12-04T00:00:00Z")
    commit(repo, "proofs/mo-1.lean", PROOF, "mo-1 (#30)", date="2026-12-05T09:00:00Z")
    mirror = Mirror(tmp_path / "mirror", repo.as_uri())
    mirror.sync_history()
    mirror.sync_content(["statements", "reductions", "proofs"])

    w = Warehouse(tmp_path / "w.duckdb")
    w.load_site(store.latest("site"))
    w.load_reviews(store.latest("reviews"))
    w.load_pulls(PullLog(pulls_dir))
    w.load_commits(mirror)
    w.load_files(mirror)
    derive(w)
    yield w
    w.close()
