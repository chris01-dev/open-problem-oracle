import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from conftest import commit
from opo.ingest.mirror import Mirror
from opo.ingest.pulls import PullLog
from opo.ingest.snapshots import SnapshotStore
from opo.store.derive import derive
from opo.store.warehouse import Warehouse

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


def rows(w, sql):
    return w.con.execute(sql).fetchall()


def test_raw_tables(world):
    assert world.count("problems") == 3
    assert rows(world, "SELECT agent, model, model_family FROM solves WHERE node = 'A.a.R1.H1'") == [
        ("prover-cli", "atlas-large-5.5", "atlas")
    ]
    assert rows(world, "SELECT node, verdict, reviewer, reason FROM reviews") == [
        ("mo-1", "flagged", "maintainer", "Hypotheses assume the content.")
    ]
    assert rows(world, "SELECT node, node_source FROM pulls WHERE number = 20") == [("A.a.R1", "title")]
    assert world.count("commits") == 6


def test_parsed_files(world):
    claim, n_defs, credit, url = rows(
        world, "SELECT claim, n_definitions, credit, source_url FROM statements"
    )[0]
    assert claim == "∀ n : ℕ, s n ≤ s (n + 1)"
    assert (n_defs, credit, url) == (1, "alice", "https://example.org/q/1")
    assert rows(
        world, "SELECT id, target, n_hypotheses, strategy LIKE 'Split by parity%' FROM reductions"
    ) == [("A.a.R1", "A.a", 2, True)]
    assert rows(world, "SELECT id, k, claim, doc FROM hypotheses ORDER BY k") == [
        ("A.a.R1.H1", 1, "∀ n : ℕ, Even n → P n", "The even case."),
        ("A.a.R1.H2", 2, "∀ n : ℕ, Odd n → P n", "The odd case."),
    ]
    polarity, credit, tactics, ids = rows(
        world, "SELECT polarity, credit, tactics, identifiers FROM proofs WHERE node = 'mo-1'"
    )[0]
    assert (polarity, credit) == ("proof", "carol")
    assert json.loads(tactics) == {"simp": 1}
    assert "Nat.Even.pos" in ids


def test_merges_follow_the_rules(world):
    got = rows(world, "SELECT node, kind, basis, pr FROM merges ORDER BY merged_at")
    assert got == [
        ("mo-1", "statement", "pull", 10),  # labelled "proof" but it is the first merge of a site statement
        (
            "A.a.R1",
            "reduction",
            "pull",
            20,
        ),  # the commit title is descriptive; the pull request names the file
        ("A.a.R1.H1", "proof", "pull", 21),
        ("mo-1", "proof", "pull", 30),
    ]


def test_nodes_carry_their_times(world):
    def node(i):
        times = ", ".join(f"strftime({c}, '%m-%d %H')" for c in ("created_at", "target_at", "solved_at"))
        return rows(world, f"SELECT kind, target, {times} FROM nodes WHERE id = '{i}'")[0]

    assert node("mo-1") == ("problem", None, None, "12-01 09", "12-05 09")
    # Upstream targets exist from the first day of the repository.
    assert node("A.a") == ("problem", None, None, "11-26 00", None)
    assert node("mo-2") == ("problem", None, None, None, None)
    assert node("A.a.R1.H1") == ("step", "A.a", "12-02 09", "12-02 09", "12-03 10")
    assert node("A.a.R1.H2") == ("step", "A.a", "12-02 09", "12-02 09", None)
    assert world.count("nodes") == 5


def test_events_form_one_timeline(world):
    got = rows(world, "SELECT type, pr FROM events WHERE node = 'A.a.R1.H2' ORDER BY happened_at, type")
    assert got == [("created", None), ("target", None), ("pull_opened", 22), ("pull_closed", 22)]
    assert rows(world, "SELECT type, detail FROM events WHERE node = 'A.a' AND type = 'reduced'") == [
        ("reduced", "A.a.R1")
    ]
    assert rows(
        world, "SELECT type, strftime(happened_at, '%m-%d') FROM events WHERE type LIKE 'review%'"
    ) == [("review:flagged", "12-07")]


def test_rebuild_is_idempotent(world, tmp_path):
    before = {t: world.count(t) for t in ("merges", "nodes", "events", "commits", "hypotheses")}
    mirror = Mirror(tmp_path / "mirror", "unused")
    assert world.load_commits(mirror) == {"commits": 0, "mentions": 0}
    assert world.load_files(mirror)["statements"] == 0
    derive(world)
    assert {t: world.count(t) for t in before} == before
