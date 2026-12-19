import json

from opo.ingest.mirror import Mirror
from opo.store.derive import derive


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


class FakeHost:
    def __init__(self, dates):
        self.dates = dates
        self.asked = []

    def first_commit(self, repo, path):
        self.asked.append(path)
        return self.dates.get(path)


def test_unexplained_files_are_dated_by_lookup(world):
    # Forget how the reduction arrived, as if no commit or pull request had named it.
    world.con.execute("DELETE FROM pulls WHERE number = 20")
    derive(world)
    assert world.undated_files() == [("reductions/A.a.R1.lean", "reductions", "A.a.R1")]
    # Until then the step is only known from the first sign that it existed.
    assert rows(world, "SELECT created_basis FROM nodes WHERE id = 'A.a.R1.H2'") == [("first evidence",)]

    host = FakeHost({"reductions/A.a.R1.lean": ("abc", "2026-12-02T09:00:00Z")})
    assert world.load_file_dates(host, "o/r") == {"undated": 1, "looked_up": 1, "failed": 0}
    derive(world)
    assert rows(world, "SELECT kind, basis FROM merges WHERE node = 'A.a.R1'") == [("reduction", "lookup")]
    assert rows(world, "SELECT strftime(created_at, '%m-%d %H') FROM nodes WHERE id = 'A.a.R1.H2'") == [
        ("12-02 09",)
    ]
    # Answered once, never asked again.
    assert world.undated_files() == []
    world.load_file_dates(host, "o/r")
    assert host.asked == ["reductions/A.a.R1.lean"]


def test_cited_library_lemmas(world):
    world.insert("library", [{"name": "Nat.Even.pos", "kind": "theorem", "module": "Lib.Nat"}], replace=True)
    derive(world)
    assert rows(world, "SELECT node, name FROM proof_uses ORDER BY node") == [
        ("A.a.R1.H1", "Nat.Even.pos"),
        ("mo-1", "Nat.Even.pos"),
    ]


def test_quality_report(world):
    from opo.store.quality import report

    r = report(world)
    assert r["tables"]["problems"] == 3 and r["tables"]["hypotheses"] == 2
    assert r["nodes"]["step"] == {"total": 2, "with_start": 2, "with_target": 2, "solved": 1}
    assert r["files"]["reductions"] == {"files": 1, "dated": 1}
    assert r["checks"]["steps_without_start"]["ok"]
    assert r["checks"]["solved_before_target"]["value"] == 0
    assert r["ok"]
    # A step whose reduction cannot be dated trips its limit.
    world.con.execute("UPDATE nodes SET created_at = NULL WHERE kind = 'step'")
    bad = report(world)
    assert not bad["checks"]["steps_without_start"]["ok"] and not bad["ok"]


def test_merged_pull_requests_without_a_commit_still_count(world):
    # A step proof merged on a day when commits did not carry pull-request numbers.
    world.insert(
        "pulls",
        [
            {
                "number": 40,
                "title": "A.a.R1.H2",
                "state": "closed",
                "created_at": "2026-12-06T08:00:00Z",
                "merged_at": "2026-12-06T09:00:00Z",
                "closed_at": "2026-12-06T09:00:00Z",
                "node": "A.a.R1.H2",
                "node_source": "title",
            }
        ],
    )
    derive(world)
    assert rows(world, "SELECT kind, basis, pr FROM merges WHERE node = 'A.a.R1.H2'") == [
        ("proof", "pull merged", 40)
    ]
    assert rows(world, "SELECT strftime(solved_at, '%m-%d %H') FROM nodes WHERE id = 'A.a.R1.H2'") == [
        ("12-06 09",)
    ]


def test_credited_pull_request_is_a_proof_even_if_first(world):
    # mo-1's statement arrives by a route that leaves no trace; the first visible merge is its proof.
    world.con.execute("DELETE FROM pulls WHERE number = 10")
    world.con.execute("DELETE FROM mentions WHERE node = 'mo-1'")
    world.con.execute("UPDATE commits SET pr = NULL WHERE pr = 10")
    derive(world)
    assert rows(world, "SELECT kind, pr FROM merges WHERE node = 'mo-1'") == [("proof", 30)]


def test_untraceable_merges_fall_back_to_first_evidence(world):
    # Neither the reduction nor mo-1's statement can be dated from commits or pull requests.
    world.con.execute("DELETE FROM pulls WHERE number IN (10, 20)")
    world.con.execute("DELETE FROM mentions WHERE node = 'mo-1'")
    world.con.execute("UPDATE commits SET pr = NULL WHERE pr IN (10, 20)")
    derive(world)
    got = dict(rows(world, "SELECT id, target_basis FROM nodes"))
    assert got["mo-1"] == got["A.a.R1.H1"] == got["A.a.R1.H2"] == "first evidence"
    when = dict(rows(world, "SELECT id, strftime(target_at, '%m-%d %H') FROM nodes"))
    # mo-1: its proof pull request was opened on the 5th at 08:00.
    assert when["mo-1"] == "12-05 08"
    # Both steps appear when the first of them was first worked on (the 3rd at 09:00).
    assert when["A.a.R1.H1"] == when["A.a.R1.H2"] == "12-03 09"
