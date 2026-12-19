import pytest
from fastapi.testclient import TestClient

from opo.api.app import app, get_con


@pytest.fixture
def client(world):
    def con():
        cur = world.con.cursor()
        try:
            yield cur
        finally:
            cur.close()

    app.dependency_overrides[get_con] = con
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_status(client):
    r = client.get("/api/status").json()
    kinds = {n["kind"]: n for n in r["nodes"]}
    assert kinds["step"] == {"kind": "step", "total": 2, "with_target": 2, "solved": 1, "open": 1}
    assert kinds["problem"]["total"] == 3
    assert r["last_event_at"].startswith("2026-12-07")


def test_list_and_filter_problems(client):
    r = client.get("/api/problems").json()
    assert r["total"] == 3 and {p["id"] for p in r["items"]} == {"A.a", "mo-1", "mo-2"}
    a = next(p for p in r["items"] if p["id"] == "A.a")
    assert (a["has_target"], a["steps"], a["open_steps"], a["solved_at"]) == (True, 2, 1, None)
    assert [p["id"] for p in client.get("/api/problems", params={"state": "solved"}).json()["items"]] == [
        "mo-1"
    ]
    assert client.get("/api/problems", params={"state": "no_target"}).json()["total"] == 1
    assert [p["id"] for p in client.get("/api/problems", params={"q": "sums"}).json()["items"]] == ["mo-1"]
    assert client.get("/api/problems", params={"sort": "nonsense"}).status_code == 422
    page = client.get("/api/problems", params={"limit": 1, "offset": 1, "sort": "title"}).json()
    assert page["total"] == 3 and len(page["items"]) == 1


def test_node_detail(client):
    r = client.get("/api/nodes/mo-1").json()
    assert r["kind"] == "problem" and r["title"] == "Sums"
    assert r["claim"] == "∀ n : ℕ, s n ≤ s (n + 1)"
    assert "def s (n : ℕ)" in r["context"]
    assert r["solves"][0]["outcome"] == "misstated"
    assert r["reviews"][0]["verdict"] == "flagged"
    assert [p["number"] for p in r["pulls"]] == [30, 10]
    assert r["proof"]["polarity"] == "proof"
    step = client.get("/api/nodes/A.a.R1.H2").json()
    assert (step["kind"], step["target"], step["role"], step["k"]) == ("step", "A.a", "The odd case.", 2)
    assert client.get("/api/nodes/nope").status_code == 404


def test_reductions_on_the_target(client):
    r = client.get("/api/nodes/A.a").json()
    (reduction,) = r["reductions"]
    assert (reduction["id"], reduction["n_hypotheses"], reduction["n_solved"]) == ("A.a.R1", 2, 1)
    assert reduction["strategy"].startswith("Split by parity")


def test_tree_and_events(client):
    r = client.get("/api/nodes/A.a.R1.H1/tree").json()
    assert r["root"] == "A.a"
    assert [n["id"] for n in r["nodes"]] == ["A.a", "A.a.R1.H1", "A.a.R1.H2"]
    ev = client.get("/api/nodes/A.a.R1.H2/events").json()["events"]
    assert {e["type"] for e in ev} == {"created", "target", "pull_opened", "pull_closed"}
