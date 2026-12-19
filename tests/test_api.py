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
    assert (r["root"], r["total"], r["partial"], r["focus"]) == ("A.a", 3, False, "A.a.R1.H1")
    assert [n["id"] for n in r["nodes"]] == ["A.a", "A.a.R1.H1", "A.a.R1.H2"]
    assert [(n["below"], n["open_below"]) for n in r["nodes"]] == [(2, 1), (0, 0), (0, 0)]
    ev = client.get("/api/nodes/A.a.R1.H2/events").json()["events"]
    assert {e["type"] for e in ev} == {"created", "target", "pull_opened", "pull_closed"}


def test_a_large_tree_comes_in_part(client, world, monkeypatch):
    from opo.api import queries

    # Hang a chain of reductions under H2, three levels deep, with a sibling at each level.
    rows = []
    parent = "A.a.R1.H2"
    for depth in range(2, 5):
        for k in (1, 2):
            rows.append((f"{parent}.R1.H{k}", "step", "A.a", f"{parent}.R1", parent, depth))
        parent = f"{parent}.R1.H1"
    world.con.executemany(
        "INSERT INTO nodes (id, kind, root, reduction, target, depth) VALUES (?, ?, ?, ?, ?, ?)", rows
    )
    monkeypatch.setattr(queries, "MAX_TREE", 5)
    monkeypatch.setattr(queries, "TREE_LEVELS", 1)
    r = client.get("/api/nodes/A.a.R1.H2/tree").json()
    assert r["partial"] and r["total"] == 9 and r["focus"] == "A.a.R1.H2"
    ids = [n["id"] for n in r["nodes"]]
    # The path to the focus, its sibling, and one level below it; deeper levels are left out but counted.
    assert ids == ["A.a", "A.a.R1.H1", "A.a.R1.H2", "A.a.R1.H2.R1.H1", "A.a.R1.H2.R1.H2"]
    below = {n["id"]: n["below"] for n in r["nodes"]}
    assert below["A.a.R1.H2"] == 6 and below["A.a.R1.H2.R1.H1"] == 4 and below["A.a.R1.H2.R1.H2"] == 0
    deeper = client.get("/api/nodes/A.a.R1.H2.R1.H1/tree").json()
    assert "A.a.R1.H2.R1.H1.R1.H1" in [n["id"] for n in deeper["nodes"]]


@pytest.fixture
def forecasts(tmp_path, client):
    import json
    from datetime import UTC, datetime

    import pandas as pd

    from opo.api.app import get_store
    from opo.api.forecasts import ForecastStore
    from opo.predict.ledger import Ledger

    made = pd.DataFrame(
        {
            "id": ["A.a", "A.a.R1.H2"],
            "raw_1d": [0.02, 0.1],
            "p_1d": [0.02, 0.1],
            "p_3d": [0.05, 0.25],
            "p_7d": [0.12, 0.4],
            "hours_open": [200.0, 30.0],
            "share:atlas-3": [0.75, 0.2],
            "share:other": [0.25, 0.8],
        }
    )
    Ledger(tmp_path / "live").append(made, datetime(2026, 12, 8, tzinfo=UTC))
    board = {
        "horizons": {"7": {"bins": [{"low": 0.1, "high": 0.2, "n": 500, "forecast": 0.14, "solved": 0.16}]}},
        "systems_named": {"atlas-3": "Atlas-3", "other": "another system"},
        "focus": {"systems": ["atlas-3"], "names": ["Atlas-3"], "horizons": {}},
    }
    (tmp_path / "scoreboard.json").write_text(json.dumps(board), encoding="utf-8")
    app.dependency_overrides[get_store] = lambda: ForecastStore(tmp_path)
    return client


def test_no_forecasts_yet(client, tmp_path):
    from opo.api.app import get_store
    from opo.api.forecasts import ForecastStore

    app.dependency_overrides[get_store] = lambda: ForecastStore(tmp_path / "none")
    assert client.get("/api/scoreboard").status_code == 404
    assert client.get("/api/forecasts/A.a").status_code == 404
    assert all(p["chance"] is None for p in client.get("/api/problems").json()["items"])


def test_node_forecast_with_track_record(forecasts):
    r = forecasts.get("/api/forecasts/A.a").json()
    assert r["live"] is True and r["landmark"].startswith("2026-12-08") and r["hours_open"] == 200.0
    assert [(h["days"], h["chance"]) for h in r["horizons"]] == [(1, 0.02), (3, 0.05), (7, 0.12)]
    assert r["horizons"][2]["track"] == {"low": 0.1, "high": 0.2, "n": 500, "solved": 0.16}
    assert r["horizons"][0]["track"] is None
    assert [(s["name"], s["share"]) for s in r["systems"]] == [("Atlas-3", 0.75), ("another system", 0.25)]
    assert abs(r["systems"][0]["chance"] - 0.09) < 1e-9
    assert forecasts.get("/api/forecasts/mo-1").status_code == 404
    assert forecasts.get("/api/scoreboard").json()["systems_named"]["atlas-3"] == "Atlas-3"


def test_problems_carry_and_sort_by_chance(forecasts):
    items = forecasts.get("/api/problems", params={"sort": "likely"}).json()["items"]
    assert items[0]["id"] == "A.a" and items[0]["chance"] == 0.12
    assert all(p["chance"] is None for p in items[1:])
    nodes = {n["id"]: n for n in forecasts.get("/api/nodes/A.a/tree").json()["nodes"]}
    assert nodes["A.a.R1.H2"]["chance"] == 0.4


def test_node_carries_its_source_record(client):
    items = client.get("/api/problems").json()["items"]
    with_source = [p["id"] for p in items if p["source"]]
    without = [p["id"] for p in items if not p["source"]]
    for node_id in with_source:
        record = client.get(f"/api/nodes/{node_id}").json()["source_record"]
        assert set(record) == {"solved", "reviewed", "new", "known", "misstated"}
        assert record["reviewed"] <= record["solved"]
        assert record["new"] + record["known"] + record["misstated"] == record["reviewed"]
    for node_id in without:
        assert client.get(f"/api/nodes/{node_id}").json()["source_record"] is None
    assert with_source or without


def test_search_returns_known_nodes_with_their_state(client, tmp_path):
    from datetime import UTC, datetime

    from opo.api.app import get_search, get_store
    from opo.api.forecasts import ForecastStore
    from opo.api.search import SearchService
    from opo.config import get_settings
    from opo.models.embedder import HashEmbedder
    from opo.models.reranker import OverlapReranker
    from opo.retrieval.chunks import Chunk
    from opo.retrieval.index import ChunkIndex
    from opo.retrieval.search import SearchConfig, Searcher

    def chunk(node, root, text):
        return Chunk(f"claim:{node}", "claim", node, root, text, datetime(2026, 12, 1, tzinfo=UTC), {})

    embedder = HashEmbedder(128)
    index = ChunkIndex(tmp_path / "index", embedder)
    index.sync(
        [
            chunk("A.a", "A.a", "∀ n : ℕ, Nat.Prime n → 2 ≤ n"),
            chunk("A.a.R1.H2", "A.a", "∀ n : ℕ, Nat.Prime n → Odd n → 3 ≤ n"),
            chunk("gone", "gone", "∀ n : ℕ, Nat.Prime n → 1 ≤ n"),
        ]
    )
    searcher = Searcher(
        index, embedder, OverlapReranker(), SearchConfig(dense_k=10, keyword_k=10, rerank_k=3)
    )
    app.dependency_overrides[get_search] = lambda: SearchService(get_settings(), searcher)
    app.dependency_overrides[get_store] = lambda: ForecastStore(tmp_path / "none")
    r = client.get("/api/search", params={"q": "Nat.Prime n → 2 ≤ n", "rerank": True}).json()
    assert r["relation"] == "formalises" and r["reranked"] is True
    # A node the index knows but the warehouse does not is left out.
    assert [x["id"] for x in r["results"]] == ["A.a", "A.a.R1.H2"]
    first = r["results"][0]
    assert first["kind"] == "problem" and first["root"] == "A.a" and first["chance"] is None
    assert "Nat.Prime" in first["excerpt"] and "solved_at" in first
    assert client.get("/api/search", params={"q": "ab"}).status_code == 422
    assert client.get("/api/search", params={"q": "primes", "relation": "nonsense"}).status_code == 422


def test_similar_claims(client, tmp_path):
    import numpy as np

    from opo.api.app import get_store
    from opo.api.forecasts import ForecastStore
    from opo.predict.neighbours import Graph

    app.dependency_overrides[get_store] = lambda: ForecastStore(tmp_path)
    assert client.get("/api/nodes/A.a/similar").status_code == 404
    Graph(
        nodes=np.array(["A.a", "mo-1", "A.a.R1.H2"]),
        index=np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int32),
        similarity=np.array([[0.9, 0.7], [0.9, 0.6], [0.7, 0.6]], dtype=np.float32),
    ).save(tmp_path / "neighbours.npz")
    r = client.get("/api/nodes/A.a/similar").json()
    assert [(i["id"], round(i["similarity"], 2)) for i in r["items"]] == [("mo-1", 0.9), ("A.a.R1.H2", 0.7)]
    assert r["items"][0]["solved_at"] is not None and r["items"][1]["kind"] == "step"
    assert client.get("/api/nodes/mo-2/similar").json()["items"] == []


def test_triage_lists_last_open_hypotheses(forecasts):
    r = forecasts.get("/api/triage").json()
    # A.a has one reduction with two hypotheses, one proved: the other is the last one standing.
    assert r["total"] == 1
    item = r["items"][0]
    assert item["id"] == "A.a.R1.H2" and item["target"] == "A.a" and item["root"] == "A.a"
    assert item["closes_problem"] is True and item["hypotheses"] == 2 and item["chance"] == 0.4
    assert forecasts.get("/api/triage", params={"closes": "problem", "sort": "oldest"}).json()["total"] == 1
    assert forecasts.get("/api/triage", params={"sort": "nonsense"}).status_code == 422


def test_search_says_when_the_index_is_missing(client, tmp_path):
    from opo.api.app import get_search
    from opo.api.search import SearchService
    from opo.config import Settings

    settings = Settings(data_dir=tmp_path, embedder_model="hash")
    app.dependency_overrides[get_search] = lambda: SearchService(settings)
    r = client.get("/api/search", params={"q": "sum of two primes"})
    assert r.status_code == 503 and "opo index" in r.json()["detail"]


def test_focus_systems_get_their_own_chance(forecasts):
    r = forecasts.get("/api/forecasts/A.a").json()
    assert r["focus"]["names"] == ["Atlas-3"] and r["focus"]["share"] == 0.75
    assert [(h["days"], round(h["chance"], 4)) for h in r["focus"]["horizons"]] == [
        (1, 0.015),
        (3, 0.0375),
        (7, 0.09),
    ]
    items = forecasts.get("/api/problems", params={"sort": "focus"}).json()["items"]
    assert items[0]["id"] == "A.a" and abs(items[0]["chance"] - 0.09) < 1e-9
    # Sorted the ordinary way the chance is that of any system.
    assert forecasts.get("/api/problems", params={"sort": "likely"}).json()["items"][0]["chance"] == 0.12


def test_a_half_written_scoreboard_does_not_blank_the_board(forecasts, tmp_path):
    import os

    assert forecasts.get("/api/scoreboard").status_code == 200
    board = tmp_path / "scoreboard.json"
    good = board.read_text(encoding="utf-8")
    board.write_text(good[: len(good) // 2], encoding="utf-8")
    os.utime(board, (board.stat().st_atime, board.stat().st_mtime + 5))
    from opo.api.app import get_store

    store = app.dependency_overrides[get_store]()
    assert store.board() is None  # a fresh reader has nothing good to fall back on
    kept = type(store)(tmp_path)
    board.write_text(good, encoding="utf-8")
    assert kept.board()["systems_named"]["atlas-3"] == "Atlas-3"
    board.write_text("{", encoding="utf-8")
    os.utime(board, (board.stat().st_atime, board.stat().st_mtime + 10))
    assert kept.board()["systems_named"]["atlas-3"] == "Atlas-3"
    assert kept.node("A.a") is not None


def test_evidence_from_similar_claims(client, world, tmp_path):
    from datetime import UTC, datetime

    import numpy as np

    from opo.api.app import get_index, get_store
    from opo.api.forecasts import ForecastStore
    from opo.models.embedder import HashEmbedder
    from opo.predict.neighbours import Graph
    from opo.retrieval.chunks import Chunk
    from opo.retrieval.index import ChunkIndex

    app.dependency_overrides[get_store] = lambda: ForecastStore(tmp_path)
    app.dependency_overrides[get_index] = lambda: None
    empty = client.get("/api/nodes/A.a/evidence").json()
    assert empty == {"node": "A.a", "lemmas": [], "strategies": [], "reviews": []}

    Graph(
        nodes=np.array(["A.a", "mo-1", "mo-2"]),
        index=np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int32),
        similarity=np.array([[0.9, 0.7], [0.9, 0.6], [0.7, 0.6]], dtype=np.float32),
    ).save(tmp_path / "neighbours.npz")
    world.con.execute("DELETE FROM proof_uses")
    world.con.execute(
        "INSERT INTO proof_uses VALUES "
        "('mo-1', 'Nat.Prime.two_le'), ('mo-1', 'Finset.sum_comm'), ('mo-2', 'Nat.zero_le')"
    )

    def chunk(cid, kind, node, root, text, meta):
        return Chunk(cid, kind, node, root, text, datetime(2026, 12, 1, tzinfo=UTC), meta)

    embedder = HashEmbedder(128)
    ChunkIndex(tmp_path / "index", embedder).sync(
        [
            chunk("claim:A.a", "claim", "A.a", "A.a", "∀ n : ℕ, Nat.Prime n → 2 ≤ n", {}),
            chunk(
                "strategy:A.a.R1",
                "strategy",
                "A.a",
                "A.a",
                "Split on parity of the prime n.",
                {"hypotheses": 2},
            ),
            chunk(
                "strategy:mo-1.R1",
                "strategy",
                "mo-1",
                "mo-1",
                "Bound the prime n from below by 2.",
                {"hypotheses": 3},
            ),
            chunk(
                "review:maintainer:flagged:mo-1",
                "review",
                "mo-1",
                "mo-1",
                "Only primes n ≥ 2 are covered.",
                {"verdict": "flagged", "reviewer": "maintainer"},
            ),
        ]
    )
    app.dependency_overrides[get_index] = lambda: ChunkIndex.reader(tmp_path / "index", embedder.name)
    r = client.get("/api/nodes/A.a/evidence").json()
    # mo-1 is proved and close, mo-2 is open: only mo-1's proof counts.
    assert [(x["name"], x["proofs"], x["of"]) for x in r["lemmas"]] == [
        ("Finset.sum_comm", 1, 1),
        ("Nat.Prime.two_le", 1, 1),
    ]
    # The node's own tree is left out of what it is compared with.
    assert [(s["id"], s["hypotheses"]) for s in r["strategies"]] == [("mo-1", 3)]
    assert "Bound the prime" in r["strategies"][0]["text"] and r["strategies"][0]["solved_at"] is not None
    assert [(v["id"], v["verdict"], v["reviewer"]) for v in r["reviews"]] == [
        ("mo-1", "flagged", "maintainer")
    ]
    assert ChunkIndex.reader(tmp_path / "nowhere", embedder.name) is None


def test_finish_chances_are_served_from_beside_the_ledger(forecasts, tmp_path):
    import pandas as pd

    beside = pd.DataFrame(
        {
            "finish:atlas-3": [0.4, None],
            "finish:nova-2": [0.6, None],
            "id": ["A.a", "A.a.R1.H2"],
            "landmark": pd.Timestamp("2026-12-08", tz="UTC"),
        }
    )
    beside.to_parquet(tmp_path / "finish.parquet", index=False)
    r = forecasts.get("/api/forecasts/A.a").json()
    # The focus system comes first even though another has the higher chance.
    assert [(f["system"], f["focus"], round(f["chance"], 2)) for f in r["finish"]] == [
        ("atlas-3", True, 0.4),
        ("nova-2", False, 0.6),
    ]
    assert forecasts.get("/api/forecasts/A.a.R1.H2").json()["finish"] == []
    items = forecasts.get("/api/problems", params={"sort": "finish"}).json()["items"]
    assert items[0]["id"] == "A.a" and abs(items[0]["chance"] - 0.4) < 1e-6


def test_an_attempt_log_turns_finishing_into_solving_if_attempted(forecasts, tmp_path):
    import json

    import pandas as pd

    pd.DataFrame(
        {
            "finish:atlas-3": [0.4],
            "finish:nova-2": [0.6],
            "id": ["A.a"],
            "landmark": pd.Timestamp("2026-12-08", tz="UTC"),
        }
    ).to_parquet(tmp_path / "finish.parquet", index=False)
    before = forecasts.get("/api/forecasts/A.a").json()
    assert before["attempt_log"] is None and all(f["if_attempted"] is None for f in before["finish"])
    board = json.loads((tmp_path / "scoreboard.json").read_text(encoding="utf-8"))
    whole = {"attempts": 30, "submitted": 10, "solved": 3, "rate": 0.25, "low": 0.2, "high": 0.5}
    own = {"attempts": 20, "submitted": 10, "solved": 3, "rate": 0.5, "low": 0.3, "high": 0.7}
    board["attempts"] = {"all": whole, "systems": {"atlas-3": own}}
    (tmp_path / "scoreboard.json").write_text(json.dumps(board), encoding="utf-8")
    import os

    os.utime(tmp_path / "scoreboard.json", (1, (tmp_path / "scoreboard.json").stat().st_mtime + 5))
    r = forecasts.get("/api/forecasts/A.a").json()
    assert r["attempt_log"] == whole
    by = {f["system"]: f for f in r["finish"]}
    # A system the log knows well uses its own rate; the other falls back on the whole log.
    assert abs(by["atlas-3"]["if_attempted"] - 0.2) < 1e-6 and by["atlas-3"]["own_log"] is True
    assert abs(by["nova-2"]["if_attempted"] - 0.15) < 1e-6 and by["nova-2"]["own_log"] is False
    top = forecasts.get("/api/problems", params={"sort": "finish"}).json()["items"][0]
    assert top["id"] == "A.a" and abs(top["chance"] - 0.2) < 1e-6
