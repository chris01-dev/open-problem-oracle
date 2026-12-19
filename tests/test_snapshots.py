import json
from datetime import UTC, datetime

import httpx
import pytest

from opo.config import Settings
from opo.ingest.http import Fetcher
from opo.ingest.site import CATALOGUE, RETURNS, SOLVED, snapshot_site
from opo.ingest.snapshots import MANIFEST, SnapshotStore


def test_snapshot_roundtrip(tmp_path):
    store = SnapshotStore(tmp_path)
    at = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
    with store.new("demo", at=at) as snap:
        snap.add_bytes("a.json", b'{"x": 1}', "https://x.test/a")
        with snap.jsonl("rows.jsonl.gz", "https://x.test/rows") as sink:
            sink.write({"id": "p1", "title": "Erdős"})
            sink.write({"id": "p2"})
        snap.meta["note"] = "ok"
    got = store.latest("demo")
    assert got is not None
    assert got.created_at == at
    assert got.read_json("a.json") == {"x": 1}
    assert [r["id"] for r in got.iter_jsonl("rows.jsonl.gz")] == ["p1", "p2"]
    assert got.files["rows.jsonl.gz"].rows == 2
    assert got.manifest["meta"] == {"note": "ok"}
    assert got.verify() == []


def test_failed_snapshot_leaves_nothing(tmp_path):
    store = SnapshotStore(tmp_path)
    with pytest.raises(RuntimeError), store.new("demo") as snap:
        snap.add_bytes("a.json", b"{}", "https://x.test/a")
        raise RuntimeError("network died")
    assert store.history("demo") == []
    assert not any((tmp_path / "demo").iterdir())


def test_verify_detects_changes(tmp_path):
    store = SnapshotStore(tmp_path)
    with store.new("demo") as snap:
        snap.add_bytes("a.json", b'{"x": 1}', "https://x.test/a")
    got = store.latest("demo")
    (got.path / "a.json").write_bytes(b'{"x": 2}')
    assert got.verify() == ["a.json"]


def test_latest_is_newest(tmp_path):
    store = SnapshotStore(tmp_path)
    for day in (3, 1, 2):
        with store.new("demo", at=datetime(2026, 12, day, tzinfo=UTC)) as snap:
            snap.add_bytes("d.txt", str(day).encode(), "https://x.test/d")
    assert store.latest("demo").read_bytes("d.txt") == b"3"
    assert len(store.history("demo")) == 3
    assert store.sources() == ["demo"]


def _site(total: int):
    problems = [{"id": f"p{i}", "title": f"Problem {i}", "kind": "open"} for i in range(total)]

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/solved":
            return httpx.Response(200, json={"count": 1, "solved": [{"problem_id": "p1"}]})
        if path == "/api/research/returns":
            return httpx.Response(200, json={"rows": []})
        if path == "/api/problems":
            offset = int(request.url.params["offset"])
            limit = int(request.url.params["limit"])
            assert request.url.params["full"] == "1"
            return httpx.Response(
                200,
                json={
                    "total": total,
                    "upstream": {"commit": "abc"},
                    "items": problems[offset : offset + limit],
                },
            )
        return httpx.Response(404)

    return handler


def test_site_snapshot_pages_the_catalogue(tmp_path):
    settings = Settings(data_dir=tmp_path, catalogue_page_size=4, request_spacing=0.0)
    fetcher = Fetcher("test/0", spacing=0.0, client=httpx.Client(transport=httpx.MockTransport(_site(10))))
    seen = []
    snap = snapshot_site(
        settings, fetcher, SnapshotStore(settings.snapshots_dir), progress=lambda a, b: seen.append((a, b))
    )
    assert [r["id"] for r in snap.iter_jsonl(CATALOGUE)] == [f"p{i}" for i in range(10)]
    assert snap.read_json(SOLVED)["count"] == 1
    assert snap.read_json(RETURNS) == {"rows": []}
    assert snap.manifest["meta"] == {
        "catalogue_total": 10,
        "catalogue_rows": 10,
        "upstream": {"commit": "abc"},
    }
    assert seen[-1] == (10, 10)
    assert json.loads((snap.path / MANIFEST).read_text())["schema"] == "opo.snapshot.v1"
    assert snap.verify() == []


def test_library_snapshot(tmp_path):
    from opo.ingest.library import iter_declarations, snapshot_library

    index = {
        "declarations": {
            "Nat.Prime.two_le": {
                "kind": "theorem",
                "docLink": "./Mathlib/Data/Nat/Prime/Defs.html#Nat.Prime.two_le",
            },
            "Finset.sum_le_sum": {
                "kind": "theorem",
                "docLink": "./Mathlib/Algebra/Order/BigOperators.html#x",
            },
        },
        "modules": {"Mathlib.Data.Nat.Prime.Defs": {"importedBy": ["Mathlib.NumberTheory.Basic"]}},
    }
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json=index))
    settings = Settings(data_dir=tmp_path, library_index_url="https://docs.test/declaration-data.bmp")
    fetcher = Fetcher("test/0", spacing=0.0, client=httpx.Client(transport=transport))
    snap = snapshot_library(settings, fetcher, SnapshotStore(settings.snapshots_dir))
    rows = {r["name"]: r for r in iter_declarations(snap)}
    assert rows["Nat.Prime.two_le"] == {
        "name": "Nat.Prime.two_le",
        "kind": "theorem",
        "module": "Mathlib.Data.Nat.Prime.Defs",
    }
    assert snap.manifest["meta"] == {"declarations": 2, "modules": 1}


def test_erdos_status_rows(tmp_path):
    from opo.ingest.erdos import FILE, rows

    text = """
- number: "1"
  prize: "$500"
  informal_status: {state: "disproved", last_update: "2025-08-31"}
  formal_status: {state: "Lean", last_update: "2026-09-03"}
  formalized: {state: "yes", last_update: "2025-08-31"}
  forum: {posts: 6, proof_claims: 4}
  oeis: ["A276661"]
  tags: ["number theory"]
- number: "2"
  prize: "no"
  informal_status: {state: "open", last_update: 2025-08-31}
  formal_status: {state: "unformalized"}
  formalized: {state: "no"}
"""
    store = SnapshotStore(tmp_path)
    with store.new("erdos") as snap:
        snap.add_bytes(FILE, text.encode(), "u")
    one, two = rows(store.latest("erdos"))
    assert one["number"] == 1 and one["prize"] == "$500" and one["formalized"]
    assert (one["informal_state"], one["informal_updated"], one["formal_updated"]) == (
        "disproved",
        "2025-08-31",
        "2026-09-03",
    )
    assert (one["forum_posts"], one["proof_claims"], one["oeis"]) == (6, 4, ["A276661"])
    assert two["prize"] is None and not two["formalized"] and two["informal_updated"] == "2025-08-31"
