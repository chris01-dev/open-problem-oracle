from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import duckdb
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from opo import __version__
from opo.api import queries
from opo.api.forecasts import ForecastStore
from opo.api.search import SearchService, SearchUnavailable
from opo.config import get_settings
from opo.retrieval.index import ChunkIndex

app = FastAPI(title="Open-problem oracle", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def get_con() -> Iterator[duckdb.DuckDBPyConnection]:
    """A read-only connection for one request. A build in progress holds the file; say so plainly."""
    path = get_settings().warehouse_path
    if not path.exists():
        raise HTTPException(503, "The warehouse has not been built yet: run `opo build`.")
    try:
        con = duckdb.connect(str(path), read_only=True)
    except duckdb.IOException as e:
        raise HTTPException(503, "The warehouse is being rebuilt; try again shortly.") from e
    try:
        con.execute("SET TimeZone = 'UTC'")
        yield con
    finally:
        con.close()


@lru_cache(maxsize=2)
def _store(folder: Path) -> ForecastStore:
    return ForecastStore(folder)


def get_store() -> ForecastStore:
    return _store(get_settings().forecasts_dir)


@lru_cache(maxsize=1)
def _search_service() -> SearchService:
    return SearchService(get_settings())


def get_search() -> SearchService:
    return _search_service()


@lru_cache(maxsize=1)
def _index_reader() -> ChunkIndex | None:
    s = get_settings()
    return ChunkIndex.reader(s.index_dir, s.embedder_model)


def get_index() -> ChunkIndex | None:
    return _index_reader()


EVIDENCE_TEXT = 700


def _with_facts(items: list[dict], con: duckdb.DuckDBPyConnection, store: ForecastStore) -> list[dict]:
    """Add title, state and the latest solve chance to results that carry a node id."""
    facts = queries.brief(con, [i["id"] for i in items])
    chances = store.chances()
    known = dict(zip(chances["id"], chances["chance"], strict=True)) if chances is not None else {}
    return [{**i, **facts.get(i["id"], {}), "chance": known.get(i["id"])} for i in items if i["id"] in facts]


@app.get("/api/health")
def health() -> dict:
    s = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "warehouse": s.warehouse_path.exists(),
        "index": s.index_dir.exists() and any(s.index_dir.iterdir()),
    }


@app.get("/api/status")
def status(con: duckdb.DuckDBPyConnection = Depends(get_con)) -> dict:
    return queries.status(con)


@app.get("/api/facets")
def facets(con: duckdb.DuckDBPyConnection = Depends(get_con)) -> dict:
    return queries.facets(con)


@app.get("/api/problems")
def problems(
    q: str | None = None,
    kind: str | None = None,
    source: str | None = None,
    field: str | None = None,
    state: str | None = Query(None, pattern="^(open|solved|no_target)$"),
    sort: str = Query("recent", pattern="^(recent|active|title|steps|likely|focus|finish)$"),
    limit: int = Query(30, ge=1, le=200),
    offset: int = Query(0, ge=0),
    con: duckdb.DuckDBPyConnection = Depends(get_con),
    store: ForecastStore = Depends(get_store),
) -> dict:
    chances = store.finish_chances() if sort == "finish" else store.chances(focus=sort == "focus")
    return queries.list_problems(con, q, kind, source, field, state, sort, limit, offset, chances)


@app.get("/api/triage")
def triage(
    closes: str = Query("any", pattern="^(any|problem)$"),
    sort: str = Query("likely", pattern="^(likely|unlikely|oldest)$"),
    limit: int = Query(30, ge=1, le=200),
    offset: int = Query(0, ge=0),
    con: duckdb.DuckDBPyConnection = Depends(get_con),
    store: ForecastStore = Depends(get_store),
) -> dict:
    return queries.triage(con, store.chances(), closes, sort, limit, offset)


@app.get("/api/scoreboard")
def scoreboard(store: ForecastStore = Depends(get_store)) -> dict:
    board = store.board()
    if board is None:
        raise HTTPException(404, "No forecasts have been scored yet: run `opo forecast`.")
    return board


@app.get("/api/forecasts/{node_id:path}")
def forecast(node_id: str, store: ForecastStore = Depends(get_store)) -> dict:
    found = store.node(node_id)
    if found is None:
        raise HTTPException(404, "No forecast for this node: it is solved, has no formal target, or is new.")
    return found


@app.get("/api/nodes/{node_id:path}/tree")
def node_tree(
    node_id: str,
    con: duckdb.DuckDBPyConnection = Depends(get_con),
    store: ForecastStore = Depends(get_store),
) -> dict:
    found = queries.node(con, node_id)
    if found is None:
        raise HTTPException(404, "No such node.")
    out = queries.tree(con, found["root"], under=node_id)
    chances = store.chances()
    if chances is not None:
        known = dict(zip(chances["id"], chances["chance"], strict=True))
        for item in out.get("nodes", []):
            item["chance"] = known.get(item["id"])
    return out


@app.get("/api/search")
def search(
    q: str = Query(min_length=3, max_length=4000),
    relation: str = Query("formalises", pattern="^(formalises|reduces_to|same_methods)$"),
    rerank: bool = False,
    limit: int = Query(10, ge=1, le=50),
    con: duckdb.DuckDBPyConnection = Depends(get_con),
    service: SearchService = Depends(get_search),
    store: ForecastStore = Depends(get_store),
) -> dict:
    try:
        found = service.search(q, relation, limit, rerank)
    except SearchUnavailable as e:
        raise HTTPException(503, str(e)) from e
    found["results"] = _with_facts(found["results"], con, store)
    return found


@app.get("/api/nodes/{node_id:path}/similar")
def node_similar(
    node_id: str,
    limit: int = Query(8, ge=1, le=32),
    con: duckdb.DuckDBPyConnection = Depends(get_con),
    store: ForecastStore = Depends(get_store),
) -> dict:
    near = store.similar(node_id, limit)
    if near is None:
        raise HTTPException(404, "Similar claims have not been linked yet: run `opo neighbours`.")
    return {"node": node_id, "items": _with_facts(near, con, store)}


@app.get("/api/nodes/{node_id:path}/evidence")
def node_evidence(
    node_id: str,
    con: duckdb.DuckDBPyConnection = Depends(get_con),
    store: ForecastStore = Depends(get_store),
    index: ChunkIndex | None = Depends(get_index),
) -> dict:
    """What the record holds about claims like this one: lemmas their proofs cited, how they were
    reduced, and what reviewers said of them. Read from stored vectors; no model runs."""
    near = store.similar(node_id, 32) or []
    facts = queries.brief(con, [n["id"] for n in near])
    proved = [(n["id"], n["similarity"]) for n in near if (facts.get(n["id"]) or {}).get("solved_at")]
    out: dict = {"node": node_id, "lemmas": queries.lemmas(con, proved), "strategies": [], "reviews": []}
    own = index.vectors([f"claim:{node_id}"]).get(f"claim:{node_id}") if index is not None else None
    if own is None:
        return out
    root = (queries.brief(con, [node_id]).get(node_id) or {}).get("root")
    for kind, key in (("strategy", "strategies"), ("review", "reviews")):
        items = [
            {
                "id": hit.node,
                "similarity": hit.score,
                "text": hit.text[:EVIDENCE_TEXT] + ("…" if len(hit.text) > EVIDENCE_TEXT else ""),
                **{k: v for k, v in hit.meta.items() if k in ("verdict", "reviewer", "hypotheses")},
            }
            for hit in index.search_dense(own, 6, kinds=[kind], exclude_root=root)
        ]
        out[key] = _with_facts(items, con, store)
    return out


@app.get("/api/nodes/{node_id:path}/events")
def node_events(node_id: str, con: duckdb.DuckDBPyConnection = Depends(get_con)) -> dict:
    return {"node": node_id, "events": queries.events(con, node_id)}


@app.get("/api/nodes/{node_id:path}")
def node(node_id: str, con: duckdb.DuckDBPyConnection = Depends(get_con)) -> dict:
    found = queries.node(con, node_id)
    if found is None:
        raise HTTPException(404, "No such node.")
    return found
