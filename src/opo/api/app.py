from collections.abc import Iterator

import duckdb
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from opo import __version__
from opo.api import queries
from opo.config import get_settings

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
    sort: str = Query("recent", pattern="^(recent|active|title|steps)$"),
    limit: int = Query(30, ge=1, le=200),
    offset: int = Query(0, ge=0),
    con: duckdb.DuckDBPyConnection = Depends(get_con),
) -> dict:
    return queries.list_problems(con, q, kind, source, field, state, sort, limit, offset)


@app.get("/api/nodes/{node_id:path}/tree")
def node_tree(node_id: str, con: duckdb.DuckDBPyConnection = Depends(get_con)) -> dict:
    found = queries.node(con, node_id)
    if found is None:
        raise HTTPException(404, "No such node.")
    return {"root": found["root"], "nodes": queries.tree(con, found["root"])}


@app.get("/api/nodes/{node_id:path}/events")
def node_events(node_id: str, con: duckdb.DuckDBPyConnection = Depends(get_con)) -> dict:
    return {"node": node_id, "events": queries.events(con, node_id)}


@app.get("/api/nodes/{node_id:path}")
def node(node_id: str, con: duckdb.DuckDBPyConnection = Depends(get_con)) -> dict:
    found = queries.node(con, node_id)
    if found is None:
        raise HTTPException(404, "No such node.")
    return found
