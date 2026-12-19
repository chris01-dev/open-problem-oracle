"""The search index: chunks with their vectors and keyword tokens in one embedded store.

Dense and keyword search share one table, so both can be restricted with the same filter: which kinds of
chunk to return and, above all, the moment the search pretends to be made at. A chunk whose start is unknown
is stored with a start far in the future and therefore never shows up in a search about the past.
"""

import json
import logging
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lancedb
import numpy as np
import pyarrow as pa

from opo.models.embedder import Embedder
from opo.retrieval.chunks import Chunk, tokenize

log = logging.getLogger(__name__)

TABLE = "chunks"
NEVER = 9_999_999_999  # seconds since the epoch; stands for "start unknown"
ANN_THRESHOLD = 20_000
_PLAIN = re.compile(r"[A-Za-z0-9_']+|[^\x00-\x7f]")


@dataclass(frozen=True)
class Hit:
    id: str
    kind: str
    node: str
    root: str
    text: str
    score: float
    valid_from: datetime | None
    meta: dict[str, Any]


def _epoch(t: datetime | str | None) -> int:
    if t is None:
        return NEVER
    if isinstance(t, str):
        t = datetime.fromisoformat(t.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=UTC)
    return int(t.timestamp())


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()


def index_folder(root: Path, embedder_name: str) -> Path:
    """Where the index built with a given embedding model lives."""
    return root / _slug(embedder_name)


def keyword_query(text: str, limit: int = 64) -> str:
    """Query terms for the keyword index: the same tokens as documents, minus ASCII punctuation."""
    terms = [t for t in tokenize(text) if _PLAIN.fullmatch(t)]
    seen: dict[str, None] = {}
    for t in terms:
        seen.setdefault(t, None)
    return " ".join(list(seen)[:limit])


@dataclass(frozen=True)
class _Stored:
    """Stands in for the embedding model when an index is only read by vectors it already holds."""

    name: str
    dim: int


class ChunkIndex:
    @classmethod
    def reader(cls, root: Path, embedder_name: str) -> "ChunkIndex | None":
        """Open an existing index without loading its embedding model; nothing if it was never built."""
        path = index_folder(root, embedder_name)
        if not path.exists():
            return None
        db = lancedb.connect(str(path))
        if TABLE not in db.table_names():
            return None
        dim = db.open_table(TABLE).schema.field("vector").type.list_size
        return cls(root, _Stored(embedder_name, dim))

    def __init__(self, root: Path, embedder: Embedder) -> None:
        self.embedder = embedder
        self.path = index_folder(root, embedder.name)
        self.path.mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(str(self.path))
        self._schema = pa.schema(
            [
                ("id", pa.string()),
                ("kind", pa.string()),
                ("node", pa.string()),
                ("root", pa.string()),
                ("text", pa.string()),
                ("tokens", pa.string()),
                ("digest", pa.string()),
                ("valid_ts", pa.int64()),
                ("meta", pa.string()),
                ("vector", pa.list_(pa.float32(), embedder.dim)),
            ]
        )

    # ---- writing -------------------------------------------------------------------------------------

    def _table(self, create: bool = False):
        if TABLE in self._db.table_names():
            return self._db.open_table(TABLE)
        return self._db.create_table(TABLE, schema=self._schema) if create else None

    def held(self) -> dict[str, tuple[str, int, str]]:
        """id -> (text digest, start, metadata) of every stored chunk."""
        table = self._table()
        if table is None:
            return {}
        data = table.search().select(["id", "digest", "valid_ts", "meta"]).limit(None).to_arrow()
        cols = [data[c].to_pylist() for c in ("id", "digest", "valid_ts", "meta")]
        return {i: (d, t, m) for i, d, t, m in zip(*cols, strict=True)}

    def sync(
        self,
        chunks: Iterable[Chunk],
        batch: int = 256,
        progress: Callable[[int, int], None] | None = None,
        kinds: Sequence[str] | None = None,
    ) -> dict[str, int]:
        """Make the index hold exactly these chunks.

        Only chunks whose text is new or changed are embedded. A chunk whose text is the same but whose
        start or metadata moved (a merge was dated later on, say) keeps its vector and is rewritten.
        With ``kinds`` the run is about those kinds only: chunks of every other kind are left as they are.
        """
        held = self.held()
        if kinds is not None:
            held = {i: v for i, v in held.items() if i.split(":", 1)[0] in set(kinds)}
        wanted: dict[str, Chunk] = {c.id: c for c in chunks}
        rows_of = {i: c.row() for i, c in wanted.items()}
        for row in rows_of.values():
            row["valid_ts"] = _epoch(row.pop("valid_from"))

        gone = [i for i in held if i not in wanted]
        fresh = [c for i, c in wanted.items() if i not in held or held[i][0] != c.digest]
        moved = [
            i
            for i, row in rows_of.items()
            if i in held and held[i][0] == row["digest"] and held[i][1:] != (row["valid_ts"], row["meta"])
        ]
        table = self._table(create=True)

        def id_list(ids: Sequence[str]) -> str:
            return ", ".join("'" + i.replace("'", "''") + "'" for i in ids)

        kept_vectors: dict[str, Any] = {}
        for start in range(0, len(moved), 2000):
            part = moved[start : start + 2000]
            data = (
                table.search()
                .where(f"id IN ({id_list(part)})")
                .select(["id", "vector"])
                .limit(None)
                .to_arrow()
            )
            kept_vectors.update(zip(data["id"].to_pylist(), data["vector"].to_pylist(), strict=True))
        stale = gone + [c.id for c in fresh if c.id in held] + moved
        for start in range(0, len(stale), 2000):
            table.delete(f"id IN ({id_list(stale[start : start + 2000])})")
        if moved:
            rows = [{**rows_of[i], "vector": kept_vectors[i]} for i in moved]
            for start in range(0, len(rows), 5000):
                table.add(pa.Table.from_pylist(rows[start : start + 5000], schema=self._schema))

        # Long texts first: batches of similar length waste less padding.
        fresh.sort(key=lambda c: -len(c.text))
        done = 0
        for start in range(0, len(fresh), batch):
            part = fresh[start : start + batch]
            vectors = self.embedder.encode_documents([c.text for c in part])
            rows = [
                {**rows_of[c.id], "vector": v.astype(np.float32)} for c, v in zip(part, vectors, strict=True)
            ]
            table.add(pa.Table.from_pylist(rows, schema=self._schema))
            done += len(part)
            if progress:
                progress(done, len(fresh))
        if stale or fresh:
            self._reindex(table)
        return {"chunks": len(wanted), "embedded": len(fresh), "moved": len(moved), "removed": len(gone)}

    def _reindex(self, table) -> None:
        table.optimize()
        table.create_fts_index(
            "tokens",
            base_tokenizer="whitespace",
            lower_case=False,
            stem=False,
            remove_stop_words=False,
            replace=True,
        )
        if table.count_rows() >= ANN_THRESHOLD:
            table.create_index(
                metric="cosine", vector_column_name="vector", index_type="IVF_HNSW_SQ", replace=True
            )

    def count(self) -> int:
        table = self._table()
        return table.count_rows() if table is not None else 0

    # ---- reading -------------------------------------------------------------------------------------

    @staticmethod
    def _where(
        kinds: Sequence[str] | None, as_of: datetime | str | None, exclude_root: str | None
    ) -> str | None:
        parts = []
        if kinds:
            parts.append("kind IN (" + ", ".join(f"'{k}'" for k in kinds) + ")")
        if as_of is not None:
            parts.append(f"valid_ts <= {_epoch(as_of)}")
        if exclude_root is not None:
            parts.append("root != '" + exclude_root.replace("'", "''") + "'")
        return " AND ".join(parts) or None

    @staticmethod
    def _hits(rows: list[dict[str, Any]], score_key: str, sign: float) -> list[Hit]:
        out = []
        for r in rows:
            ts = r["valid_ts"]
            out.append(
                Hit(
                    id=r["id"],
                    kind=r["kind"],
                    node=r["node"],
                    root=r["root"],
                    text=r["text"],
                    score=sign * float(r[score_key]),
                    valid_from=None if ts >= NEVER else datetime.fromtimestamp(ts, UTC),
                    meta=json.loads(r["meta"]),
                )
            )
        return out

    def vectors(self, ids: Sequence[str]) -> dict[str, np.ndarray]:
        """Stored vectors of the given chunk ids; ids the index does not hold are left out."""
        table = self._table()
        out: dict[str, np.ndarray] = {}
        if table is None:
            return out
        ids = list(ids)
        for start in range(0, len(ids), 2000):
            part = ", ".join("'" + i.replace("'", "''") + "'" for i in ids[start : start + 2000])
            data = table.search().where(f"id IN ({part})").select(["id", "vector"]).limit(None).to_arrow()
            for i, v in zip(data["id"].to_pylist(), data["vector"].to_pylist(), strict=True):
                out[i] = np.asarray(v, dtype=np.float32)
        return out

    def texts(self, ids: Sequence[str]) -> dict[str, str]:
        """Stored text of the given chunk ids; ids the index does not hold are left out."""
        table = self._table()
        out: dict[str, str] = {}
        if table is None:
            return out
        ids = list(ids)
        for start in range(0, len(ids), 2000):
            part = ", ".join("'" + i.replace("'", "''") + "'" for i in ids[start : start + 2000])
            data = table.search().where(f"id IN ({part})").select(["id", "text"]).limit(None).to_arrow()
            out.update(zip(data["id"].to_pylist(), data["text"].to_pylist(), strict=True))
        return out

    def search_dense(
        self,
        vector: np.ndarray,
        k: int = 50,
        kinds: Sequence[str] | None = None,
        as_of: datetime | str | None = None,
        exclude_root: str | None = None,
    ) -> list[Hit]:
        """Nearest chunks by cosine similarity (score is the similarity, higher is closer)."""
        table = self._table()
        if table is None:
            return []
        q = table.search(np.asarray(vector, dtype=np.float32)).metric("cosine").limit(k)
        where = self._where(kinds, as_of, exclude_root)
        if where:
            q = q.where(where, prefilter=True)
        rows = q.to_list()
        for r in rows:
            r["_similarity"] = 1.0 - float(r["_distance"])
        return self._hits(rows, "_similarity", 1.0)

    def search_keywords(
        self,
        text: str,
        k: int = 50,
        kinds: Sequence[str] | None = None,
        as_of: datetime | str | None = None,
        exclude_root: str | None = None,
    ) -> list[Hit]:
        """Best keyword matches (BM25 over identifier-aware tokens)."""
        table = self._table()
        query = keyword_query(text)
        if table is None or not query:
            return []
        q = table.search(query, query_type="fts", fts_columns="tokens").limit(k)
        where = self._where(kinds, as_of, exclude_root)
        if where:
            q = q.where(where, prefilter=True)
        return self._hits(q.to_list(), "_score", 1.0)
