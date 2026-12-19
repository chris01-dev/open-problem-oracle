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


def keyword_query(text: str, limit: int = 64) -> str:
    """Query terms for the keyword index: the same tokens as documents, minus ASCII punctuation."""
    terms = [t for t in tokenize(text) if _PLAIN.fullmatch(t)]
    seen: dict[str, None] = {}
    for t in terms:
        seen.setdefault(t, None)
    return " ".join(list(seen)[:limit])


class ChunkIndex:
    def __init__(self, root: Path, embedder: Embedder) -> None:
        self.embedder = embedder
        self.path = root / _slug(embedder.name)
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

    def digests(self) -> dict[str, str]:
        table = self._table()
        if table is None:
            return {}
        data = table.search().select(["id", "digest"]).limit(None).to_arrow()
        return dict(zip(data["id"].to_pylist(), data["digest"].to_pylist(), strict=True))

    def sync(
        self,
        chunks: Iterable[Chunk],
        batch: int = 256,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, int]:
        """Make the index hold exactly these chunks, embedding only the ones whose text is new or changed."""
        held = self.digests()
        wanted: dict[str, Chunk] = {c.id: c for c in chunks}
        stale = [i for i in held if i not in wanted or wanted[i].digest != held[i]]
        fresh = [c for c in wanted.values() if held.get(c.id) != c.digest]
        table = self._table(create=True)
        for start in range(0, len(stale), 2000):
            ids = ", ".join("'" + i.replace("'", "''") + "'" for i in stale[start : start + 2000])
            table.delete(f"id IN ({ids})")
        # Long texts first: batches of similar length waste less padding.
        fresh.sort(key=lambda c: -len(c.text))
        done = 0
        for start in range(0, len(fresh), batch):
            part = fresh[start : start + batch]
            vectors = self.embedder.encode_documents([c.text for c in part])
            rows = []
            for c, v in zip(part, vectors, strict=True):
                row = c.row()
                row["valid_ts"] = _epoch(row.pop("valid_from"))
                row["vector"] = v.astype(np.float32)
                rows.append(row)
            table.add(pa.Table.from_pylist(rows, schema=self._schema))
            done += len(part)
            if progress:
                progress(done, len(fresh))
        if stale or fresh:
            self._reindex(table)
        return {"chunks": len(wanted), "embedded": len(fresh), "removed": len(stale)}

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
