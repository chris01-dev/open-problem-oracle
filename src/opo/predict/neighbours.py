"""Evidence from similar claims.

Every formal claim has an embedding in the search index. This module links each claim to its nearest
claims once, and then answers, as of any moment, how those neighbours were doing: how many existed, how
many had been proved and how quickly, how many had been open for long, how many had been flagged as
mis-stated. Each answer uses only what was true at that moment, so the columns can be used as features in
a forecast made then.
"""

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from opo.store.warehouse import Warehouse

K = 32
PREFIX = "nb_"
HOUR = np.timedelta64(1, "h")
FAR = np.datetime64("2262-01-01", "ns")  # stands for "has not happened"


@dataclass
class Graph:
    nodes: np.ndarray  # node ids, one per claim
    index: np.ndarray  # (n, k) positions of each claim's nearest claims, nearest first
    similarity: np.ndarray  # (n, k) cosine similarity to each of them

    def save(self, path: Path) -> None:
        np.savez_compressed(path, nodes=self.nodes, index=self.index, similarity=self.similarity)

    @classmethod
    def load(cls, path: Path) -> "Graph":
        with np.load(path, allow_pickle=False) as z:
            return cls(z["nodes"], z["index"], z["similarity"])


def nearest(vectors: np.ndarray, k: int = K, block: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` most similar other rows of each row, by cosine similarity. Uses a GPU when one is there."""
    n = len(vectors)
    k = min(k, n - 1)
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    index, similarity = np.zeros((n, k), np.int32), np.zeros((n, k), np.float32)
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        torch, device = None, "cpu"
    if torch is not None:
        whole = torch.from_numpy(unit.astype(np.float32)).to(device)
        for start in range(0, n, block):
            scores = whole[start : start + block] @ whole.T
            rows = torch.arange(scores.shape[0], device=device)
            scores[rows, rows + start] = -2.0
            top = torch.topk(scores, k, dim=1)
            index[start : start + block] = top.indices.cpu().numpy()
            similarity[start : start + block] = top.values.cpu().numpy()
        return index, similarity
    for start in range(0, n, block):
        scores = unit[start : start + block] @ unit.T
        rows = np.arange(scores.shape[0])
        scores[rows, rows + start] = -2.0
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
        index[start : start + block] = np.take_along_axis(part, order, axis=1)
        similarity[start : start + block] = np.take_along_axis(scores, index[start : start + block], axis=1)
    return index, similarity


def read_claim_vectors(index_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Node ids and embeddings of every claim in a search index folder."""
    import lancedb

    table = lancedb.connect(str(index_dir)).open_table("chunks")
    data = table.search().where("kind = 'claim'").select(["node", "vector"]).limit(50_000_000).to_arrow()
    nodes = np.array(data.column("node").to_pylist())
    column = data.column("vector").combine_chunks()
    vectors = column.flatten().to_numpy(zero_copy_only=False).reshape(len(nodes), -1).astype(np.float32)
    _, first = np.unique(nodes, return_index=True)
    first.sort()
    return nodes[first], vectors[first]


def build_graph(index_dir: Path, k: int = K) -> Graph:
    nodes, vectors = read_claim_vectors(index_dir)
    index, similarity = nearest(vectors, k)
    return Graph(nodes, index, similarity)


@dataclass
class History:
    """When each claim's node could first be worked on, when it fell, and when it was flagged, if ever."""

    target_at: np.ndarray
    solved_at: np.ndarray
    flagged_at: np.ndarray
    root: np.ndarray
    # When a review found the result new, or already known; never, where no review said so.
    confirmed_at: np.ndarray | None = None
    known_at: np.ndarray | None = None


def _stamps(series: pd.Series) -> np.ndarray:
    values = pd.to_datetime(series, utc=True).dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    return np.where(np.isnat(values), FAR, values)


def history(graph: Graph, nodes: pd.DataFrame, reviews: pd.DataFrame) -> History:
    """Line node facts up with the graph.

    ``nodes``: id, root, target_at, solved_at. ``reviews``: node, at, and optionally verdict (flagged,
    confirmed or known); without a verdict column every row counts as flagged.
    """
    facts = nodes.drop_duplicates("id").set_index("id").reindex(graph.nodes)
    if "verdict" not in reviews:
        reviews = reviews.assign(verdict="flagged")

    def first(verdict: str) -> np.ndarray:
        mine = reviews[reviews["verdict"] == verdict]
        if mine.empty:
            return np.full(len(graph.nodes), FAR)
        when = pd.to_datetime(mine["at"], utc=True).groupby(mine["node"]).min()
        return _stamps(pd.Series(graph.nodes).map(when))

    return History(
        target_at=_stamps(facts["target_at"]),
        solved_at=_stamps(facts["solved_at"]),
        flagged_at=first("flagged"),
        root=facts["root"].fillna("").to_numpy(dtype=object),
        confirmed_at=first("confirmed"),
        known_at=first("known"),
    )


def read_history(w: Warehouse, graph: Graph) -> History:
    nodes = w.con.execute("SELECT id, root, target_at, solved_at FROM nodes").df()
    # A review dated on a day is taken as known from the end of that day.
    reviews = w.con.execute(
        "SELECT node, verdict, reviewed_on::TIMESTAMPTZ + INTERVAL 1 DAY AS at FROM reviews "
        "WHERE verdict IN ('flagged', 'confirmed', 'known') AND reviewed_on IS NOT NULL"
    ).df()
    return history(graph, nodes, reviews)


COLUMNS = (
    "known",
    "solved",
    "solved_weighted",
    "solved_recently",
    "long_open",
    "flagged",
    "confirmed",
    "known_result",
    "reviewed",
    "hours_to_solve",
    "nearest",
    "nearest_solved",
    "own_tree",
)


def features(graph: Graph, past: History, rows: pd.DataFrame) -> pd.DataFrame:
    """Neighbour columns for rows (id, landmark), each read as of its own landmark.

    Rows whose node has no claim in the index get empty values.
    """
    position = pd.Series(np.arange(len(graph.nodes)), index=graph.nodes)
    out = pd.DataFrame(np.nan, index=rows.index, columns=[PREFIX + c for c in COLUMNS], dtype="float32")
    for landmark, group in rows.groupby("landmark"):
        at = rows.loc[group.index, "id"].map(position)
        have = at.notna().to_numpy()
        if not have.any():
            continue
        me = at[have].to_numpy(dtype=np.int64)
        near, sim = graph.index[me], graph.similarity[me].astype(np.float64)
        t = np.datetime64(pd.Timestamp(landmark).tz_convert("UTC").tz_localize(None), "ns")
        known = past.target_at[near] <= t
        solved = known & (past.solved_at[near] <= t)
        recent = solved & (past.solved_at[near] > t - 72 * HOUR)
        long_open = known & ~solved & (past.target_at[near] <= t - 168 * HOUR)
        flagged = solved & (past.flagged_at[near] <= t)
        nothing = np.zeros_like(solved)
        confirmed = solved & (past.confirmed_at[near] <= t) if past.confirmed_at is not None else nothing
        was_known = solved & (past.known_at[near] <= t) if past.known_at is not None else nothing
        reviewed = flagged | confirmed | was_known
        count = np.maximum(known.sum(1), 1)
        weight = np.where(known, sim, 0.0)
        took = (past.solved_at[near] - past.target_at[near]) / HOUR
        took = np.where(solved, np.maximum(took.astype(np.float64), 0.0), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a row with no proved neighbour has no median
            typical = np.nanmedian(took, axis=1)
        first = np.where(known.any(1), known.argmax(1), 0)
        pick = np.arange(len(me))
        block = np.column_stack(
            [
                known.sum(1),
                solved.sum(1) / count,
                (weight * solved).sum(1) / np.maximum(weight.sum(1), 1e-9),
                recent.sum(1) / count,
                long_open.sum(1) / count,
                flagged.sum(1) / np.maximum(solved.sum(1), 1),
                confirmed.sum(1) / np.maximum(solved.sum(1), 1),
                was_known.sum(1) / np.maximum(solved.sum(1), 1),
                reviewed.sum(1),
                np.log1p(typical),
                np.where(known.any(1), sim[pick, first], np.nan),
                np.where(known.any(1), solved[pick, first], np.nan),
                (known & (past.root[near] == past.root[me][:, None])).sum(1) / count,
            ]
        )
        out.loc[group.index[have], :] = block.astype(np.float32)
    return out
