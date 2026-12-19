"""A learned correction to query embeddings.

The embedding model was not trained on this corpus, so the vector it gives a question does not sit quite
where the vectors of its answers sit. For each relation a linear map is fitted on earlier questions whose
answers are known, by ridge regression, so that a query vector moved by the map lands nearer its answers:

    q' = q + A q

Only queries are moved. Documents keep their vectors, so nothing has to be embedded again, and a map can
be refitted in seconds as new answered questions accumulate.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FILE = "query_maps.npz"
NOTES = "query_maps.json"


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def fit(queries: np.ndarray, answers: np.ndarray, ridge: float = 0.01) -> np.ndarray:
    """The matrix A that best carries each unit query vector to its answer's unit vector.

    ``queries`` and ``answers`` are aligned row by row; a query with several answers appears once for
    each. ``ridge`` is per training pair, so the strength of the pull toward "no change" does not depend
    on how many pairs there are.
    """
    q, d = _unit(queries), _unit(answers)
    gram = q.T @ q + ridge * len(q) * np.eye(q.shape[1], dtype=np.float32)
    return np.linalg.solve(gram, q.T @ (d - q)).T.astype(np.float32)


@dataclass
class QueryAdapter:
    maps: dict[str, np.ndarray] = field(default_factory=dict)
    # What the maps were fitted on: the cut-off day of the questions, and the number of pairs per relation.
    notes: dict = field(default_factory=dict)

    def apply(self, vector: np.ndarray, relation: str) -> np.ndarray:
        """The corrected query vector; unchanged for a relation without a map."""
        matrix = self.maps.get(relation)
        if matrix is None:
            return vector
        q = _unit(vector)
        return _unit(q + q @ matrix.T)

    def save(self, folder: Path) -> None:
        np.savez(folder / FILE, **self.maps)
        (folder / NOTES).write_text(json.dumps(self.notes, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "QueryAdapter | None":
        path = folder / FILE
        if not path.exists():
            return None
        notes = folder / NOTES
        with np.load(path, allow_pickle=False) as z:
            maps = {name: z[name] for name in z.files}
        return cls(maps, json.loads(notes.read_text(encoding="utf-8")) if notes.exists() else {})


def train(
    embed,
    vectors_of,
    questions: dict[str, Sequence],
    ridge: float = 0.01,
    min_pairs: int = 200,
) -> QueryAdapter:
    """Fit one map per relation.

    ``embed(texts, relation)`` returns query vectors; ``vectors_of(ids)`` returns the stored vectors of
    chunk ids, as a dict. ``questions`` holds, per relation, questions with ``text`` and ``relevant``.
    A relation with fewer than ``min_pairs`` usable pairs gets no map.
    """
    adapter = QueryAdapter()
    for relation, asked in questions.items():
        if not asked:
            continue
        encoded = np.asarray(embed([q.text for q in asked], relation), dtype=np.float32)
        stored = vectors_of(sorted({r for q in asked for r in q.relevant}))
        rows, targets = [], []
        for vector, question in zip(encoded, asked, strict=True):
            for answer in question.relevant:
                if answer in stored:
                    rows.append(vector)
                    targets.append(stored[answer])
        adapter.notes.setdefault("pairs", {})[relation] = len(rows)
        if len(rows) >= min_pairs:
            adapter.maps[relation] = fit(np.array(rows), np.array(targets), ridge)
    return adapter
