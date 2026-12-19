"""Labelled retrieval questions drawn from the warehouse, with no human judging involved.

    formalises   an informal statement  ->  the formal claim written for it
    reduces_to   a claim                ->  the hypotheses that accepted reductions split it into

Each question keeps the moment its answer came into being. Questions are split forward in time: tuning
uses the earlier ones and reported numbers come from the later ones, so a setting cannot be chosen by
looking at what it is scored on.
"""

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from opo.retrieval.metrics import Estimate, evaluate
from opo.retrieval.search import Searcher
from opo.store.warehouse import Warehouse

MIN_INFORMAL = 60


@dataclass(frozen=True)
class Question:
    id: str
    relation: str
    text: str
    relevant: frozenset[str]
    group: str
    at: datetime | None
    exclude: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ("claim",)


def _pick(rows: list, limit: int | None, seed: int) -> list:
    """A reproducible sample: order by a hash of the id, not by a random generator's state."""
    if limit is None or len(rows) <= limit:
        return rows
    keyed = sorted(rows, key=lambda r: hashlib.sha1(f"{seed}:{r[0]}".encode()).hexdigest())
    return keyed[:limit]


def formalises(w: Warehouse, limit: int | None = None, seed: int = 0) -> list[Question]:
    rows = w.con.execute(
        """
        SELECT p.id, p.statement, n.root, n.target_at
        FROM problems p JOIN statements s ON s.node = p.id JOIN nodes n ON n.id = p.id
        WHERE length(p.statement) >= ? AND n.claim IS NOT NULL AND n.claim <> ''
        ORDER BY p.id
        """,
        [MIN_INFORMAL],
    ).fetchall()
    return [
        Question(f"formalises:{pid}", "formalises", text, frozenset({f"claim:{pid}"}), root, at)
        for pid, text, root, at in _pick(rows, limit, seed)
    ]


def reduces_to(w: Warehouse, limit: int | None = None, seed: int = 0) -> list[Question]:
    from opo.retrieval.chunks import build_chunks

    claims = {c.node: c.text for c in build_chunks(w) if c.kind == "claim"}
    rows = w.con.execute(
        """
        SELECT h.target, n.root, min(m.merged_at), list(h.id ORDER BY h.id)
        FROM hypotheses h
        JOIN nodes n ON n.id = h.target
        LEFT JOIN (
            SELECT node, min(merged_at) AS merged_at FROM merges WHERE kind = 'reduction' GROUP BY node
        ) m ON m.node = h.reduction
        GROUP BY h.target, n.root
        ORDER BY h.target
        """
    ).fetchall()
    rows = [r for r in rows if r[0] in claims]
    out = []
    for target, root, at, steps in _pick(rows, limit, seed):
        relevant = frozenset(f"claim:{s}" for s in steps if s in claims)
        if relevant:
            out.append(
                Question(
                    f"reduces_to:{target}",
                    "reduces_to",
                    claims[target],
                    relevant,
                    root,
                    at,
                    (f"claim:{target}",),
                )
            )
    return out


BUILDERS = {"formalises": formalises, "reduces_to": reduces_to}


def sample(questions: Sequence[Question], n: int, seed: int = 0) -> list[Question]:
    """At most ``n`` questions, chosen the same way every time for a given seed."""
    keyed = sorted(questions, key=lambda q: hashlib.sha1(f"{seed}:{q.id}".encode()).hexdigest())
    return keyed[:n]


def split(questions: Sequence[Question], cutoff: datetime) -> tuple[list[Question], list[Question]]:
    """(earlier, later). Questions whose moment is unknown are left out of both."""
    dated = [q for q in questions if q.at is not None]
    return [q for q in dated if q.at < cutoff], [q for q in dated if q.at >= cutoff]


@dataclass(frozen=True)
class Run:
    relation: str
    rankings: list[list[str]]
    questions: list[Question]
    seconds_per_query: float

    def scores(self, samples: int = 1000) -> dict[str, Estimate]:
        return evaluate(
            self.rankings,
            [set(q.relevant) for q in self.questions],
            [q.group for q in self.questions],
            samples,
        )


def run(searcher: Searcher, questions: Sequence[Question], rerank: bool = False, depth: int = 100) -> Run:
    rankings = []
    started = time.perf_counter()
    for q in questions:
        results = searcher.search(
            q.text, q.relation, limit=depth, kinds=q.kinds, exclude_ids=q.exclude, rerank=rerank
        )
        rankings.append([r.id for r in results])
    elapsed = time.perf_counter() - started
    relation = questions[0].relation if questions else ""
    return Run(relation, rankings, list(questions), elapsed / max(len(questions), 1))
