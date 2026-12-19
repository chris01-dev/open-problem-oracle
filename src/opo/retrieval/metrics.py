"""Ranking metrics with honest error bars.

Queries from the same problem family are not independent, so intervals are computed by resampling whole
groups (a family, a root problem), not single queries.
"""

import math
import random
from collections import defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass


def recall_at(ranked: Sequence[Hashable], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: Sequence[Hashable], relevant: set, k: int = 10) -> float:
    for i, doc in enumerate(ranked[:k]):
        if doc in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at(ranked: Sequence[Hashable], relevant: set, k: int = 10) -> float:
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, doc in enumerate(ranked[:k]) if doc in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal


def success_at(ranked: Sequence[Hashable], relevant: set, k: int) -> float:
    return 1.0 if set(ranked[:k]) & relevant else 0.0


METRICS = {
    "recall@10": lambda r, g: recall_at(r, g, 10),
    "recall@100": lambda r, g: recall_at(r, g, 100),
    "success@1": lambda r, g: success_at(r, g, 1),
    "mrr@10": lambda r, g: reciprocal_rank(r, g, 10),
    "ndcg@10": lambda r, g: ndcg_at(r, g, 10),
}


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}] (n={self.n})"


def _bootstrap(per_group: list[tuple[float, int]], samples: int, seed: int) -> tuple[float, float]:
    """Percentile interval of a ratio of sums, resampling groups with replacement."""
    rng = random.Random(seed)
    g = len(per_group)
    means = []
    for _ in range(samples):
        total, count = 0.0, 0
        for _ in range(g):
            s, c = per_group[rng.randrange(g)]
            total += s
            count += c
        means.append(total / count if count else 0.0)
    means.sort()
    return means[int(0.025 * samples)], means[min(samples - 1, int(0.975 * samples))]


def evaluate(
    rankings: Sequence[Sequence[Hashable]],
    relevant: Sequence[set],
    groups: Sequence[Hashable] | None = None,
    samples: int = 1000,
    seed: int = 0,
) -> dict[str, Estimate]:
    """Mean of each metric over queries, with a 95% interval from a bootstrap over groups."""
    if len(rankings) != len(relevant):
        raise ValueError("one ranking per query is needed")
    groups = list(groups) if groups is not None else list(range(len(rankings)))
    out = {}
    for name, fn in METRICS.items():
        scores = [fn(r, g) for r, g in zip(rankings, relevant, strict=True)]
        by_group: dict[Hashable, list[float]] = defaultdict(list)
        for score, group in zip(scores, groups, strict=True):
            by_group[group].append(score)
        per_group = [(sum(v), len(v)) for v in by_group.values()]
        low, high = _bootstrap(per_group, samples, seed) if scores else (0.0, 0.0)
        out[name] = Estimate(sum(scores) / len(scores) if scores else 0.0, low, high, len(scores))
    return out


def compare(
    a: Sequence[Sequence[Hashable]],
    b: Sequence[Sequence[Hashable]],
    relevant: Sequence[set],
    groups: Sequence[Hashable] | None = None,
    metric: str = "ndcg@10",
    samples: int = 1000,
    seed: int = 0,
) -> Estimate:
    """Mean gain of system ``b`` over system ``a`` on the same queries (paired), with its interval."""
    fn = METRICS[metric]
    groups = list(groups) if groups is not None else list(range(len(relevant)))
    by_group: dict[Hashable, list[float]] = defaultdict(list)
    diffs = []
    for ra, rb, g, group in zip(a, b, relevant, groups, strict=True):
        d = fn(rb, g) - fn(ra, g)
        diffs.append(d)
        by_group[group].append(d)
    low, high = _bootstrap([(sum(v), len(v)) for v in by_group.values()], samples, seed)
    return Estimate(sum(diffs) / len(diffs), low, high, len(diffs))
