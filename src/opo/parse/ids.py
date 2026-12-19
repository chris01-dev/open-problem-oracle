"""Identifiers of nodes in the problem forest.

A catalogue problem has an arbitrary id (``Erdos1082.erdos_1082.parts.i``, ``mo-431806``). A reduction of any
node appends ``.R<n>``; each of its hypotheses appends ``.H<k>`` and is itself a node that can be proved or
reduced again:

    Erdos69.erdos_69                 problem
    Erdos69.erdos_69.R1              reduction (first way of splitting the problem)
    Erdos69.erdos_69.R1.H2           step (second hypothesis of that reduction)
    Erdos69.erdos_69.R1.H2.R1.H1     step of a reduction of that step

Two catalogue problems have names that end like a reduction (``...variants.R2`` is about the plane), so
whenever the set of catalogue ids is at hand it decides where the root ends.
"""

import re
from collections.abc import Container
from dataclasses import dataclass
from typing import Literal

Kind = Literal["problem", "reduction", "step"]

_GROUP = re.compile(r"\.(R|H)(\d+)$")


@dataclass(frozen=True)
class NodeId:
    id: str
    kind: Kind
    root: str
    # The node this one hangs from: a step's reduction, a reduction's target. None for a catalogue problem.
    parent: str | None
    # Number of reductions between the root and this node.
    depth: int
    reduction_index: int | None = None
    hypothesis_index: int | None = None

    @property
    def target(self) -> str | None:
        """For a step, the node its reduction splits."""
        if self.kind != "step" or self.parent is None:
            return None
        return _GROUP.sub("", self.parent)


def _split(node_id: str, roots: Container[str] | None) -> tuple[str, list[tuple[str, int]]]:
    """Root and the trailing (letter, number) groups, which alternate R, H, R, ... from the root outwards."""
    groups: list[tuple[str, int]] = []
    rest = node_id
    while True:
        if roots is not None and rest in roots:
            break
        m = _GROUP.search(rest)
        if not m:
            break
        # After a reduction marker only a hypothesis may follow, and the other way round.
        if groups and groups[0][0] == m[1]:
            break
        groups.insert(0, (m[1], int(m[2])))
        rest = rest[: m.start()]
    # A well-formed tail starts with a reduction. Anything else belongs to the name.
    while groups and groups[0][0] != "R":
        letter, number = groups.pop(0)
        rest = f"{rest}.{letter}{number}"
    return rest, groups


def root_of(node_id: str, roots: Container[str] | None = None) -> str:
    return _split(node_id, roots)[0]


def parse(node_id: str, roots: Container[str] | None = None) -> NodeId:
    root, groups = _split(node_id, roots)
    if not groups:
        return NodeId(node_id, "problem", root, None, 0)
    depth = sum(1 for letter, _ in groups if letter == "R")
    letter, number = groups[-1]
    parent = node_id[: node_id.rindex(".")]
    if letter == "H":
        return NodeId(node_id, "step", root, parent, depth, groups[-2][1], number)
    return NodeId(node_id, "reduction", root, parent, depth, number)


def ancestors(node_id: str, roots: Container[str] | None = None) -> list[str]:
    """Provable nodes above this one, nearest first (reductions themselves are skipped)."""
    out = []
    node = parse(node_id, roots)
    while node.parent is not None:
        node = parse(node.parent, roots)
        if node.kind != "reduction":
            out.append(node.id)
    return out
