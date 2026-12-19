"""What gets indexed: one chunk per thing a search should be able to land on.

    problem    a catalogue problem as people state it: title and informal text
    claim      the formal claim of a provable node, with the definitions it depends on
    strategy   how a reduction splits its target: the author's note and the role of each hypothesis
    proof      what an accepted proof leaned on: the library lemmas it cites
    review     a review verdict with its reason

Every chunk carries the moment it became true. A search made "as of" a past day only sees chunks that
existed then, which is what keeps features built for that day free of anything learned later. Problem,
claim and strategy texts never say how a node ended; proof and review chunks are themselves outcomes and
only come into view at the moment they happened.
"""

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from opo.store.warehouse import Warehouse

KINDS = ("problem", "claim", "strategy", "proof", "review")
# Definitions are cut to this many characters so that the claim after them is never truncated away.
MAX_CONTEXT = 1200
MAX_TEXT = 6000

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_']*|\d+|[^\sA-Za-z0-9_]")
_CAMEL = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


@dataclass(frozen=True)
class Chunk:
    id: str
    kind: str
    node: str
    root: str
    text: str
    valid_from: datetime | None
    meta: dict[str, Any]

    @property
    def tokens(self) -> str:
        return " ".join(tokenize(self.text))

    @property
    def digest(self) -> str:
        return hashlib.sha1(self.text.encode("utf-8")).hexdigest()

    def row(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "node": self.node,
            "root": self.root,
            "text": self.text,
            "tokens": self.tokens,
            "digest": self.digest,
            "valid_from": self.valid_from,
            "meta": json.dumps(self.meta, ensure_ascii=False, sort_keys=True),
        }


def tokenize(text: str) -> list[str]:
    """Words, numbers and single symbols, plus the parts of dotted, snake and camel-case identifiers.

    ``Nat.Prime.two_le`` yields ``nat``, ``prime``, ``two_le``, ``two`` and ``le``, so a search for "prime"
    reaches it while the whole name still matches exactly.
    """
    out = []
    for token in _TOKEN.findall(text):
        out.append(token.lower())
        if len(token) > 3 and ("_" in token or any(c.isupper() for c in token[1:])):
            for part in token.split("_"):
                out.extend(p.lower() for p in _CAMEL.findall(part))
    return out


def _join(*parts: str | None) -> str:
    return "\n".join(p.strip() for p in parts if p and p.strip())[:MAX_TEXT]


def build_chunks(w: Warehouse) -> Iterator[Chunk]:
    con = w.con
    # Problems as people state them.
    for pid, title, statement, source, fields, created, target in con.execute(
        """
        SELECT p.id, p.title, p.statement, p.source, p.fields, n.created_at, n.target_at
        FROM problems p JOIN nodes n ON n.id = p.id
        """
    ).fetchall():
        text = _join(title, statement)
        if text:
            meta = {"source": source, "fields": fields or []}
            yield Chunk(f"problem:{pid}", "problem", pid, pid, text, created or target, meta)

    # Formal claims of provable nodes. A claim written against definitions local to its file is meaningless
    # without them, so they travel with it.
    for nid, kind, root, target, depth, claim, at, doc, context, note in con.execute(
        """
        SELECT n.id, n.kind, n.root, n.target, n.depth, n.claim, n.target_at,
               coalesce(s.claim_doc, h.doc), s.context, h.k
        FROM nodes n
        LEFT JOIN statements s ON s.node = n.id
        LEFT JOIN hypotheses h ON h.id = n.id
        WHERE n.claim IS NOT NULL AND n.claim <> ''
        """
    ).fetchall():
        lead = f"Hypothesis {note} in a reduction of {target}" if kind == "step" else None
        text = _join(doc, lead, (context or "")[:MAX_CONTEXT], claim)
        yield Chunk(f"claim:{nid}", "claim", nid, root, text, at, {"node_kind": kind, "depth": depth})

    # How each reduction splits its target.
    hyps: dict[str, list[tuple[int, str | None]]] = {}
    for reduction, k, doc in con.execute(
        "SELECT reduction, k, doc FROM hypotheses ORDER BY reduction, k"
    ).fetchall():
        hyps.setdefault(reduction, []).append((k, doc))
    for rid, target, root, strategy, at in con.execute(
        """
        SELECT r.id, r.target, r.root, r.strategy, m.merged_at
        FROM reductions r
        LEFT JOIN (
            SELECT node, min(merged_at) AS merged_at FROM merges WHERE kind = 'reduction' GROUP BY node
        ) m ON m.node = r.id
        """
    ).fetchall():
        roles = "\n".join(f"H{k}: {doc}" for k, doc in hyps.get(rid, []) if doc)
        text = _join(strategy, roles)
        if text:
            meta = {"hypotheses": len(hyps.get(rid, []))}
            yield Chunk(f"strategy:{rid}", "strategy", target, root, text, at, meta)

    # What accepted proofs leaned on.
    uses: dict[str, list[str]] = {}
    for node, name in con.execute("SELECT node, name FROM proof_uses ORDER BY node, name").fetchall():
        uses.setdefault(node, []).append(name)
    for node, root, lines, tactics, at in con.execute(
        """
        SELECT p.node, n.root, p.lines, p.tactics, m.merged_at
        FROM proofs p JOIN nodes n ON n.id = p.node
        LEFT JOIN (SELECT node, min(merged_at) AS merged_at FROM merges WHERE kind = 'proof' GROUP BY node) m
          ON m.node = p.node
        """
    ).fetchall():
        cited = uses.get(node, [])
        if not cited:
            continue
        text = _join("Library lemmas cited by the accepted proof:", " ".join(cited[:150]))
        meta = {"lines": lines, "tactics": json.loads(tactics or "{}"), "cited": len(cited)}
        yield Chunk(f"proof:{node}", "proof", node, root, text, at, meta)

    # Review verdicts and their reasons, visible from the end of the day they are dated.
    for node, verdict, reviewer, reason, day, root in con.execute(
        """
        SELECT r.node, r.verdict, r.reviewer, r.reason, (r.reviewed_on + INTERVAL 1 DAY)::TIMESTAMPTZ, n.root
        FROM reviews r JOIN nodes n ON n.id = r.node
        WHERE r.reason IS NOT NULL AND r.reason <> ''
        """
    ).fetchall():
        meta = {"verdict": verdict, "reviewer": reviewer}
        yield Chunk(f"review:{reviewer}:{verdict}:{node}", "review", node, root, reason[:MAX_TEXT], day, meta)
