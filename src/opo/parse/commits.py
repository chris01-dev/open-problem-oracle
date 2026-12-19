"""What a mainline commit of the source repository says was merged.

Almost every mainline commit is one merged pull request and names the node it concerns, but the wording is
free-form: ``proof: mo-1 (#5)``, ``mo-1 (#5)``, ``Reduction for X.R1 (#6)``, ``[X.R1.H2] (#7)``,
``proofs/X.lean (#8)``. Batch and site commits list file paths in their body instead. This module pulls out
the pull-request number, every node id mentioned and a hint about what kind of file was merged. Whether a
mentioned token is a real node is decided later against the catalogue.
"""

import re
from dataclasses import dataclass, field
from typing import Literal

Hint = Literal["proof", "statement", "reduction", "shorter"]

_PR = re.compile(r"\(#(\d+)\)")
_MERGE_COMMIT = re.compile(r"Merge pull request #(\d+)\b")
_PATH = re.compile(r"\b(proofs|reductions|statements)/([^\s`'\"()\[\],;]+?)\.lean\b")
_TOKEN = re.compile(r"[A-Za-z0-9_«»']+(?:[.\-][A-Za-z0-9_«»']+)+")
_NODE_TAIL = re.compile(r"\.R\d+(?:\.H\d+)?$")
_FOLDER_KIND: dict[str, Hint] = {"proofs": "proof", "reductions": "reduction", "statements": "statement"}
_NOT_MERGES = (
    "[infra]",
    "merger:",
    "audit-solved:",
    "batch-check:",
    "batch-pr:",
    "merge pull request",
    "merge branch",
    "community review:",
    "re-run check",
    "recheck:",
    "revert",
)
_SHORTER = re.compile(r"\bshort(?:er|en)\b", re.I)
_PROOF = re.compile(r"\b(?:dis)?proof\b|\bprove[ds]?\b", re.I)
_STATEMENT = re.compile(r"\bstatements?\b|\bformali[sz]e[ds]?\b|\bstate\b", re.I)
_REDUCTION = re.compile(r"\breduc(?:e[ds]?|tion)\b", re.I)


@dataclass(frozen=True)
class Mention:
    id: str
    hint: Hint | None
    # True when the commit names the file path itself, so the kind is certain.
    exact: bool


@dataclass(frozen=True)
class MergeInfo:
    pr: int | None
    mentions: list[Mention] = field(default_factory=list)


def hint_of(subject: str) -> Hint | None:
    """What kind of file a title announces, judged from its wording alone."""
    if _SHORTER.search(subject):
        return "shorter"
    if _REDUCTION.search(subject):
        return "reduction"
    if _STATEMENT.search(subject):
        return "statement"
    if _PROOF.search(subject):
        return "proof"
    return None


def parse_commit(subject: str, body: str = "") -> MergeInfo:
    prs = _PR.findall(subject)
    pr = int(prs[-1]) if prs else None
    merge = _MERGE_COMMIT.match(subject)
    if merge:
        # A true merge commit names its pull request but not what it merged; the pull request says that.
        return MergeInfo(int(merge[1]))
    if subject.lower().startswith(_NOT_MERGES):
        return MergeInfo(pr)

    shorter = bool(_SHORTER.search(subject))
    exact: dict[tuple[str, str], Mention] = {}
    for folder, node in _PATH.findall(subject + "\n" + body):
        kind = _FOLDER_KIND[folder]
        if kind == "proof" and shorter:
            kind = "shorter"
        exact.setdefault((node, kind), Mention(node, kind, True))
    if exact:
        return MergeInfo(pr, list(exact.values()))

    text = _PR.sub(" ", subject)
    hint = hint_of(text)
    seen: dict[str, Mention] = {}
    for token in _TOKEN.findall(text):
        token = token.strip(".'")
        if not any(c.isalpha() for c in token) or token in seen:
            continue
        own = hint
        if _NODE_TAIL.search(token) and not re.search(r"\.H\d+$", token):
            # The id of a reduction can only arrive as a reduction file.
            own = "reduction"
        seen[token] = Mention(token, own, False)
    return MergeInfo(pr, list(seen.values()))
