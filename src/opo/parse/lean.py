"""A light outline of Lean 4 source files: comments, imports and top-level declarations.

This is not a Lean parser. The files it reads follow the usual layout, with declarations starting in the first
column and their bodies indented, and that is all the outline relies on. It never needs a Lean toolchain, so
tens of thousands of files can be read in seconds.
"""

import re
from dataclasses import dataclass, field

_DECL = re.compile(
    r"^(?P<attrs>(?:@\[[^\]]*\]\s*)*)"
    r"(?P<mods>(?:(?:private|protected|noncomputable|unsafe|partial|nonrec)\s+)*)"
    r"(?P<kind>theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|opaque|example)\b"
    r"\s*(?P<name>[^\s:({\[⦃]*)"
)
_TOP = re.compile(
    r"^(?:@\[|private\b|protected\b|noncomputable\b|unsafe\b|partial\b|nonrec\b|theorem\b|lemma\b|def\b|abbrev\b"
    r"|structure\b|inductive\b|class\b|instance\b|axiom\b|opaque\b|example\b|namespace\b|end\b|section\b"
    r"|open\b|variable\b|universe\b|import\b|set_option\b|local\b|scoped\b|attribute\b|macro\b|syntax\b"
    r"|notation\b|infix|prefix\b|postfix\b|#|mutual\b|deriving\b|export\b|public\b|module\b)"
)
_CREDIT = re.compile(r"Credit:\s*@([A-Za-z0-9][A-Za-z0-9\-]*)")
_SOURCE = re.compile(r"Source:\s*(\S+)")
_IDENT = re.compile(r"(?<![\w.«»'])[A-Z][A-Za-z0-9_]*(?:\.[A-Za-z_«][A-Za-z0-9_'!?»]*)+")
_SORRY_TAIL = re.compile(r":=\s*(?:by\s+)?sorry\s*$")
TACTICS = (
    "decide", "native_decide", "simp", "simp_all", "omega", "linarith", "nlinarith", "positivity", "norm_num",
    "ring", "field_simp", "aesop", "grind", "exact?", "tauto", "trivial", "rfl", "induction", "rcases",
    "obtain", "calc", "interval_cases", "fin_cases", "bound", "gcongr", "polyrith",
)  # fmt: skip
_TACTIC = re.compile(
    r"(?<![\w.])(" + "|".join(re.escape(t) for t in sorted(TACTICS, key=len, reverse=True)) + r")(?![\w])"
)


@dataclass(frozen=True)
class Segment:
    kind: str  # "code", "line", "block", "doc", "moddoc", "string"
    text: str
    start: int


@dataclass(frozen=True)
class Decl:
    kind: str
    name: str
    modifiers: tuple[str, ...]
    doc: str | None
    # Comment lines directly above the declaration when it has no doc comment.
    note: str | None
    text: str
    line: int

    def statement(self) -> str:
        """What is claimed: a theorem's binders and type, or the body of a ``def … : Prop :=``."""
        return _statement(self)


@dataclass
class LeanFile:
    imports: list[str] = field(default_factory=list)
    module_docs: list[str] = field(default_factory=list)
    namespaces: list[str] = field(default_factory=list)
    decls: list[Decl] = field(default_factory=list)
    credit: str | None = None
    source: str | None = None
    code: str = ""
    lines: int = 0

    def decl(self, name: str) -> Decl | None:
        return next((d for d in self.decls if d.name == name), None)

    def identifiers(self) -> set[str]:
        """Dotted names starting with a capital, e.g. ``Nat.Prime.two_le``: candidates for library lemmas."""
        return set(_IDENT.findall(self.code))

    def tactic_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for t in _TACTIC.findall(self.code):
            counts[t] = counts.get(t, 0) + 1
        return counts


_OPENER = re.compile(r'--|/-|"')
_BLOCK_EDGE = re.compile(r"/-|-/")
_STRING_END = re.compile(r'\\.|"')
_NOT_NEWLINE = re.compile(r"[^\n]")


def segments(src: str) -> list[Segment]:
    """Split source into code, comments (line, block, doc, module doc) and string literals."""
    out: list[Segment] = []
    i, n = 0, len(src)
    while i < n:
        m = _OPENER.search(src, i)
        if m is None:
            out.append(Segment("code", src[i:], i))
            break
        if m.start() > i:
            out.append(Segment("code", src[i : m.start()], i))
        i = m.start()
        opener = m[0]
        if opener == "--":
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(Segment("line", src[i:j], i))
        elif opener == "/-":
            kind = "doc" if src.startswith("/--", i) else "moddoc" if src.startswith("/-!", i) else "block"
            depth, j = 1, i + 2
            while depth:
                e = _BLOCK_EDGE.search(src, j)
                if e is None:
                    j = n
                    break
                depth += 1 if e[0] == "/-" else -1
                j = e.end()
            out.append(Segment(kind, src[i:j], i))
        else:
            j = i + 1
            while True:
                e = _STRING_END.search(src, j)
                if e is None:
                    j = n
                    break
                j = e.end()
                if e[0] == '"':
                    break
            out.append(Segment("string", src[i:j], i))
        i = j
    return out


def _inner(comment: str) -> str:
    body = comment
    for opener in ("/-!", "/--", "/-"):
        if body.startswith(opener):
            body = body[len(opener) :]
            break
    if body.endswith("-/"):
        body = body[:-2]
    return body.strip()


def outline(src: str) -> LeanFile:
    src = src.replace("\r\n", "\n")
    segs = segments(src)
    f = LeanFile(lines=src.count("\n") + 1)
    f.code = "".join(s.text if s.kind == "code" else " " if s.kind != "string" else '""' for s in segs)
    f.module_docs = [_inner(s.text) for s in segs if s.kind == "moddoc"]
    comments = "\n".join(s.text for s in segs if s.kind != "code" and s.kind != "string")
    m = _CREDIT.search(comments)
    f.credit = m[1] if m else None
    m = _SOURCE.search(comments)
    f.source = m[1].rstrip(".,)") if m else None

    # Blank out comments and strings but keep every offset, so declaration boundaries are found on code only.
    masked_src = "".join(s.text if s.kind == "code" else _NOT_NEWLINE.sub(" ", s.text) for s in segs)
    starts: list[int] = []
    pos = 0
    for line in masked_src.split("\n"):
        if line and not line[0].isspace() and _TOP.match(line):
            starts.append(pos)
        pos += len(line) + 1
    starts.append(len(src))

    docs = {s.start + len(s.text): s for s in segs if s.kind == "doc"}
    attrs_at: int | None = None
    for a, b in zip(starts, starts[1:], strict=False):
        head = masked_src[a:b]
        first = head.split("\n", 1)[0]
        if first.startswith("import "):
            f.imports.extend(first.split()[1:])
            continue
        if first.startswith("namespace "):
            f.namespaces.append(first.split()[1])
            continue
        if first.startswith("@[") and not _DECL.match(head):
            # Attributes on their own line belong to the declaration that follows.
            attrs_at = a if attrs_at is None else attrs_at
            continue
        begin = a if attrs_at is None else attrs_at
        attrs_at = None
        m = _DECL.match(masked_src[begin:b])
        if not m:
            continue
        doc, note = _comment_above(src, begin, docs)
        # Comments after the last line of code belong to whatever comes next.
        end = begin + len(masked_src[begin:b].rstrip())
        f.decls.append(
            Decl(
                kind=m["kind"],
                name=m["name"],
                modifiers=tuple(m["mods"].split()),
                doc=doc,
                note=note,
                text=src[begin:end],
                line=src.count("\n", 0, begin) + 1,
            )
        )
    return f


def _comment_above(src: str, at: int, docs: dict[int, Segment]) -> tuple[str | None, str | None]:
    before = src[:at].rstrip()
    end = len(before)
    for stop, seg in docs.items():
        if stop == end:
            return _inner(seg.text), None
    lines = []
    for line in reversed(before.split("\n")):
        if line.startswith("--"):
            lines.append(line[2:].strip())
        else:
            break
    return None, ("\n".join(reversed(lines)) or None)


def _depth_zero_find(text: str, needle: re.Pattern[str], start: int = 0) -> re.Match[str] | None:
    depth = 0
    i = start
    while i < len(text):
        c = text[i]
        if c in "([{⟨⦃":
            depth += 1
        elif c in ")]}⟩⦄":
            depth = max(0, depth - 1)
        elif depth == 0:
            m = needle.match(text, i)
            if m:
                return m
        i += 1
    return None


_BY = re.compile(r":=\s*by\b")
_ASSIGN = re.compile(r":=")
_COLON = re.compile(r":(?!=)")


def _statement(d: Decl) -> str:
    body = d.text
    m = _DECL.match(body)
    after_name = body[m.end() :] if m else body
    if d.kind == "def":
        # def H1 : Prop := <statement>
        colon = _depth_zero_find(after_name, _COLON)
        if colon is None:
            return ""
        assign = _depth_zero_find(after_name, _ASSIGN, colon.end())
        return after_name[assign.end() :].strip() if assign else ""
    # theorem name <binders> : <type> := <proof>; binders are part of what is claimed, so they stay.
    tail = _SORRY_TAIL.search(after_name)
    if tail:
        claim = after_name[: tail.start()]
    else:
        stop = _depth_zero_find(after_name, _BY) or _depth_zero_find(after_name, _ASSIGN)
        claim = after_name[: stop.start()] if stop else after_name
    claim = claim.strip()
    return claim[1:].strip() if claim.startswith(":") else claim


_POLARITY = re.compile(r"\btheorem\s+OMA\.(solution|disproof)\b")


@dataclass(frozen=True)
class ProofSummary:
    polarity: str | None
    credit: str | None
    lines: int
    chars: int
    tactics: dict[str, int]
    identifiers: set[str]


def summarise_proof(src: str) -> ProofSummary:
    """The few facts kept about an accepted proof. Cheaper than a full outline; proofs can be very long."""
    segs = segments(src)
    code = "".join(s.text if s.kind == "code" else " " for s in segs)
    comments = "\n".join(s.text for s in segs if s.kind in ("line", "block", "doc", "moddoc"))
    m = _POLARITY.search(code)
    credit = _CREDIT.search(comments)
    tactics: dict[str, int] = {}
    for t in _TACTIC.findall(code):
        tactics[t] = tactics.get(t, 0) + 1
    return ProofSummary(
        polarity={"solution": "proof", "disproof": "disproof"}[m[1]] if m else None,
        credit=credit[1] if credit else None,
        lines=src.count("\n") + 1,
        chars=len(code.replace(" ", "").replace("\n", "")),
        tactics=tactics,
        identifiers=set(_IDENT.findall(code)),
    )
