"""What a pull request says about itself: the node it targets, the kind of file, and who or what made it."""

import re
from collections.abc import Container
from dataclasses import dataclass

from opo.parse.commits import Hint, hint_of, parse_commit
from opo.parse.ids import root_of

_FIELD = re.compile(r"^\s*(Lease|Agent|Model)\s*:\s*(.*?)\s*$", re.I | re.M)
_PROBLEM_URL = re.compile(r"https?://[^\s/]+/p/([^\s)>\]`'\"]+)")
_FILE = re.compile(r"\b(proofs|reductions|statements)/([^\s`'\"()\[\],;]+?)\.lean\b")
_BRANCH = re.compile(r"^oma/(.+)$")
_EMPTY = {"", "none", "unknown", "not stated", "n/a", "na", "null", "-", "unspecified"}
_FOLDER_KIND: dict[str, Hint] = {"proofs": "proof", "reductions": "reduction", "statements": "statement"}


@dataclass(frozen=True)
class PullInfo:
    node: str | None
    hint: Hint | None
    # How the node was found, most reliable first: "title", "file", "branch", "url".
    node_source: str | None
    lease: str | None
    agent: str | None
    model: str | None
    model_family: str | None


def normalise_name(value: str | None) -> str | None:
    """Self-reported agent and model names vary in case and spacing; fold them to one spelling."""
    if value is None:
        return None
    v = re.sub(r"\s+", " ", value.strip().strip("`*_").lower())
    v = re.sub(r"\s*\(.*?\)\s*$", "", v)
    if v in _EMPTY:
        return None
    return v.replace(" ", "-")


def model_family(model: str | None) -> str | None:
    """The leading word of a model name: every release of one line of models counts as one family."""
    if not model:
        return None
    name = model.rsplit("/", 1)[-1]
    m = re.match(r"[a-z]+", name)
    return m[0] if m else "other"


def parse_pull(
    title: str, body: str = "", head_ref: str | None = None, roots: Container[str] | None = None
) -> PullInfo:
    """Read one pull request. With ``roots`` (the catalogue ids), only ids that hang from a known problem
    are accepted, which keeps hyphenated phrases in descriptive titles from passing as nodes."""
    fields = {k.lower(): v for k, v in _FIELD.findall(body or "")}
    lease = normalise_name(fields.get("lease"))
    agent = normalise_name(fields.get("agent"))
    model = normalise_name(fields.get("model"))

    def known(node: str) -> bool:
        return roots is None or root_of(node, roots) in roots

    # The title is checked first: it names the file that was merged. The problem link in the body names the
    # node that was leased, which for a reduction is the node being split and can even be the root.
    node, hint, source = None, None, None
    mentions = [m for m in parse_commit(title or "").mentions if known(m.id)]
    if len(mentions) == 1:
        node, hint, source = mentions[0].id, mentions[0].hint, "title"
    files = {(f, n) for f, n in _FILE.findall((title or "") + "\n" + (body or "")) if known(n)}
    if len(files) == 1:
        folder, named = next(iter(files))
        if node is None:
            node, source = named, "file"
        if node == named:
            hint = "shorter" if hint == "shorter" and folder == "proofs" else _FOLDER_KIND[folder]
    if node is None and head_ref:
        # Branches are usually oma/<id>; some put the id after another prefix (proof/<id>).
        m = _BRANCH.match(head_ref)
        for candidate in ([m[1]] if m else []) + ([head_ref.rsplit("/", 1)[-1]] if roots is not None else []):
            if known(candidate):
                node, source = candidate, "branch"
                break
    if node is None:
        urls = {u.rstrip(".,") for u in _PROBLEM_URL.findall(body or "")}
        urls = {u for u in urls if known(u)}
        if len(urls) == 1:
            node, source = urls.pop(), "url"
    if hint is None:
        hint = hint_of(title or "")
    return PullInfo(node, hint, source, lease, agent, model, model_family(model))
