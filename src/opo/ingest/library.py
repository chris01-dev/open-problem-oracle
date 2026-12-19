"""Snapshot of the library declaration index: every declaration name with its kind and module."""

import json
from collections.abc import Iterator
from typing import Any

from opo.config import Settings
from opo.ingest.http import Fetcher
from opo.ingest.snapshots import Snapshot, SnapshotStore

SOURCE = "library"
INDEX = "declarations.jsonl.gz"
MODULES = "modules.jsonl.gz"


def _module_of(doc_link: str) -> str:
    # "./Mathlib/Algebra/Group/Basic.html#mul_assoc" -> "Mathlib.Algebra.Group.Basic"
    path = doc_link.split("#", 1)[0].removeprefix("./").removesuffix(".html")
    return path.replace("/", ".")


def snapshot_library(settings: Settings, fetcher: Fetcher, store: SnapshotStore) -> Snapshot:
    res = fetcher.get(settings.library_index_url)
    data = json.loads(res.content)
    with store.new(SOURCE) as snap:
        with snap.jsonl(INDEX, str(res.url)) as sink:
            for name, info in data.get("declarations", {}).items():
                sink.write(
                    {"name": name, "kind": info.get("kind"), "module": _module_of(info.get("docLink", ""))}
                )
        with snap.jsonl(MODULES, str(res.url)) as sink:
            for name, info in data.get("modules", {}).items():
                sink.write({"module": name, "imported_by": info.get("importedBy") or []})
        snap.meta.update(
            {"declarations": len(data.get("declarations", {})), "modules": len(data.get("modules", {}))}
        )
    return Snapshot(snap.path)


def iter_declarations(snap: Snapshot) -> Iterator[dict[str, Any]]:
    return snap.iter_jsonl(INDEX)
