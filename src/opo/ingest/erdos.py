"""Snapshot of the community-maintained status file for the Erdős problems."""

from typing import Any

import yaml

from opo.config import Settings
from opo.ingest.github import GitHub
from opo.ingest.snapshots import Snapshot, SnapshotStore

SOURCE = "erdos"
FILE = "problems.yaml"
PATH = "data/problems.yaml"


def snapshot_erdos(settings: Settings, gh: GitHub, store: SnapshotStore) -> Snapshot:
    commit = gh.head_commit(settings.erdos_repo)
    data, url = gh.raw_file(settings.erdos_repo, PATH, ref=commit)
    with store.new(SOURCE) as snap:
        snap.add_bytes(FILE, data, url)
        snap.meta["commit"] = commit
    return Snapshot(snap.path)


def _date(block: Any) -> str | None:
    value = (block or {}).get("last_update") if isinstance(block, dict) else None
    return str(value) if value else None


def rows(snap: Snapshot) -> list[dict[str, Any]]:
    out = []
    for p in yaml.safe_load(snap.read_bytes(FILE)) or []:
        try:
            number = int(str(p["number"]))
        except (KeyError, ValueError):
            continue
        informal = p.get("informal_status") or p.get("status") or {}
        formal = p.get("formal_status") or {}
        forum = p.get("forum") or {}
        prize = str(p.get("prize") or "no")
        out.append(
            {
                "number": number,
                "prize": None if prize.lower() == "no" else prize,
                "informal_state": informal.get("state"),
                "informal_updated": _date(informal),
                "formal_state": formal.get("state"),
                "formal_updated": _date(formal),
                "formalized": str((p.get("formalized") or {}).get("state", "")).lower() == "yes",
                "forum_posts": int(forum.get("posts") or 0),
                "proof_claims": int(forum.get("proof_claims") or 0),
                "tags": [str(t) for t in p.get("tags") or []],
                "oeis": [str(t) for t in p.get("oeis") or []],
            }
        )
    return out
