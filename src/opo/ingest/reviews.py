"""Snapshot of the review verdicts kept in the source repository."""

from opo.config import Settings
from opo.ingest.github import GitHub
from opo.ingest.snapshots import Snapshot, SnapshotStore

SOURCE = "reviews"
FILES = {
    "open_review.json": "content/open_review.json",
    "community_review.json": "content/community_review.json",
}


def snapshot_reviews(settings: Settings, gh: GitHub, store: SnapshotStore) -> Snapshot:
    commit = gh.head_commit(settings.source_repo)
    with store.new(SOURCE) as snap:
        for name, path in FILES.items():
            data, url = gh.raw_file(settings.source_repo, path, ref=commit)
            snap.add_bytes(name, data, url)
        snap.meta["commit"] = commit
    return Snapshot(snap.path)
