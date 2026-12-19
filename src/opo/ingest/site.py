"""Snapshots of the public site: the problem catalogue, the credited results and the reported returns."""

import logging
from collections.abc import Callable

from opo.config import Settings
from opo.ingest.http import Fetcher
from opo.ingest.snapshots import Snapshot, SnapshotStore

log = logging.getLogger(__name__)

SOURCE = "site"
CATALOGUE = "catalogue.jsonl.gz"
SOLVED = "solved.json"
RETURNS = "returns.json"


def snapshot_site(
    settings: Settings,
    fetcher: Fetcher,
    store: SnapshotStore,
    progress: Callable[[int, int], None] | None = None,
) -> Snapshot:
    base = settings.site_url.rstrip("/")
    with store.new(SOURCE) as snap:
        # Results first: a problem solved while the catalogue is being paged then shows up in both files
        # rather than in neither.
        res = fetcher.get(f"{base}/api/solved")
        snap.add_bytes(SOLVED, res.content, str(res.url))
        res = fetcher.get(f"{base}/api/research/returns")
        snap.add_bytes(RETURNS, res.content, str(res.url))

        url = f"{base}/api/problems"
        seen: set[str] = set()
        total = None
        offset = 0
        upstream = None
        with snap.jsonl(CATALOGUE, f"{url}?full=1") as sink:
            while total is None or offset < total:
                page = fetcher.get_json(
                    url, params={"full": 1, "limit": settings.catalogue_page_size, "offset": offset}
                )
                total = int(page["total"])
                upstream = page.get("upstream", upstream)
                items = page.get("items") or []
                if not items:
                    break
                for item in items:
                    if item["id"] not in seen:
                        seen.add(item["id"])
                        sink.write(item)
                offset += len(items)
                if progress:
                    progress(min(offset, total), total)
        if total is not None and len(seen) != total:
            # The catalogue changed while it was being paged. Kept, but flagged for the quality report.
            log.warning("catalogue reported %d problems, %d distinct ids fetched", total, len(seen))
        snap.meta.update({"catalogue_total": total, "catalogue_rows": len(seen), "upstream": upstream})
    return Snapshot(snap.path)
