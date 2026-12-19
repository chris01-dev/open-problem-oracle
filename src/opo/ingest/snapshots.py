"""Immutable, hashed snapshots of external sources.

A snapshot is a directory ``<root>/<source>/<UTC stamp>/`` holding the fetched files and a ``manifest.json``
listing each file's URL, retrieval time, size and SHA-256. It is written to a temporary directory and renamed
into place only when complete, so a crashed run never leaves a half snapshot behind.
"""

import gzip
import hashlib
import json
import shutil
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

MANIFEST = "manifest.json"
SCHEMA = "opo.snapshot.v1"
STAMP = "%Y%m%dT%H%M%SZ"


def utcnow() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


@dataclass(frozen=True)
class Entry:
    name: str
    url: str
    retrieved_at: str
    bytes: int
    sha256: str
    rows: int | None = None


class _HashingWriter:
    def __init__(self, raw: IO[bytes]) -> None:
        self._raw = raw
        self._hash = hashlib.sha256()
        self.size = 0

    def write(self, data: bytes) -> int:
        self._hash.update(data)
        self.size += len(data)
        return self._raw.write(data)

    def flush(self) -> None:
        self._raw.flush()

    def hexdigest(self) -> str:
        return self._hash.hexdigest()


class JsonlSink:
    """Streams rows into a gzipped JSON-lines file while hashing the compressed bytes."""

    def __init__(self, writer: "SnapshotWriter", name: str, url: str) -> None:
        self._writer = writer
        self._name = name
        self._url = url
        self._raw = open(writer.path / name, "wb")  # noqa: SIM115
        self._hashing = _HashingWriter(self._raw)
        self._gz = gzip.GzipFile(fileobj=self._hashing, mode="wb", mtime=0)
        self.rows = 0

    def write(self, row: dict[str, Any]) -> None:
        self._gz.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
        self.rows += 1

    def __enter__(self) -> "JsonlSink":
        return self

    def __exit__(self, exc_type: object, *exc: object) -> None:
        self._gz.close()
        self._raw.close()
        if exc_type is None:
            self._writer._record(
                self._name, self._url, self._hashing.size, self._hashing.hexdigest(), self.rows
            )


class SnapshotWriter:
    def __init__(self, root: Path, source: str, at: datetime | None = None) -> None:
        self.source = source
        self.created_at = at or utcnow()
        self._final = root / source / self.created_at.strftime(STAMP)
        self.path = self._final.with_name(self._final.name + ".partial")
        self._entries: list[Entry] = []
        self.meta: dict[str, Any] = {}

    def __enter__(self) -> "SnapshotWriter":
        if self._final.exists():
            raise FileExistsError(self._final)
        shutil.rmtree(self.path, ignore_errors=True)
        self.path.mkdir(parents=True)
        return self

    def __exit__(self, exc_type: object, *exc: object) -> None:
        if exc_type is not None:
            shutil.rmtree(self.path, ignore_errors=True)
            return
        manifest = {
            "schema": SCHEMA,
            "source": self.source,
            "created_at": self.created_at.isoformat(),
            "meta": self.meta,
            "files": [asdict(e) for e in self._entries],
        }
        (self.path / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self.path.rename(self._final)
        self.path = self._final

    def _record(self, name: str, url: str, size: int, sha256: str, rows: int | None = None) -> None:
        self._entries.append(Entry(name, url, utcnow().isoformat(), size, sha256, rows))

    def add_bytes(self, name: str, data: bytes, url: str) -> None:
        (self.path / name).write_bytes(data)
        self._record(name, url, len(data), hashlib.sha256(data).hexdigest())

    def jsonl(self, name: str, url: str) -> JsonlSink:
        return JsonlSink(self, name, url)


class Snapshot:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))

    @property
    def source(self) -> str:
        return self.manifest["source"]

    @property
    def created_at(self) -> datetime:
        return datetime.fromisoformat(self.manifest["created_at"])

    @property
    def files(self) -> dict[str, Entry]:
        return {f["name"]: Entry(**f) for f in self.manifest["files"]}

    def read_bytes(self, name: str) -> bytes:
        return (self.path / name).read_bytes()

    def read_json(self, name: str) -> Any:
        return json.loads(self.read_bytes(name).decode("utf-8"))

    def iter_jsonl(self, name: str) -> Iterator[dict[str, Any]]:
        with gzip.open(self.path / name, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)

    def verify(self) -> list[str]:
        """Names of files whose size or hash no longer matches the manifest."""
        bad = []
        for name, entry in self.files.items():
            p = self.path / name
            if not p.exists() or p.stat().st_size != entry.bytes:
                bad.append(name)
                continue
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            if h.hexdigest() != entry.sha256:
                bad.append(name)
        return bad


class SnapshotStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def new(self, source: str, at: datetime | None = None) -> SnapshotWriter:
        return SnapshotWriter(self.root, source, at)

    def history(self, source: str) -> list[Snapshot]:
        d = self.root / source
        if not d.is_dir():
            return []
        return [Snapshot(p) for p in sorted(d.iterdir()) if (p / MANIFEST).exists()]

    def latest(self, source: str) -> Snapshot | None:
        found = self.history(source)
        return found[-1] if found else None

    def sources(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())
