"""Source plug-in interface.

A source does up to three things:

* ``mirror_roots()``: files copied into the archive as they are (append-aware).
* ``export(ctx)``: for database-backed tools, write JSONL into the archive.
* ``parse(job)``: turn one archived file into sessions and messages.

Parsers only ever read from the archive, never from the original locations.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import orjson

from ..archive import Archive, MirrorRoot
from ..model import Msg

if TYPE_CHECKING:
    from ..indexer import Indexer


@dataclass
class ExportContext:
    archive: Archive
    conn: "object"  # index sqlite connection (for cursors)
    full: bool = False

    def get_cursor(self, source: str, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute(
            "SELECT value FROM cursors WHERE source=? AND key=?", (source, key)
        ).fetchone()
        return row[0] if row else default

    def set_cursor(self, source: str, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO cursors(source, key, value) VALUES (?,?,?) "
            "ON CONFLICT(source, key) DO UPDATE SET value=excluded.value",
            (source, key, value),
        )


# Data imported from another machine lives under ``<source>/hosts/<host>/…``. The host
# segment is ``<host>`` or ``<host>@<profile>`` when one machine has several user profiles.
_HOST_RE = re.compile(r"^([^/]+)/hosts/([^/]+)/(.*)$")


def split_host(rel: str) -> tuple[str | None, str]:
    """Return (host segment or None, the path with the host part removed)."""
    m = _HOST_RE.match(rel)
    if not m:
        return None, rel
    return m.group(2), f"{m.group(1)}/{m.group(3)}"


def _complete_json(line: bytes) -> bool:
    try:
        return isinstance(orjson.loads(line), dict)
    except orjson.JSONDecodeError:
        return False


def host_label(segment: str | None) -> str | None:
    return segment.split("@", 1)[0] if segment else None


class ParseJob:
    """One archived file handed to a parser. Parsers emit sessions/messages through it."""

    def __init__(self, indexer: "Indexer", rel: str, path: Path, start: int, state: dict):
        self.indexer = indexer
        self.rel = rel
        # ``inner`` is the path as it would be for this machine's own data; parsers that
        # look at path structure use it so imported copies parse the same way.
        self.host_segment, self.inner = split_host(rel)
        self.host = host_label(self.host_segment)
        self.path = path
        self.start = start
        self.full = start == 0
        self.state = state
        self.consumed = start

    # -- reading -------------------------------------------------------------------
    def lines(self) -> Iterator[tuple[int, bytes]]:
        """Yield (offset, line) for each complete line after the resume point."""
        with open(self.path, "rb") as f:
            f.seek(self.start)
            offset = self.start
            for line in f:
                if not line.endswith(b"\n"):
                    # Usually a record still being written; read it next time. Copies from
                    # another machine are static, and some tools (Cursor on Windows) never
                    # end the last record with a newline, so take it if it is complete.
                    if self.host_segment is not None and _complete_json(line):
                        yield offset, line
                        self.consumed = offset + len(line)
                    break
                yield offset, line[:-1]
                offset += len(line)
                self.consumed = offset

    def json_lines(self) -> Iterator[tuple[int, int, dict]]:
        for offset, line in self.lines():
            if not line.strip():
                continue
            try:
                obj = orjson.loads(line)
            except orjson.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield offset, len(line), obj

    def read_all(self) -> bytes:
        data = self.path.read_bytes()
        self.consumed = len(data)
        return data

    def ref(self, offset: int, length: int) -> str:
        return f"{self.rel}:{offset}:{length}"

    def sibling(self, name: str) -> Path:
        return self.path.parent / name

    # -- emitting ------------------------------------------------------------------
    def session(self, sid: str, source: str, **fields) -> None:
        if self.host and "host" not in fields:
            fields["host"] = self.host
        self.indexer.upsert_session(sid, source, self.rel, fields)

    def message(self, sid: str, msg: Msg) -> None:
        self.indexer.add_message(sid, self.rel, msg)

    def link(self, src: str, dst: str, kind: str, message_uid: str | None = None, ts=None) -> None:
        self.indexer.add_link(src, dst, kind, message_uid, ts)


class Source:
    name = "base"
    label = "Base"
    # Bump to force every file of this source to be re-parsed from scratch.
    parser_version = 1
    # False: a changed file is always re-parsed whole (records may update earlier ones).
    incremental = True

    def is_incremental(self, rel: str) -> bool:
        """Whether a changed file can be parsed from where the last parse stopped. Sources
        whose files are logs of updated records (latest copy wins) return False."""
        return self.incremental

    def mirror_roots(self) -> list[MirrorRoot]:
        return []

    def watch_paths(self) -> list[Path]:
        return [r.root for r in self.mirror_roots()]

    def export(self, ctx: ExportContext) -> list[str]:
        """Write database-backed transcripts into the archive. Returns changed paths."""
        return []

    def host_import(self, imp: "HostImport") -> list[str]:
        """Copy another machine's data for this source into ``<name>/hosts/<host>/``."""
        return []

    def handles(self, rel: str) -> bool:
        return rel.startswith(self.name + "/")

    def parse(self, job: ParseJob) -> None:
        raise NotImplementedError

    def finalize(self, indexer: "Indexer") -> None:
        """Called after a parse pass; cross-file reconciliation goes here."""


def home(*parts: str) -> Path:
    return Path(os.path.expanduser("~")).joinpath(*parts)


@dataclass
class HostImport:
    """What a source needs to import one user profile of another machine.

    ``profile`` is the user's home directory on that machine (e.g. a mounted
    ``C:\\Users\\<name>``). Nothing under it is ever written to.
    """

    archive: Archive
    conn: "object"
    host: str          # archive path segment: "windows" or "windows@CodexSandboxOnline"
    profile: Path
    tmp: Path          # private scratch directory (removed by the importer)
    full: bool = False

    @property
    def label(self) -> str:
        return host_label(self.host) or self.host

    def prefix(self, source: str) -> str:
        return f"{source}/hosts/{self.host}"

    def ctx(self) -> ExportContext:
        return ExportContext(self.archive, self.conn, full=self.full)

    def key(self, key: str) -> str:
        """A cursor key that is unique to this host."""
        return f"{key}@{self.host}"

    def first(self, *candidates: str) -> Path | None:
        """The first existing path among profile-relative candidates."""
        for c in candidates:
            p = self.profile / c
            if p.exists():
                return p
        return None

    def mirror(self, roots: list[MirrorRoot]) -> list[str]:
        roots = [r for r in roots if r.root.exists()]
        return self.archive.mirror_roots(roots) if roots else []

    @contextmanager
    def sqlite_copy(self, db: Path) -> Iterator[sqlite3.Connection]:
        """Open a private copy of a SQLite database (plus its -wal/-shm) read-only.

        A database on a read-only mount cannot be opened in place when it has a WAL.
        """
        d = self.tmp / f"db-{uuid.uuid4().hex[:8]}"
        d.mkdir(parents=True)
        try:
            for suffix in ("", "-wal", "-shm"):
                src = Path(f"{db}{suffix}")
                if src.exists():
                    shutil.copyfile(src, d / f"{db.name}{suffix}")
            con = sqlite3.connect((d / db.name).resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
            con.execute("PRAGMA query_only=ON")
            try:
                yield con
            finally:
                con.close()
        finally:
            shutil.rmtree(d, ignore_errors=True)


def scratch_dir(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="import-", dir=base))
