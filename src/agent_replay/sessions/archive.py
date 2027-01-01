"""Mirror transcript files into the archive folder.

The archive is the only thing the indexer and the UI read. Files are copied, never
linked; on btrfs the first copy is a reflink so it costs no space or time until the
source changes. Growing files (JSONL transcripts) are extended by appending only the
new bytes. A file that changed in any other way is copied again in full and the
previous archived copy is kept under ``.versions/``. Nothing is ever deleted from the
archive when the original disappears.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

log = logging.getLogger(__name__)

HEAD_BYTES = 4096
GUARD_BYTES = 256
# Before appending, the archived prefix is compared with the original byte for byte. Files
# up to this size are checked in full every time; larger ones are checked in full at most
# every FULL_VERIFY_SECONDS and with dense samples in between.
FULL_VERIFY_MAX = 32 << 20
FULL_VERIFY_SECONDS = 300
SAMPLE_WINDOWS = 64
SAMPLE_BYTES = 8192


@dataclass
class MirrorRoot:
    """A directory tree (or single file) that is mirrored into the archive."""

    source: str
    root: Path
    prefix: str  # path inside the archive
    include: Callable[[str], bool] = lambda rel: True
    prune_dirs: frozenset[str] = frozenset()


def _hash_range(f, start: int, length: int) -> str:
    f.seek(start)
    return hashlib.blake2b(f.read(length), digest_size=12).hexdigest()


def _file_hash(path: Path) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _reflink_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".sv-tmp")
    try:
        subprocess.run(
            ["cp", "--reflink=auto", "--preserve=timestamps", str(src), str(tmp)],
            check=True,
            capture_output=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _same_range(a, b, start: int, length: int) -> bool:
    a.seek(start)
    b.seek(start)
    remaining = length
    while remaining > 0:
        n = min(remaining, 1 << 20)
        if a.read(n) != b.read(n):
            return False
        remaining -= n
    return True


def _prefix_matches(src: Path, dst: Path, length: int, full: bool) -> bool:
    """True if the first ``length`` bytes of src and dst are identical (sampled unless full)."""
    with open(src, "rb") as a, open(dst, "rb") as b:
        if full or length <= SAMPLE_WINDOWS * SAMPLE_BYTES * 2:
            return _same_range(a, b, 0, length)
        if not _same_range(a, b, 0, SAMPLE_BYTES) or not _same_range(a, b, length - SAMPLE_BYTES, SAMPLE_BYTES):
            return False
        step = length // SAMPLE_WINDOWS
        return all(_same_range(a, b, i * step, SAMPLE_BYTES) for i in range(1, SAMPLE_WINDOWS))


def _append_range(src: Path, dst: Path, start: int, end: int) -> None:
    with open(src, "rb") as fi, open(dst, "ab") as fo:
        fo.seek(0, os.SEEK_END)
        if fo.tell() != start:
            raise RuntimeError(f"archive size mismatch for {dst}: {fo.tell()} != {start}")
        remaining = end - start
        offset = start
        while remaining > 0:
            try:
                n = os.copy_file_range(fi.fileno(), fo.fileno(), remaining, offset)
            except OSError:
                fi.seek(offset)
                data = fi.read(min(remaining, 1 << 20))
                n = len(data)
                fo.write(data)
            if n == 0:
                break
            offset += n
            remaining -= n


class Archive:
    def __init__(self, conn: sqlite3.Connection, archive_dir: Path):
        self.conn = conn
        self.dir = archive_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._verified_at: dict[str, float] = {}

    # -- bookkeeping -----------------------------------------------------------------
    def row(self, rel: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM archive_files WHERE path=?", (rel,)).fetchone()

    def path(self, rel: str) -> Path:
        return self.dir / rel

    def _keep_version(self, rel: str) -> None:
        cur = self.path(rel)
        if not cur.exists():
            return
        stamp = time.strftime("%Y%m%dT%H%M%S")
        dest = self.dir / ".versions" / f"{rel}.{stamp}"
        n = 1
        while dest.exists():
            n += 1
            dest = self.dir / ".versions" / f"{rel}.{stamp}-{n}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(cur, dest)
        os.utime(dest)  # the version's mtime records when it was set aside
        self.conn.execute("UPDATE archive_files SET versions = versions + 1 WHERE path=?", (rel,))

    # -- mirroring files -------------------------------------------------------------
    def mirror_file(self, source: str, src: Path, rel: str) -> bool:
        """Bring the archived copy of ``src`` up to date. Returns True if it changed."""
        try:
            st = src.stat()
        except FileNotFoundError:
            return False
        row = self.row(rel)
        dst = self.path(rel)
        now = time.time()
        unchanged = (
            row is not None
            and dst.exists()
            and row["origin_size"] == st.st_size
            and row["origin_mtime"] == st.st_mtime
            and row["origin_ino"] == st.st_ino
        )
        if unchanged:
            # A large file appended after only a sampled check gets its full comparison
            # once the interval has passed, even if it has not changed since.
            if row["verified"] != 0 or now - self._verified_at.get(rel, 0) <= FULL_VERIFY_SECONDS:
                return False
            if _prefix_matches(src, dst, dst.stat().st_size, True):
                self._verified_at[rel] = now
                self.conn.execute("UPDATE archive_files SET verified=1 WHERE path=?", (rel,))
                return False

        mode = "copy"  # also when the deferred full comparison above found a difference
        verified = 1
        if row is not None and dst.exists() and not unchanged:
            old = dst.stat().st_size
            if old == row["size"] and 0 < old <= st.st_size:
                full = old <= FULL_VERIFY_MAX or now - self._verified_at.get(rel, 0) > FULL_VERIFY_SECONDS
                if _prefix_matches(src, dst, old, full):
                    mode = "same" if st.st_size == old else "append"
                    if full:
                        self._verified_at[rel] = now
                    else:
                        verified = 0  # sampled only; a full comparison follows within the interval

        if mode == "append":
            _append_range(src, dst, row["size"], st.st_size)
        elif mode == "copy":
            if row is not None and dst.exists() and dst.stat().st_size > 0:
                self._keep_version(rel)
            _reflink_copy(src, dst)
            self._verified_at[rel] = now  # a fresh copy is identical by construction

        size = dst.stat().st_size
        with open(dst, "rb") as d:
            tail_hash = _hash_range(d, max(0, size - GUARD_BYTES), min(GUARD_BYTES, size))
            head_hash = _hash_range(d, 0, min(HEAD_BYTES, size))
        self.conn.execute(
            """INSERT INTO archive_files(path, source, origin, size, origin_dev, origin_ino,
                   origin_size, origin_mtime, head_hash, tail_hash, synced_at, origin_missing, verified)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,0,?)
               ON CONFLICT(path) DO UPDATE SET size=excluded.size, origin=excluded.origin,
                   origin_dev=excluded.origin_dev, origin_ino=excluded.origin_ino,
                   origin_size=excluded.origin_size, origin_mtime=excluded.origin_mtime,
                   head_hash=excluded.head_hash, tail_hash=excluded.tail_hash,
                   synced_at=excluded.synced_at, origin_missing=0, verified=excluded.verified,
                   index_generation = archive_files.index_generation
                       + (CASE WHEN ? = 'copy' THEN 1 ELSE 0 END)""",
            (
                rel, source, str(src), size, st.st_dev, st.st_ino, st.st_size, st.st_mtime,
                head_hash, tail_hash, time.time(), verified, mode,
            ),
        )
        return mode != "same"

    def write_export(self, source: str, rel: str, origin: str, data: bytes, append: bool,
                     versions: str = "divergent") -> bool:
        """Write data produced by a database exporter.

        ``append=True`` adds records to the end of the archived file. Otherwise the file is
        replaced. Before a replacement, the previous copy is kept under ``.versions/``:

        * ``versions="divergent"`` (transcripts): whenever the new data is not the old data
          plus more at the end. Exporters whose records update often write append-only
          logs instead, so this stays rare.
        * ``versions="never"``: for pure metadata that is re-derived from the tool each time.

        Returns False when nothing changed.
        """
        dst = self.path(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        row = self.row(rel)
        replaced = False
        if append and dst.exists():
            with open(dst, "ab") as f:
                f.write(data)
        else:
            if dst.exists():
                old = dst.read_bytes()
                if old == data:
                    return False
                if versions != "never" and not data.startswith(old):
                    self._keep_version(rel)
                replaced = True
            tmp = dst.with_name(dst.name + ".sv-tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
        size = dst.stat().st_size
        self.conn.execute(
            """INSERT INTO archive_files(path, source, origin, size, synced_at, origin_missing)
               VALUES (?,?,?,?,?,0)
               ON CONFLICT(path) DO UPDATE SET size=excluded.size, synced_at=excluded.synced_at,
                   index_generation = archive_files.index_generation + ?""",
            (rel, source, origin, size, time.time(), 1 if (replaced or (row and not append)) else 0),
        )
        return True

    # -- walking -----------------------------------------------------------------
    @staticmethod
    def walk(root: MirrorRoot) -> Iterator[tuple[Path, str]]:
        """Yield (absolute source path, archive-relative path)."""
        base = root.root
        if base.is_file():
            if root.include(base.name):
                yield base, root.prefix
            return
        if not base.is_dir():
            return
        stack = [base]
        while stack:
            d = stack.pop()
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            for e in entries:
                if e.name.endswith(".sv-tmp"):
                    continue
                try:
                    if e.is_dir(follow_symlinks=False):
                        if e.name not in root.prune_dirs:
                            stack.append(Path(e.path))
                    elif e.is_file(follow_symlinks=False):
                        rel = os.path.relpath(e.path, base)
                        if root.include(rel):
                            yield Path(e.path), f"{root.prefix}/{rel}"
                except OSError:
                    continue

    def mirror_roots(self, roots: Iterable[MirrorRoot], stop: threading.Event | None = None) -> list[str]:
        changed: list[str] = []
        for root in roots:
            seen = set()
            for src, rel in self.walk(root):
                if stop is not None and stop.is_set():
                    return changed
                seen.add(rel)
                try:
                    if self.mirror_file(root.source, src, rel):
                        changed.append(rel)
                except Exception:  # noqa: BLE001 - one bad file must not stop the sync
                    log.exception("mirror failed for %s", src)
            # Mark files whose original vanished (the archive keeps them).
            like = root.prefix.replace("%", r"\%").replace("_", r"\_") + "/%"
            for r in self.conn.execute(
                "SELECT path FROM archive_files WHERE source=? AND origin_missing=0 "
                "AND (path=? OR path LIKE ? ESCAPE '\\') AND origin IS NOT NULL",
                (root.source, root.prefix, like),
            ).fetchall():
                if r["path"] not in seen and not Path(
                    self.conn.execute(
                        "SELECT origin FROM archive_files WHERE path=?", (r["path"],)
                    ).fetchone()[0]
                ).exists():
                    self.conn.execute(
                        "UPDATE archive_files SET origin_missing=1 WHERE path=?", (r["path"],)
                    )
        return changed
