"""Import another machine's agent transcripts into the archive.

``agent-replay import-host windows /mnt/windows/Users/me [/mnt/windows/Users/other ...]``

Every source copies the profile's data into ``<source>/hosts/<host>/…`` (the first
profile) or ``<source>/hosts/<host>@<profile name>/…`` (any further profile), next to this
machine's own mirrors, and registers the files in ``archive_files``. Databases are
copied to a private scratch directory and read from there, because a database on a
read-only mount cannot be opened while it has a WAL. Nothing is written to the profile.

A WSL disk image (``ext4.vhdx``) can be given instead of a profile directory: the agent
folders of every home directory in it are extracted with ``qemu-img`` and ``debugfs``
(no root needed) and imported, one profile per user.

The import is idempotent and safe to interrupt: files are copied atomically, unchanged
files are skipped, and database exports are rewritten only when the database changed.
It only writes short transactions, so it can run while the collector is active; the
collector (or ``agent-replay sync``) parses the new files.
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

from .archive import Archive
from .config import Config
from .db import connect_writer
from .sources import all_sources
from .sources.base import HostImport, scratch_dir

log = logging.getLogger(__name__)

# Agent folders worth taking out of a Linux disk image, relative to a home directory.
IMAGE_DIRS = (
    ".codex", ".claude", ".gptcode", ".cursor", ".gemini", ".grok", ".t3", ".hermes",
    ".config/Cursor", ".config/cursor", ".config/Code", ".config/Claude", ".vscode-server/data/User",
    ".local/share/opencode", ".local/share/agentswarm",
)
RETRIES = 5


def import_host(cfg: Config, host: str, profiles: list[Path], only: set[str] | None = None,
                full: bool = False) -> dict[str, int]:
    """Copy each profile's data into the archive. Returns changed files per source."""
    for p in profiles:
        if not p.exists():
            raise FileNotFoundError(f"{p} does not exist (is the disk mounted?)")
    conn = connect_writer(cfg.db_path)
    archive = Archive(conn, cfg.archive_dir)
    sources = [s for s in all_sources(cfg.disabled_sources) if only is None or s.name in only]
    totals: dict[str, int] = {}
    scratch_base = cfg.data_dir / "tmp"
    try:
        n = 0
        for profile in profiles:
            if profile.is_file() and profile.suffix.lower() == ".vhdx":
                tmp = scratch_dir(scratch_base)
                try:
                    for user, home in extract_image(profile, tmp):
                        segment = host if n == 0 else f"{host}@{user}"
                        _import_profile(archive, conn, sources, segment, home, scratch_base, full, totals)
                        n += 1
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
                continue
            segment = host if n == 0 else f"{host}@{profile.name}"
            _import_profile(archive, conn, sources, segment, profile, scratch_base, full, totals)
            n += 1
    finally:
        conn.close()
        try:
            scratch_base.rmdir()
        except OSError:
            pass
    return totals


def _import_profile(archive, conn, sources, segment: str, profile: Path, scratch_base: Path, full: bool,
                    totals: dict[str, int]) -> None:
    log.info("importing %s as host %s", profile, segment)
    for src in sources:
        tmp = scratch_dir(scratch_base)
        imp = HostImport(archive=archive, conn=conn, host=segment, profile=profile, tmp=tmp, full=full)
        try:
            changed = _with_retry(lambda: src.host_import(imp))
        except Exception:  # noqa: BLE001 - one broken store must not stop the others
            log.exception("import failed for %s from %s", src.name, profile)
            changed = []
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if changed:
            log.info("%s: %d files changed", src.name, len(changed))
        totals[src.name] = totals.get(src.name, 0) + len(changed)


def _with_retry(fn):
    """Run a source import, retrying if the collector holds the write lock for too long."""
    for attempt in range(RETRIES):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or attempt == RETRIES - 1:
                raise
            log.warning("index is busy (%s); retrying", exc)
            time.sleep(5 * (attempt + 1))
    return []


# -- WSL disk images ----------------------------------------------------------------------
def extract_image(vhdx: Path, tmp: Path) -> list[tuple[str, Path]]:
    """Extract the agent folders of each home directory in an ext4 VHDX. Returns (user, home)."""
    raw = tmp / "disk.raw"
    subprocess.run(["qemu-img", "convert", "-O", "raw", str(vhdx), str(raw)], check=True,
                   capture_output=True)
    homes = [("root", "/root")] + [(u, f"/home/{u}") for u in _ls(raw, "/home")]
    out = []
    for user, home in homes:
        dest = tmp / "homes" / user
        found = False
        for rel in IMAGE_DIRS:
            parent = Path(rel).parent
            if Path(rel).name not in _ls(raw, f"{home}/{parent}".rstrip("/.") if str(parent) != "." else home):
                continue
            target = dest / parent
            target.mkdir(parents=True, exist_ok=True)
            # rdump prints harmless ownership errors when not run as root.
            subprocess.run(["debugfs", "-R", f"rdump {home}/{rel} {target}", str(raw)], capture_output=True)
            found = True
        if found:
            out.append((user, dest))
    raw.unlink(missing_ok=True)
    return out


def _ls(raw: Path, path: str) -> list[str]:
    r = subprocess.run(["debugfs", "-R", f"ls -p {path}", str(raw)], capture_output=True, text=True)
    names = []
    for line in r.stdout.splitlines():
        # /inode/mode/uid/gid/name/size/
        parts = line.strip().strip("/").split("/")
        if len(parts) >= 5 and parts[4] not in (".", ".."):
            names.append(parts[4])
    return names
