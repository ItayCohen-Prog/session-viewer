"""The collector: archive → index → segments → embeddings → map.

It is the only process that writes to the index database. ``run_once`` handles everything
new since the last run and returns; a systemd timer starts it at night. ``run_forever`` is
the always-on alternative: it reacts to file-system events (inotify via watchfiles) and
also rescans on a timer, so a missed event only delays an update.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time

import orjson

from . import pressure
from .archive import Archive
from .config import STATE_DIR, Config
from .db import connect_writer, get_meta, set_meta
from .indexer import Indexer
from .sources import all_sources
from .sources.base import ExportContext

log = logging.getLogger(__name__)

RESCAN_SECONDS = 300          # full walk of every source even without events
EXPORT_SECONDS = 30           # poll database-backed sources
MIN_SYNC_INTERVAL = 5         # coalesce bursts of file events
WHOLE_FILE_MIN_INTERVAL = 60  # live T3 threads etc. are re-parsed at most once a minute
FINALIZE_INTERVAL = 60        # cross-source reconciliation at most once a minute
EMBED_IDLE_SECONDS = 90       # embed a session's new turns once it has been quiet this long
EMBED_INTERVAL = 180          # run the embedder at most this often
EMBED_SLICE = 1500            # segments per embedder run while a backlog remains
MAP_MIN_INTERVAL = 1200       # full map rebuilds are at most this frequent
MAP_MAX_INTERVAL = 6 * 3600
MAP_NEEDS_SECONDS = 600       # a night run doesn't start a rebuild this close to its end


class Collector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.conn = connect_writer(cfg.db_path)
        self.archive = Archive(self.conn, cfg.archive_dir)
        self.sources = all_sources(cfg.disabled_sources)
        self.indexer = Indexer(self.conn, self.archive, self.sources)
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._dirty_paths: set[str] = set()
        self._lock = threading.Lock()
        self.status: dict = {"state": "starting", "pid": os.getpid(), "started_at": time.time()}
        self._embedder = None
        self._last_embed = 0.0
        self._finalize_due = False
        self._last_finalize = 0.0
        # Map rebuilds run on their own thread and connection (see start_map_build).
        self._map_thread: threading.Thread | None = None
        self._map_job: dict = {}
        self._map_retry_at = 0.0

    # -- steps -----------------------------------------------------------------------
    def sync_archive(self, full: bool = False, walk: bool = True, dirty: set[str] | None = None) -> list[str]:
        """Mirror files and run database exports.

        ``walk=False`` mirrors only the ``dirty`` paths reported by the file watcher
        instead of walking every source tree.
        """
        changed: list[str] = []
        for src in self.sources:
            if self._stop.is_set():
                break
            roots = src.mirror_roots()
            try:
                if walk:
                    changed += self.archive.mirror_roots(roots, stop=self._stop)
                elif dirty:
                    changed += self._mirror_dirty(src.name, roots, dirty)
            except Exception:  # noqa: BLE001
                log.exception("mirror failed for %s", src.name)
            try:
                ctx = ExportContext(self.archive, self.conn, full=full)
                changed += src.export(ctx) or []
            except Exception:  # noqa: BLE001
                log.exception("export failed for %s", src.name)
        return changed

    def _mirror_dirty(self, source: str, roots, dirty: set[str]) -> list[str]:
        out = []
        for path in dirty:
            for root in roots:
                base = str(root.root)
                if path == base and root.root.is_file():
                    rel = root.prefix
                elif path.startswith(base + "/"):
                    rel_in = path[len(base) + 1:]
                    if any(part in root.prune_dirs for part in rel_in.split("/")[:-1]):
                        break
                    if not root.include(rel_in):
                        break
                    rel = f"{root.prefix}/{rel_in}"
                else:
                    continue
                p = root.root if root.root.is_file() else root.root / path[len(base) + 1:]
                if p.is_file():
                    try:
                        if self.archive.mirror_file(source, p, rel):
                            out.append(rel)
                    except Exception:  # noqa: BLE001
                        log.exception("mirror failed for %s", p)
                break
        return out

    def index(self, budget: float | None = None, settle: float = 0.0) -> int:
        """Parse changed archive files. Cross-source reconciliation (mirrors, links, sender
        models) runs after changes, at most once per ``settle`` seconds."""
        n = self.indexer.run(limit_seconds=budget, stop=self._stop)
        if n:
            self._finalize_due = True
        if self._finalize_due and time.time() - self._last_finalize >= settle:
            self.indexer.finalize()
            self._finalize_due = False
            self._last_finalize = time.time()
        return n

    def segment(self) -> int:
        from .segmenter import build_segments

        return build_segments(self.conn, stop=self._stop)

    def embedder(self):
        if self._embedder is None:
            from .embedder import make_embedder

            self._embedder = make_embedder(self.cfg)
            self._embedder.background = True
        return self._embedder

    def _set_paused(self, reason: str | None) -> None:
        """Note (once per change) that background work is waiting for other programs."""
        was = self.status.get("paused")
        if reason:
            if not was:
                log.info("background work paused: %s", reason)
            self.status["paused"] = reason
        elif was:
            log.info("background work resumed")
            self.status.pop("paused", None)

    def embed(self, force_now: bool = False) -> int:
        from .embedder import EmbeddingPaused, embed_pending

        now = time.time()
        if not force_now and now - self._last_embed < EMBED_INTERVAL:
            return 0
        quiet = 0 if force_now else EMBED_IDLE_SECONDS
        # Work through a big backlog in slices so syncing keeps up in between.
        try:
            n = embed_pending(self.conn, self.embedder(), quiet_seconds=quiet, stop=self._stop,
                              max_rows=None if force_now else EMBED_SLICE)
        except EmbeddingPaused as exc:
            self._last_embed = now
            self._set_paused(str(exc))  # tried again on the next run
            return exc.sessions_done
        # Set only once it worked, so a failed run is retried (and reported) next cycle.
        self._last_embed = now
        self._set_paused(None)
        if not force_now and n and self._embed_backlog():
            self._last_embed = 0.0
            self._wake.set()
        return n

    def _embed_backlog(self) -> bool:
        from .embedder import embedding_tag

        return self.conn.execute(
            """SELECT 1 FROM segments g LEFT JOIN embeddings e ON e.segment_id = g.id
               WHERE e.segment_id IS NULL OR e.text_hash <> g.text_hash OR e.model <> ? LIMIT 1""",
            (embedding_tag(self.cfg),),
        ).fetchone() is not None

    def _map_due(self) -> bool:
        from .embedder import embedding_tag

        last = float(get_meta(self.conn, "map_built_at", "0") or 0)
        pending = int(get_meta(self.conn, "map_pending", "0") or 0)
        now = time.time()
        settings_changed = get_meta(self.conn, "map_tag") != embedding_tag(self.cfg) and not self._embed_backlog()
        return settings_changed or last == 0 or (
            pending > 0
            and (now - last > MAP_MAX_INTERVAL or (now - last > MAP_MIN_INTERVAL and pending >= 25))
        )

    def _rebuild(self, conn) -> bool:
        from .mapper import build_map
        from .titler import generate_titles

        try:
            generate_titles(conn, self.cfg)
        except Exception:  # noqa: BLE001
            log.exception("titling failed")
        return build_map(conn, self.cfg)

    def _map_built(self, started: float, pending_before: int) -> None:
        set_meta(self.conn, "map_built_at", str(started))
        # Sessions embedded while the rebuild ran were not part of it: they stay pending.
        pending = int(get_meta(self.conn, "map_pending", "0") or 0)
        set_meta(self.conn, "map_pending", str(max(0, pending - pending_before)))

    def build_map(self, force: bool = False) -> bool:
        """Rebuild the map now, on this thread (used by the CLI)."""
        if not (force or self._map_due()):
            return False
        started = time.time()
        pending = int(get_meta(self.conn, "map_pending", "0") or 0)
        built = self._rebuild(self.conn)
        if built:
            self._map_built(started, pending)
        return built

    def start_map_build(self) -> None:
        """Start a rebuild in the background when one is due.

        A rebuild takes minutes (layout, then naming topics over the network); on its own
        thread and connection it never holds up copying and indexing. It writes the new map
        in one short transaction at the end.
        """
        if self._map_thread is not None or time.time() < self._map_retry_at or not self._map_due():
            return
        if pressure.memory_blocker(starting=True):  # a rebuild needs a few GB; wait for room
            return
        job = {"started": time.time(), "pending": int(get_meta(self.conn, "map_pending", "0") or 0),
               "built": False}

        def work() -> None:
            conn = connect_writer(self.cfg.db_path)
            try:
                job["built"] = self._rebuild(conn)
            except Exception:  # noqa: BLE001
                log.exception("map build failed")
            finally:
                conn.close()
                self._wake.set()

        self._map_job = job
        self._map_thread = threading.Thread(target=work, daemon=True, name="map")
        self._map_thread.start()
        self.write_status(map_build_started_at=job["started"])

    def finish_map_build(self) -> None:
        """Record a finished background rebuild."""
        t = self._map_thread
        if t is None or t.is_alive():
            return
        self._map_thread = None
        job = self._map_job
        if job["built"]:
            self._map_built(job["started"], job["pending"])
            # The rebuild replaced the map with what existed when it started; sessions placed
            # since then go back next to their neighbours.
            from .mapper import place_new_sessions

            place_new_sessions(self.conn, self.cfg)
        else:
            self._map_retry_at = time.time() + 600
        self.status.pop("map_build_started_at", None)
        self.write_status()

    def write_status(self, **extra) -> None:
        self.status.update(extra)
        self.status["updated_at"] = time.time()
        try:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = STATE_DIR / "status.json.tmp"
            tmp.write_bytes(orjson.dumps(self.status))
            os.replace(tmp, STATE_DIR / "status.json")
            set_meta(self.conn, "collector_status", orjson.dumps(self.status).decode())
        except Exception:  # noqa: BLE001
            log.debug("status write failed", exc_info=True)

    # -- one pass ------------------------------------------------------------------------
    def run_once(self, until: float | None = None) -> bool:
        """Handle everything new since the last run, then return.

        Each file, session and batch of embeddings is committed as it is done, so a run that
        is stopped (SIGTERM) loses nothing and the next one goes on from there. Returns False
        if work was left: it was stopped, or embedding or the map waits for other programs.
        ``until`` is when the run will be stopped; no map rebuild starts just before that.
        """
        in_map = False

        def on_signal(*_) -> None:
            self.stop()
            if in_map:  # the map is written in one transaction at the very end
                raise KeyboardInterrupt

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, on_signal)
        t0 = time.time()
        left: list[str] = []
        last = [t0, time.process_time()]

        def done(what: str) -> None:
            now, cpu = time.time(), time.process_time()
            log.info("%s in %.1fs (%.1fs of CPU)", what, now - last[0], cpu - last[1])
            last[:] = now, cpu

        try:
            self.write_status(state="syncing")
            changed = self.sync_archive()
            done(f"archived {len(changed)} changed files")
            n = self.indexer.run(stop=self._stop)
            if not self._stop.is_set():
                self.indexer.finalize()
                done(f"indexed {n} files")
            if not self._stop.is_set():
                done(f"split {self.segment()} sessions into turns")
            if not self._stop.is_set():
                self.write_status(state="embedding")
                added = self.embed(force_now=True)
                self._place(added)
                done(f"embedded {added} sessions")
                if self.status.get("paused"):
                    left.append(self.status["paused"])
            if not self._stop.is_set() and not left and self._map_due():
                blocker = pressure.memory_blocker(starting=True)
                if blocker:
                    left.append(blocker)
                elif until is not None and until - time.time() < MAP_NEEDS_SECONDS:
                    left.append("too late to rebuild the map")
                else:
                    self.write_status(state="mapping")
                    in_map = True
                    self.build_map()
                    in_map = False
                    done("rebuilt the map")
        except KeyboardInterrupt:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
        except Exception as exc:  # noqa: BLE001
            log.exception("run failed")
            left.append(repr(exc)[:500])
        finally:
            in_map = False
            if self._embedder is not None:
                self._embedder.close()
        if self._stop.is_set():
            left.append("stopped")
        self.write_status(state="idle", last_run_at=t0, last_run_seconds=round(time.time() - t0),
                          last_run_cpu_seconds=round(time.process_time()),
                          last_run_result="complete" if not left else "to be continued: " + "; ".join(left),
                          **self.counts())
        log.info("run %s after %.0fs, %.0fs of CPU", self.status["last_run_result"],
                 time.time() - t0, time.process_time())
        return not left

    def _place(self, added: int) -> None:
        """Title newly embedded sessions and put them on the current map."""
        if not added:
            return
        from .mapper import place_new_sessions
        from .titler import generate_titles

        if self._map_thread is None:  # a running rebuild titles sessions itself
            try:
                generate_titles(self.conn, self.cfg)
            except Exception:  # noqa: BLE001 - titles are cosmetic
                log.exception("titling failed")
        set_meta(self.conn, "map_pending", str(int(get_meta(self.conn, "map_pending", "0") or 0) + added))
        place_new_sessions(self.conn, self.cfg)

    # -- loop --------------------------------------------------------------------------
    def _watch_thread(self) -> None:
        try:
            from watchfiles import watch
        except ImportError:
            return
        paths = []
        for s in self.sources:
            for p in s.watch_paths():
                target = p if p.exists() else p.parent
                if target.exists() and str(target) not in paths:
                    paths.append(str(target))
        if not paths:
            return
        log.info("watching %d paths", len(paths))
        try:
            for changes in watch(*paths, stop_event=self._stop, debounce=2000, step=500,
                                 recursive=True, ignore_permission_denied=True):
                with self._lock:
                    self._dirty_paths.update(p for _, p in changes)
                self._wake.set()
        except Exception:  # noqa: BLE001
            log.exception("watcher stopped")

    def run_forever(self) -> None:
        self.indexer.whole_file_min_interval = WHOLE_FILE_MIN_INTERVAL
        signal.signal(signal.SIGTERM, lambda *_: self.stop())
        signal.signal(signal.SIGINT, lambda *_: self.stop())
        threading.Thread(target=self._watch_thread, daemon=True, name="watch").start()
        last_walk = 0.0
        last_sync = 0.0
        self.write_status(state="running")
        self._wake.set()  # first pass right away
        while not self._stop.is_set():
            self._wake.wait(timeout=EXPORT_SECONDS)
            self._wake.clear()
            if self._stop.is_set():
                break
            since = time.time() - last_sync
            if since < MIN_SYNC_INTERVAL:
                self._stop.wait(MIN_SYNC_INTERVAL - since)
            now = time.time()
            try:
                walk = now - last_walk > RESCAN_SECONDS
                with self._lock:
                    dirty, self._dirty_paths = self._dirty_paths, set()
                self.write_status(state="syncing")
                self.sync_archive(walk=walk, dirty=dirty)
                last_sync = now
                if walk:
                    last_walk = now
                n = self.index(budget=120, settle=FINALIZE_INTERVAL)
                if n:
                    self.write_status(last_index_files=n, last_index_at=time.time())
                if self.indexer.budget_exhausted:
                    self._wake.set()  # keep going on the next loop without waiting
                self.segment()
                self.write_status(state="embedding")
                self._place(self.embed())
                self.finish_map_build()
                self.start_map_build()
                self.status.pop("error", None)  # a good cycle clears the last failure
                self.write_status(state="idle", last_cycle=time.time(), **self.counts())
            except Exception as exc:  # noqa: BLE001
                from .embedder import EmbeddingError

                if isinstance(exc, EmbeddingError):  # expected while the GPU is busy; retried
                    log.warning("collector cycle failed: %s", exc)
                else:
                    log.exception("collector cycle failed")
                self.write_status(state="error", error=repr(exc)[:500])
                self._stop.wait(10)
        if self._embedder is not None:
            self._embedder.close()
        self.write_status(state="stopped")

    def counts(self) -> dict:
        c = self.conn
        return {
            "sessions": c.execute("SELECT count(*) FROM sessions WHERE n_messages>0").fetchone()[0],
            "messages": c.execute("SELECT count(*) FROM messages").fetchone()[0],
            "archive_files": c.execute("SELECT count(*) FROM archive_files").fetchone()[0],
            "segments": c.execute("SELECT count(*) FROM segments").fetchone()[0],
            "embedded": c.execute("SELECT count(*) FROM embeddings").fetchone()[0],
        }

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
