"""Parse archived files into the index (sessions, messages, links)."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path

import orjson

from .archive import Archive
from .model import TEXT_CAPS, Msg, provider_for_model, strip_binary
from .sources.base import ParseJob, Source

log = logging.getLogger(__name__)

_COLS = ("uid, session_id, seq, ts, kind, final, author_kind, author, recipient, direction, provider, model, "
         "tool, link_session, nkey, text, text_len, inherited, src, raw_ref")
_INSERT = f"INSERT OR IGNORE INTO messages({_COLS}) VALUES ({','.join('?' * 20)})"
_CHANGED = " OR ".join(
    f"messages.{c} IS NOT excluded.{c}"
    for c in ("seq", "ts", "kind", "final", "author_kind", "author", "recipient", "direction", "provider",
              "model", "tool", "link_session", "nkey", "text", "text_len", "inherited", "src", "raw_ref")
)
_UPSERT = (
    f"INSERT INTO messages({_COLS}) VALUES ({','.join('?' * 20)}) ON CONFLICT(uid) DO UPDATE SET "
    + ", ".join(f"{c}=excluded.{c}" for c in _COLS.split(", ") if c not in ("uid", "session_id"))
    + f" WHERE {_CHANGED} RETURNING id"
)
_MIN_FIELDS = {"started_at"}
_MAX_FIELDS = {"updated_at"}
_SET_FIELDS = (
    "harness", "provider", "model", "title", "project", "git_branch", "parent_id", "root_id",
    "relation", "origin", "archive_path", "hidden",
)


class Indexer:
    def __init__(self, conn: sqlite3.Connection, archive: Archive, sources: list[Source]):
        self.conn = conn
        self.archive = archive
        self.sources = sources
        self._touched: set[str] = set()
        # Sessions whose messages, title or visibility changed (needs re-segmenting); a
        # metadata-only update (e.g. a thread list re-export) does not bump content_version.
        self._changed: set[str] = set()
        self._sessions: dict[str, dict] = {}
        self._next_seq: dict[str, int] = {}
        self._last_output: dict[str, int | None] = {}
        self._last_ts: dict[str, float | None] = {}
        # Set while a file is being re-parsed from the start: rows are upserted by uid so
        # message ids stay stable, and rows that disappeared are removed afterwards.
        self._reparse: str | None = None
        self._seen: set[str] = set()
        self.budget_exhausted = False
        # The daemon sets this so a file that must be re-parsed whole (records update
        # earlier ones, e.g. a live T3 thread) is parsed at most once per interval.
        self.whole_file_min_interval = 0.0

    # -- public API for parsers ---------------------------------------------------
    def upsert_session(self, sid: str, source: str, rel: str, fields: dict) -> None:
        cur = self._sessions.get(sid)
        if cur is None:
            row = self.conn.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
            if row is None:
                cur = {"id": sid, "source": source, "archive_path": rel, "extra": {}, "_new": True}
            else:
                cur = dict(row)
                cur["extra"] = orjson.loads(row["extra"]) if row["extra"] else {}
            self._sessions[sid] = cur
        for key, value in fields.items():
            if value is None:
                continue
            if key == "extra":
                cur["extra"].update(value)
            elif key == "title":
                rank = fields.get("title_rank", 1)
                if rank >= cur["extra"].get("_title_rank", 0):
                    title = " ".join(str(value).split())[:300]
                    if title:
                        if title != cur.get("title"):
                            self._changed.add(sid)
                        cur["title"] = title
                        cur["extra"]["_title_rank"] = rank
            elif key == "title_rank":
                continue
            elif key in _MIN_FIELDS:
                cur[key] = value if cur.get(key) is None else min(cur[key], value)
            elif key in _MAX_FIELDS:
                cur[key] = value if cur.get(key) is None else max(cur[key], value)
            elif key in _SET_FIELDS:
                if key == "hidden" and value != cur.get("hidden"):
                    self._changed.add(sid)
                cur[key] = value
            else:
                cur["extra"][key] = value
        self._touched.add(sid)

    def add_message(self, sid: str, rel: str, m: Msg) -> None:
        if sid not in self._sessions:
            # Parsers should declare the session first; make sure a row exists.
            self.upsert_session(sid, rel.split("/", 1)[0], rel, {})
        sess = self._sessions[sid]
        if not sess.get("title") and not m.inherited and (
            m.kind == "user" or (m.kind == "agent" and m.direction == "in")
        ):
            title = " ".join(m.text.split())[:120]
            if title:
                sess["title"] = title
                sess["extra"]["_title_rank"] = 0
        if m.ts is None:
            # Some tools only time-stamp prompts: an undated message takes the time of the
            # message before it, so it sorts and pages correctly in time-ordered views.
            m.ts = self._last_ts.get(sid)
        else:
            self._last_ts[sid] = m.ts
        if m.ts is not None:
            if sess.get("started_at") is None or m.ts < sess["started_at"]:
                sess["started_at"] = m.ts
            if sess.get("updated_at") is None or m.ts > sess["updated_at"]:
                sess["updated_at"] = m.ts
        uid = f"{sid}#{m.native_id}"
        text = strip_binary(m.text or "")
        text_len = len(text)
        cap = TEXT_CAPS.get(m.kind, 20_000)
        if text_len > cap:
            text = text[:cap]
        inherited = m.inherited
        if m.global_key and not inherited:
            hit = self.conn.execute(
                "SELECT 1 FROM messages WHERE nkey=? AND session_id<>? AND inherited=0 LIMIT 1", (m.global_key, sid)
            ).fetchone()
            inherited = hit is not None
        provider = m.provider or provider_for_model(m.model)
        if sid not in self._next_seq:
            row = self.conn.execute(
                "SELECT max(seq), (SELECT last_output_id FROM sessions WHERE id=?), "
                "(SELECT ts FROM messages WHERE session_id=? AND ts IS NOT NULL ORDER BY seq DESC LIMIT 1) "
                "FROM messages WHERE session_id=?",
                (sid, sid, sid),
            ).fetchone()
            self._next_seq[sid] = (row[0] if row[0] is not None else -1) + 1
            self._last_output[sid] = row[1]
            self._last_ts.setdefault(sid, row[2])
        values = (
            uid, sid, self._next_seq[sid], m.ts, m.kind, 1 if m.final else 0, m.author_kind,
            m.author, m.recipient, m.direction, provider, m.model, m.tool, m.link_session,
            m.global_key, text, text_len, 1 if inherited else 0, rel, m.raw_ref,
        )
        if self._reparse is not None:
            if uid in self._seen:
                return
            self._seen.add(uid)
            row = self.conn.execute(_UPSERT, values).fetchone()
            if row:
                self._changed.add(sid)  # inserted or actually different
            new_id = row[0] if row else self.conn.execute(
                "SELECT id FROM messages WHERE uid=?", (uid,)).fetchone()[0]
        else:
            cur = self.conn.execute(_INSERT, values)
            if cur.rowcount == 0:
                return  # already ingested (idempotent re-parse)
            new_id = cur.lastrowid
            self._changed.add(sid)
        self._next_seq[sid] += 1
        if inherited:
            return
        # The last visible output of each turn is the "final" answer, unless the source
        # marks it as progress commentary.
        if m.kind == "output":
            if m.final is False:
                return
            prev = self._last_output.get(sid)
            if prev:
                self.conn.execute("UPDATE messages SET final=0 WHERE id=?", (prev,))
            self.conn.execute("UPDATE messages SET final=1 WHERE id=?", (new_id,))
            self._last_output[sid] = new_id
        elif m.kind == "event" and m.tool in ("run_status", "run_interrupt_request", "run_interrupt_result"):
            # The run may stop after an apparently complete progress update.
            # Retract only this turn's candidate. A later answer can still
            # become final if the agent recovers after the interruption.
            prev = self._last_output.get(sid)
            if prev:
                self.conn.execute("UPDATE messages SET final=0 WHERE id=?", (prev,))
            self._last_output[sid] = None
        elif (m.kind == "user" or (m.kind == "agent" and m.direction == "in")
              or (m.kind == "event" and m.tool == "missing_prompt")):
            self._last_output[sid] = None

    def add_link(self, src: str, dst: str, kind: str, message_uid: str | None, ts) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO links(src, dst, kind, message_uid, ts) VALUES (?,?,?,?,?)",
            (src, dst, kind, message_uid, ts),
        )

    # -- driving ------------------------------------------------------------------
    def source_for(self, rel: str) -> Source | None:
        for s in self.sources:
            if s.handles(rel):
                return s
        return None

    def pending(self) -> list[sqlite3.Row]:
        rows = self.conn.execute(
            "SELECT path, size, indexed_size, index_generation, parse_state, origin_ino FROM archive_files"
        ).fetchall()
        # Source by source. Within a folder the older file first (btrfs numbers files in the
        # order they are created): when a session and its continuation arrive in the same run,
        # the history they share belongs to the one that is parsed first.
        return sorted(rows, key=lambda r: (r["path"].split("/")[:2], r["origin_ino"] or 0, r["path"]))

    def run(self, limit_seconds: float | None = None, only: set[str] | None = None,
            stop: threading.Event | None = None) -> int:
        started = time.monotonic()
        done = 0
        self.budget_exhausted = False
        for row in self.pending():
            if stop is not None and stop.is_set():
                break
            rel = row["path"]
            if only is not None and rel not in only:
                continue
            src = self.source_for(rel)
            if src is None:
                continue
            state = orjson.loads(row["parse_state"]) if row["parse_state"] else {}
            gen = row["index_generation"]
            fresh = state.get("_gen") != gen or state.get("_pv") != src.parser_version
            if not fresh and row["indexed_size"] == row["size"]:
                continue
            check = getattr(src, "is_incremental", None)
            if not (check(rel) if check else getattr(src, "incremental", True)):
                # Re-parsed whole anyway, so a replaced file (new generation) waits for the
                # interval like an appended one; only a parser upgrade goes straight through.
                if (state.get("_pv") == src.parser_version
                        and time.time() - state.get("_t", 0) < self.whole_file_min_interval):
                    continue
                fresh = True
            if limit_seconds is not None and time.monotonic() - started > limit_seconds:
                self.budget_exhausted = True
                break
            self._index_file(src, rel, row, state if not fresh else {}, fresh)
            done += 1
        return done

    def _index_file(self, src: Source, rel: str, row, state: dict, fresh: bool) -> None:
        path = self.archive.path(rel)
        if not path.exists():
            return
        start = 0 if fresh else row["indexed_size"]
        job = ParseJob(self, rel, Path(path), start, state)
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            if fresh:
                self._reparse = rel
                self._seen = set()
                for sid, first in self.conn.execute(
                    "SELECT session_id, min(seq) FROM messages WHERE src=? GROUP BY session_id", (rel,)
                ).fetchall():
                    self.conn.execute("UPDATE sessions SET last_output_id=NULL WHERE id=?", (sid,))
                    self._touched.add(sid)
                    self._next_seq[sid] = first
                    self._last_ts[sid] = None
                    self._last_output[sid] = None
                self.conn.execute("UPDATE messages SET final=0 WHERE src=? AND final=1", (rel,))
            src.parse(job)
            if fresh:
                self.conn.execute("CREATE TEMP TABLE IF NOT EXISTS seen_uids(uid TEXT PRIMARY KEY)")
                self.conn.execute("DELETE FROM seen_uids")
                self.conn.executemany("INSERT OR IGNORE INTO seen_uids(uid) VALUES (?)",
                                      ((u,) for u in self._seen))
                gone = self.conn.execute(
                    "SELECT DISTINCT session_id FROM messages WHERE src=? AND uid NOT IN (SELECT uid FROM seen_uids)",
                    (rel,),
                ).fetchall()
                if gone:
                    self.conn.execute(
                        "DELETE FROM messages WHERE src=? AND uid NOT IN (SELECT uid FROM seen_uids)", (rel,))
                    self._touched.update(r[0] for r in gone)
                    self._changed.update(r[0] for r in gone)
            job.state["_gen"] = row["index_generation"]
            job.state["_pv"] = src.parser_version
            job.state["_t"] = time.time()
            self.conn.execute(
                "UPDATE archive_files SET indexed_size=?, parse_state=?, index_error=NULL WHERE path=?",
                (job.consumed, orjson.dumps(job.state).decode(), rel),
            )
            self._flush_sessions()
            self.conn.execute("COMMIT")
            self._reparse = None
            self._seen = set()
        except Exception as exc:  # noqa: BLE001
            self.conn.execute("ROLLBACK")
            self._reparse = None
            self._last_ts.clear()
            self._sessions.clear()
            self._next_seq.clear()
            self._last_output.clear()
            self._touched.clear()
            self._changed.clear()
            log.exception("parse failed for %s", rel)
            self.conn.execute(
                "UPDATE archive_files SET index_error=? WHERE path=?", (repr(exc)[:2000], rel)
            )

    def _flush_sessions(self) -> None:
        for sid in self._touched:
            s = self._sessions.get(sid)
            if s is None:
                row = self.conn.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
                if row is None:
                    continue
                s = dict(row)
                s["extra"] = orjson.loads(row["extra"]) if row["extra"] else {}
            # Messages before the first dated one take the session's earliest time (or, with
            # no dated message at all, the session's own time).
            fallback = s.get("started_at") or s.get("updated_at")
            self.conn.execute(
                "UPDATE messages SET ts = coalesce((SELECT min(ts) FROM messages WHERE session_id=? AND ts IS NOT NULL), ?) "
                "WHERE session_id=? AND ts IS NULL",
                (sid, fallback, sid),
            )
            counts = {
                k: n
                for k, n in self.conn.execute(
                    "SELECT kind, count(*) FROM messages WHERE session_id=? AND inherited=0 GROUP BY kind",
                    (sid,),
                )
            }
            models = [
                (m, p, n)
                for m, p, n in self.conn.execute(
                    "SELECT model, provider, count(*) FROM messages WHERE session_id=? AND inherited=0 "
                    "AND author_kind='model' AND model IS NOT NULL AND model<>'<synthetic>' "
                    "GROUP BY model, provider ORDER BY 3 DESC",
                    (sid,),
                )
            ]
            if models:
                s["model"] = models[0][0]
                s["provider"] = models[0][1] or s.get("provider")
            model_list = sorted({m for m, _, _ in models})
            providers = sorted({p for _, p, _ in models if p} | ({s["provider"]} if s.get("provider") else set()))
            self.conn.execute(
                """INSERT INTO sessions(id, source, harness, provider, model, models, providers, title,
                       project, git_branch, started_at, updated_at, parent_id, root_id, relation, origin,
                       archive_path, counts, n_messages, extra, content_version, hidden, last_output_id)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?,?)
                   ON CONFLICT(id) DO UPDATE SET harness=excluded.harness, provider=excluded.provider,
                       model=excluded.model, models=excluded.models, providers=excluded.providers,
                       title=excluded.title, project=excluded.project, git_branch=excluded.git_branch,
                       started_at=excluded.started_at, updated_at=excluded.updated_at,
                       parent_id=excluded.parent_id, root_id=excluded.root_id, relation=excluded.relation,
                       origin=excluded.origin, archive_path=excluded.archive_path, counts=excluded.counts,
                       n_messages=excluded.n_messages, extra=excluded.extra,
                       content_version=sessions.content_version + ?, hidden=excluded.hidden,
                       last_output_id=excluded.last_output_id""",
                (
                    sid, s["source"], s.get("harness"), s.get("provider"), s.get("model"),
                    orjson.dumps(model_list).decode(), orjson.dumps(providers).decode(), s.get("title"),
                    s.get("project"), s.get("git_branch"), s.get("started_at"), s.get("updated_at"),
                    s.get("parent_id"), s.get("root_id"), s.get("relation"), s.get("origin"),
                    s.get("archive_path"), orjson.dumps(counts).decode(), sum(counts.values()),
                    orjson.dumps(s["extra"]).decode(), s.get("hidden") or 0,
                    self._last_output.get(sid, s.get("last_output_id")),
                    1 if sid in self._changed else 0,
                ),
            )
        self._touched.clear()
        self._changed.clear()
        self._sessions.clear()

    def finalize(self) -> None:
        for s in self.sources:
            try:
                s.finalize(self)
            except Exception:  # noqa: BLE001
                log.exception("finalize failed for %s", s.name)
        try:
            self._attribute_linked_agents()
        except Exception:  # noqa: BLE001
            log.exception("agent attribution failed")

    def _attribute_linked_agents(self) -> None:
        """Agent messages whose sender session is known (``link_session``) get its model.

        A reply was written by the agent it links to; a prompt received from another agent
        by the model of the matching outgoing message there, else that session's model.
        """
        rows = self.conn.execute(
            """SELECT m.id, m.direction,
                      (SELECT o.model FROM messages o WHERE o.link_session = m.session_id AND o.session_id = m.link_session
                         AND o.kind = 'agent' AND o.direction = 'out' AND o.model IS NOT NULL LIMIT 1),
                      s.model
               FROM messages m JOIN sessions s ON s.id = m.link_session
               WHERE m.kind = 'agent' AND m.direction IN ('in', 'reply') AND m.model IS NULL
                 AND m.author_kind = 'model' AND s.model IS NOT NULL
                 AND s.models NOT IN ('', '[]')  -- a mutable session default names no turn"""
        ).fetchall()
        updates = []
        for mid, direction, out_model, linked_model in rows:
            model = (out_model or linked_model) if direction == "in" else linked_model
            if model:
                updates.append((model, provider_for_model(model), model, mid))
        if updates:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                self.conn.executemany(
                    "UPDATE messages SET model=?, provider=coalesce(provider, ?), "
                    "author=CASE WHEN author IS NULL OR author IN ('sub-agent','parent agent') THEN ? ELSE author END "
                    "WHERE id=?", updates)
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
