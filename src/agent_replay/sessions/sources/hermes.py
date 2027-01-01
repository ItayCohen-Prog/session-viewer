"""Hermes Agent (Nous Research): the session store ``~/.hermes/state.db`` and the CLI's
prompt history ``~/.hermes/.hermes_history``.

``state.db`` holds full transcripts: user, assistant and tool messages, with reasoning
text and tool calls. Each session is exported to its own append-only JSONL file in the
archive. A child session is either the continuation of a session whose context was
compressed (``end_reason = 'compression'``) or a sub-agent started by ``delegate_task``.

The prompt history (prompt_toolkit format: ``# <local time>`` then ``+``-prefixed lines)
becomes "prompts only" sessions, hidden once the real transcripts cover their prompts.
"""

from __future__ import annotations

import bisect
import hashlib
import re
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path

import orjson

from ..archive import MirrorRoot
from ..model import Msg, json_text, outcome_text, to_text
from .base import ExportContext, HostImport, ParseJob, Source, home

SRC = "hermes"
HISTORY = home(".hermes", ".hermes_history")
STATE_DB = home(".hermes", "state.db")
GAP_SECONDS = 3600
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def parse_history(data: str) -> list[tuple[float | None, str]]:
    out: list[tuple[float | None, str]] = []
    ts, lines = None, None
    for line in data.splitlines():
        if line.startswith("# ") and not line.startswith("# +"):
            if lines is not None:
                out.append((ts, "\n".join(lines).strip()))
            try:
                ts = datetime.fromisoformat(line[2:].strip()).timestamp()
            except ValueError:
                ts = None
            lines = []
        elif line.startswith("+") and lines is not None:
            lines.append(line[1:])
    if lines is not None:
        out.append((ts, "\n".join(lines).strip()))
    return [(t, p) for t, p in out if p]


def _stamp(db: Path) -> str:
    parts = []
    for suffix in ("", "-wal"):
        p = Path(f"{db}{suffix}")
        if p.exists():
            st = p.stat()
            parts.append(f"{st.st_size}:{st.st_mtime_ns}")
    return "|".join(parts)


# Bumped when an export starts carrying more of each record; every message is then appended
# again in the new form (the parser keeps the newest copy of each message).
EXPORT_VERSION = 2


def export_state_db(con: sqlite3.Connection, ctx: ExportContext, prefix: str, origin: str, key: str) -> list[str]:
    """Write new Hermes messages (and changed session records) into per-session files."""
    con.row_factory = sqlite3.Row
    cols = {r[1] for r in con.execute("PRAGMA table_info(sessions)")}
    want = [c for c in ("id", "source", "model", "parent_session_id", "started_at", "ended_at", "end_reason",
                        "title", "message_count", "billing_provider", "system_prompt") if c in cols]
    sessions = {r["id"]: dict(r) for r in con.execute(f"SELECT {', '.join(want)} FROM sessions")}
    state = orjson.loads(ctx.get_cursor(SRC, key) or "{}")
    changed = []
    mcols = {r[1] for r in con.execute("PRAGMA table_info(messages)")}
    # Every stored message column is archived (incl. structured reasoning/message sidecars);
    # display limits are applied later, at indexing.
    mwant = sorted(mcols)
    for sid, s in sessions.items():
        parent = sessions.get(s.get("parent_session_id") or "")
        if parent is None:
            relation = None
        elif parent.get("end_reason") == "compression" and (s.get("started_at") or 0) >= (parent.get("ended_at") or 0) - 5:
            relation = "continuation"
        else:
            relation = "subagent"
        rec = {"rec": "session", **s, "relation": relation,
               "parent_model": parent.get("model") if parent else None}
        h = hashlib.blake2b(orjson.dumps(rec, option=orjson.OPT_SORT_KEYS), digest_size=8).hexdigest()
        st = state.get(sid, {})
        out = []
        if st.get("h") != h:
            out.append(orjson.dumps(rec) + b"\n")
            st["h"] = h
        last = st.get("m", 0) if st.get("v") == EXPORT_VERSION else 0
        st["v"] = EXPORT_VERSION
        for r in con.execute(f"SELECT {', '.join(mwant)} FROM messages WHERE session_id=? AND id>? ORDER BY id",
                             (sid, last)):
            out.append(orjson.dumps({"rec": "message", **dict(r)}) + b"\n")
            last = r["id"]
        st["m"] = last
        state[sid] = st
        if out:
            rel = f"{prefix}/sessions/{_SAFE.sub('-', sid)}.jsonl"
            ctx.archive.write_export(SRC, rel, f"{origin}#{sid}", b"".join(out), append=True)
            changed.append(rel)
    ctx.set_cursor(SRC, key, orjson.dumps(state).decode())
    return changed


def _outcome(text: str) -> str:
    """Hermes reports every tool result as a JSON object with its own error, success or exit_code."""
    if not text.startswith("{"):
        return text
    try:
        result = orjson.loads(text)
    except orjson.JSONDecodeError:
        return text
    return outcome_text(text, result, {"isError": result.get("success") is False})


class HermesSource(Source):
    name = SRC
    label = "Hermes Agent"
    parser_version = 5
    incremental = False

    def mirror_roots(self) -> list[MirrorRoot]:
        return [MirrorRoot(SRC, HISTORY, f"{SRC}/hermes_history")]

    def watch_paths(self) -> list[Path]:
        return [HISTORY, STATE_DB.parent]

    def export(self, ctx: ExportContext) -> list[str]:
        if not STATE_DB.exists():
            return []
        stamp = f"{_stamp(STATE_DB)}:v{EXPORT_VERSION}"
        if ctx.get_cursor(SRC, "db_stamp") == stamp and not ctx.full:
            return []
        try:
            con = sqlite3.connect(STATE_DB.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
            con.execute("PRAGMA query_only=ON")
            try:
                changed = export_state_db(con, ctx, SRC, str(STATE_DB), "state")
            finally:
                con.close()
        except sqlite3.Error:
            return []
        ctx.set_cursor(SRC, "db_stamp", stamp)
        return changed

    def host_import(self, imp: HostImport) -> list[str]:
        changed = imp.mirror([MirrorRoot(SRC, imp.profile / ".hermes" / ".hermes_history",
                                         f"{imp.prefix(SRC)}/hermes_history")])
        # ~/.hermes on Linux/macOS and older Windows builds; %LOCALAPPDATA%\hermes on newer ones.
        for db in (imp.profile / ".hermes" / "state.db", imp.profile / "AppData" / "Local" / "hermes" / "state.db"):
            if not db.exists():
                continue
            changed += self._import_db(imp, db)
        return changed

    def _import_db(self, imp: HostImport, db: Path) -> list[str]:
        """Export one state.db of an imported machine (cursor keys are per host and location)."""
        where = "" if db.parent.name == ".hermes" else ":localappdata"
        ctx = imp.ctx()
        stamp = f"{_stamp(db)}:v{EXPORT_VERSION}"
        if ctx.get_cursor(SRC, imp.key("db_stamp" + where)) == stamp and not imp.full:
            return []
        try:
            with imp.sqlite_copy(db) as con:
                changed = export_state_db(con, ctx, imp.prefix(SRC), str(db), imp.key("state" + where))
        except sqlite3.Error:
            return []
        ctx.set_cursor(SRC, imp.key("db_stamp" + where), stamp)
        return changed

    def handles(self, rel: str) -> bool:
        return rel.startswith(SRC + "/") and (rel.endswith("/hermes_history") or "/sessions/" in rel)

    def parse(self, job: ParseJob) -> None:
        if job.rel.endswith("/hermes_history"):
            self._parse_history(job)
        else:
            self._parse_session(job)

    # -- prompts only ---------------------------------------------------------------
    def _parse_history(self, job: ParseJob) -> None:
        data = job.read_all().decode("utf-8", errors="replace")
        host = job.host_segment or "local"
        sid, last = None, None
        for n, (ts, prompt) in enumerate(parse_history(data)):
            if sid is None or ts is None or last is None or ts - last > GAP_SECONDS:
                sid = f"hermes-history:{host}:{int(ts or n)}"
                job.session(sid, SRC, harness="Hermes Agent (prompts only)", origin="human", root_id=sid,
                            prompts_only=True)
            last = ts if ts is not None else last
            job.message(sid, Msg("user", prompt, f"{int((ts or 0) * 1000)}:{n}", ts=ts,
                                 author_kind="human", author="human"))

    # -- full transcripts ---------------------------------------------------------------
    def _parse_session(self, job: ParseJob) -> None:
        sess, sess_ref, msgs = None, None, {}
        for offset, length, d in job.json_lines():
            if d.get("rec") == "session":
                sess, sess_ref = d, job.ref(offset, length)
            elif d.get("rec") == "message" and d.get("id") is not None:
                d["_ref"] = job.ref(offset, length)
                msgs[d["id"]] = d
        if sess is None:
            return
        sid = f"hermes:{sess['id']}"
        model = sess.get("model")
        parent = f"hermes:{sess['parent_session_id']}" if sess.get("parent_session_id") else None
        relation = sess.get("relation")
        job.session(sid, SRC, title=sess.get("title"), title_rank=2, harness="Hermes Agent",
                    origin="model" if relation == "subagent" else "human", relation=relation,
                    parent_id=parent, root_id=parent or sid, started_at=sess.get("started_at"),
                    updated_at=sess.get("ended_at"), hermes_source=sess.get("source"),
                    end_reason=sess.get("end_reason"), billing_provider=sess.get("billing_provider"))
        if parent:
            job.link(parent, sid, relation or "subagent")
        if sess.get("system_prompt"):
            job.message(sid, Msg("context", sess["system_prompt"], "system", ts=sess.get("started_at"),
                                 tool="system_prompt", raw_ref=sess_ref))
        first_user = True
        for mid in sorted(msgs):
            d = msgs[mid]
            role = d.get("role")
            ts = d.get("timestamp")
            base = dict(ts=ts, raw_ref=d["_ref"])
            nid = str(mid)
            if role == "user":
                text = to_text(d.get("content"))
                if not text.strip():
                    continue
                if relation == "subagent" and first_user:
                    pm = sess.get("parent_model")
                    job.message(sid, Msg("agent", text, nid, author_kind="model", author=pm or "parent agent",
                                         model=pm, direction="in", link_session=parent, **base))
                else:
                    job.message(sid, Msg("user", text, nid, author_kind="human", author="human", **base))
                first_user = False
            elif role == "assistant":
                reasoning = d.get("reasoning") or d.get("reasoning_content")
                if reasoning and str(reasoning).strip():
                    job.message(sid, Msg("thinking", str(reasoning), f"{nid}:r", author_kind="model",
                                         author=model, model=model, **base))
                text = to_text(d.get("content"))
                if text.strip():
                    job.message(sid, Msg("output", text, nid, author_kind="model", author=model, model=model,
                                         **base))
                calls = d.get("tool_calls")
                if isinstance(calls, str):
                    try:
                        calls = orjson.loads(calls)
                    except orjson.JSONDecodeError:
                        calls = []
                for i, c in enumerate(calls or []):
                    if not isinstance(c, dict):
                        continue
                    fn = c.get("function") or {}
                    name = fn.get("name") or c.get("name") or "tool"
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = orjson.loads(args)
                        except orjson.JSONDecodeError:
                            pass
                    cid = c.get("id") or c.get("call_id") or f"{nid}:c{i}"
                    if name == "delegate_task":
                        body = args.get("goal") or args.get("task") or args.get("prompt") if isinstance(args, dict) else None
                        job.message(sid, Msg("agent", body if isinstance(body, str) else json_text(args), cid,
                                             author_kind="model", author=model, model=model, direction="out",
                                             recipient="Hermes sub-agent", tool=name, **base))
                    else:
                        job.message(sid, Msg("tool_call", json_text(args), cid, author_kind="model", author=model,
                                             model=model, tool=name, **base))
            elif role == "tool":
                text = to_text(d.get("content"))
                job.message(sid, Msg("tool_result", _outcome(text), f"res:{d.get('tool_call_id') or nid}", author_kind="tool",
                                     tool=d.get("tool_name"), **base))

    def finalize(self, indexer) -> None:
        """Reconcile prompts-only history sessions with the real Hermes transcripts.

        Same rule as for Claude/Codex: hidden when one stored session holds ≥80% of the
        prompts (slash commands aside), otherwise visible with only the prompts found
        somewhere marked as copies. Every history session is re-evaluated each time.
        """
        from .claude import prompt_key

        conn = indexer.conn
        rows = conn.execute(
            "SELECT id, hidden FROM sessions WHERE id >= 'hermes-history:' AND id < 'hermes-history;'"
        ).fetchall()
        if not rows:
            return
        owners: dict[str, set[str]] = {}
        for sid, text in conn.execute(
            "SELECT session_id, text FROM messages WHERE session_id >= 'hermes:' AND session_id < 'hermes;' "
            "AND +kind IN ('user','agent')"
        ):
            owners.setdefault(prompt_key(text), set()).add(sid)
        keys = sorted(owners)

        def holders(text: str | None) -> set[str]:
            """Sessions holding this prompt; a shared start of 12+ characters counts, since
            pasted text is expanded in one copy and not the other."""
            k = prompt_key(text)
            out = set(owners.get(k, ()))
            if len(k) >= 12:
                for n in range(12, len(k)):
                    out |= owners.get(k[:n], set())
                i = bisect.bisect_left(keys, k)
                while i < len(keys) and keys[i].startswith(k):
                    out |= owners[keys[i]]
                    i += 1
            return out

        conn.execute("BEGIN IMMEDIATE")
        try:
            for hid, hidden in rows:
                msgs = conn.execute(
                    "SELECT id, text, inherited FROM messages WHERE session_id=? AND +kind='user'", (hid,)).fetchall()
                found = {m[0]: holders(m[1]) for m in msgs}
                matched = {mid for mid, where in found.items() if where}
                considered = [m for m in msgs if not (m[1] or "").lstrip().startswith("/")]
                per_session = Counter(s for m in considered for s in found[m[0]])
                best, hits = max(per_session.items(), key=lambda kv: (kv[1], kv[0])) if per_session else (None, 0)
                covered = bool(considered) and hits >= 0.8 * len(considered)
                changed = False
                if int(covered) != hidden:
                    conn.execute("UPDATE sessions SET hidden=?, content_version=content_version+1 WHERE id=?",
                                 (int(covered), hid))
                    changed = True
                conn.execute("DELETE FROM links WHERE dst=? AND kind='mirror'", (hid,))
                if covered:
                    conn.execute("INSERT OR IGNORE INTO links(src, dst, kind) VALUES (?,?, 'mirror')", (best, hid))
                for mid, _, inh in msgs:
                    want = 1 if (not covered and mid in matched) else 0
                    if inh != want:
                        conn.execute("UPDATE messages SET inherited=? WHERE id=?", (want, mid))
                        changed = True
                if changed:
                    indexer._touched.add(hid)
                    indexer._changed.add(hid)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        if indexer._touched:
            indexer._flush_sessions()
