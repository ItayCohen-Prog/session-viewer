"""OpenCode and tools built on it (e.g. AgentSwarm): ``opencode.db``.

The database has ``session`` (title, directory, parent), ``message`` (``data`` JSON: role,
agent, modelID, providerID, time) and ``part`` (``data`` JSON: ``text``, ``reasoning``,
``tool`` with its state, step markers, patches). Each session is exported to
``opencode/<store>/<sessionId>.jsonl`` and rewritten when it changes.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import orjson

from ..model import Msg, json_text, outcome_text, parse_ts, to_text
from .base import ExportContext, HostImport, ParseJob, Source, home

SRC = "opencode"
STORES = {"opencode": home(".local", "share", "opencode", "opencode.db")}
HOST_STORES = {"opencode": ".local/share/opencode/opencode.db", "agentswarm": ".local/share/agentswarm/opencode.db"}
HARNESS = {"opencode": "OpenCode", "agentswarm": "AgentSwarm (OpenCode)"}
AGENT_TOOLS = {"send_message": ("message", "recipient_agent"), "task": ("prompt", "subagent_type")}


def _j(text):
    try:
        return orjson.loads(text) if text else None
    except orjson.JSONDecodeError:
        return None


def _export_store(ctx: ExportContext, con: sqlite3.Connection, origin: Path, prefix: str, store: str,
                  key) -> list[str]:
    con.row_factory = sqlite3.Row
    changed = []
    for s in con.execute("SELECT * FROM session ORDER BY time_created").fetchall():
        s = dict(s)
        sid = s["id"]
        msgs = [dict(r) for r in con.execute(
            "SELECT id, time_created, data FROM message WHERE session_id=? ORDER BY time_created, id", (sid,))]
        parts = [dict(r) for r in con.execute(
            "SELECT id, message_id, time_created, data FROM part WHERE session_id=? ORDER BY time_created, id", (sid,))]
        stamp = hashlib.sha1(orjson.dumps([s.get("time_updated"), len(msgs), len(parts),
                                           max((p["time_created"] for p in parts), default=0)])).hexdigest()
        ckey = key(f"ses:{store}:{sid}")
        if ctx.get_cursor(SRC, ckey) == stamp and not ctx.full:
            continue
        out = [orjson.dumps({"rec": "session", **{k: v for k, v in s.items() if k != "summary_diffs"}}) + b"\n"]
        out += [orjson.dumps({"rec": "message", "id": m["id"], "time": m["time_created"], "data": _j(m["data"])}) + b"\n"
                for m in msgs]
        out += [orjson.dumps({"rec": "part", "id": p["id"], "message_id": p["message_id"], "time": p["time_created"],
                              "data": _j(p["data"])}) + b"\n" for p in parts]
        rel = f"{prefix}/{store}/{sid}.jsonl"
        if ctx.archive.write_export(SRC, rel, f"{origin}#{sid}", b"".join(out), append=False):
            changed.append(rel)
        ctx.set_cursor(SRC, ckey, stamp)
    return changed


def _sig(db: Path) -> str:
    return "|".join(str(Path(f"{db}{x}").stat().st_mtime_ns) if Path(f"{db}{x}").exists() else "-"
                    for x in ("", "-wal"))


class OpenCodeSource(Source):
    name = SRC
    label = "OpenCode"
    parser_version = 4
    incremental = False

    def watch_paths(self):
        return [db.parent for db in STORES.values()]

    def export(self, ctx: ExportContext) -> list[str]:
        changed = []
        for store, db in STORES.items():
            if not db.exists():
                continue
            sig = _sig(db)
            if ctx.get_cursor(SRC, f"sig:{store}") == sig and not ctx.full:
                continue
            try:
                con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
                try:
                    changed += _export_store(ctx, con, db, SRC, store, lambda k: k)
                finally:
                    con.close()
            except sqlite3.Error:
                continue
            ctx.set_cursor(SRC, f"sig:{store}", sig)
        return changed

    def host_import(self, imp: HostImport) -> list[str]:
        ctx = imp.ctx()
        changed = []
        for store, rel in HOST_STORES.items():
            db = imp.profile / rel
            if not db.exists():
                continue
            sig = _sig(db)
            if ctx.get_cursor(SRC, imp.key(f"sig:{store}")) == sig and not imp.full:
                continue
            try:
                with imp.sqlite_copy(db) as con:
                    changed += _export_store(ctx, con, db, imp.prefix(SRC), store, imp.key)
            except sqlite3.Error:
                continue
            ctx.set_cursor(SRC, imp.key(f"sig:{store}"), sig)
        return changed

    def handles(self, rel: str) -> bool:
        return rel.startswith(SRC + "/") and rel.endswith(".jsonl")

    def parse(self, job: ParseJob) -> None:
        store = job.inner.split("/")[1]
        session = None
        messages: dict[str, dict] = {}
        parts: list[dict] = []
        for offset, length, d in job.json_lines():
            d["_ref"] = job.ref(offset, length)
            rec = d.get("rec")
            if rec == "session":
                session = d
            elif rec == "message":
                messages[d["id"]] = d
            elif rec == "part":
                parts.append(d)
        if session is None:
            return
        sid = f"opencode:{session['id']}"
        parent = f"opencode:{session['parent_id']}" if session.get("parent_id") else None
        title = session.get("title") or ""
        job.session(sid, SRC, harness=HARNESS.get(store, "OpenCode") + (" sub-agent" if parent else ""),
                    project=session.get("directory"), parent_id=parent, relation="subagent" if parent else None,
                    origin="model" if parent else "human", root_id=parent or sid,
                    title=None if title.startswith("New session - ") else title, title_rank=2,
                    started_at=parse_ts(session.get("time_created")), updated_at=parse_ts(session.get("time_updated")),
                    native_id=session["id"], opencode_store=store)
        if parent:
            job.link(parent, sid, "subagent")
        last = {p.get("message_id"): i for i, p in enumerate(parts)}
        for i, p in enumerate(parts):
            m = messages.get(p.get("message_id")) or {}
            self._part(job, sid, p, (m.get("data") or {}))
            if m and last[m["id"]] == i:
                self._error(job, sid, m)
        for m in messages.values():
            if m["id"] not in last:
                self._error(job, sid, m)

    @staticmethod
    def _error(job, sid, m) -> None:
        """A provider error or an interruption is stored on the message, not in a part."""
        data = m.get("data") or {}
        error = data.get("error")
        if not error:
            return
        name = error.get("name") if isinstance(error, dict) else None
        detail = (error.get("data") or {}).get("message") if isinstance(error, dict) else error
        aborted = name == "MessageAbortedError"
        text = "Turn aborted" if aborted else f"API error: {detail or name}"
        times = data.get("time") or {}
        job.message(sid, Msg("event", text, f"{m['id']}:error", tool=None if aborted else "error", raw_ref=m["_ref"],
                             ts=parse_ts(times.get("completed") or times.get("created") or m.get("time"))))

    @staticmethod
    def _part(job, sid, p, md) -> None:
        data = p.get("data") or {}
        t = data.get("type")
        role = md.get("role")
        provider = md.get("providerID") or None
        model = md.get("modelID") or None
        if model == "default":
            # The framework's own default model; the store does not say which model that was.
            model = f"{provider} (default model)" if provider else None
        agent = md.get("agent") or md.get("mode")
        mk = dict(author_kind="model", author=model or agent, model=model, provider=provider)
        base = dict(ts=parse_ts((data.get("time") or {}).get("start") or p.get("time")), raw_ref=p["_ref"])
        nid = p["id"]
        if t == "text":
            text = data.get("text") or ""
            if not text.strip():
                return
            if role == "user":
                kind = "context" if data.get("synthetic") else "user"
                job.message(sid, Msg(kind, text, nid, author_kind="human" if kind == "user" else "system",
                                     author="human" if kind == "user" else None, **base))
            else:
                job.message(sid, Msg("output", text, nid, **mk, **base))
        elif t == "reasoning":
            if (data.get("text") or "").strip():
                job.message(sid, Msg("thinking", data["text"], nid, **mk, **base))
        elif t == "tool":
            name = data.get("tool") or "tool"
            state = data.get("state") or {}
            inp = state.get("input") or {}
            out = state.get("output") if state.get("output") is not None else state.get("error")
            outcome = {"status": state.get("status"), "exit_code": (state.get("metadata") or {}).get("exit")}
            failure = outcome_text(to_text(out), outcome)
            failed = failure != to_text(out)
            rbase = {**base, "ts": parse_ts((state.get("time") or {}).get("end")) or base["ts"]}
            if name in AGENT_TOOLS and isinstance(inp, dict):
                field, rcpt = AGENT_TOOLS[name]
                job.message(sid, Msg("agent", to_text(inp.get(field)) or json_text(inp), nid, direction="out",
                                     recipient=str(inp.get(rcpt) or "agent"), tool=name, **mk, **base))
                if failed:
                    job.message(sid, Msg("tool_result", failure, f"{nid}:out", author_kind="tool", tool=name, **rbase))
                elif out:
                    # The sub-agent (an agent role) runs on the same recorded model as the session.
                    job.message(sid, Msg("agent", to_text(out), f"{nid}:out", author_kind="model",
                                         author=str(inp.get(rcpt) or "agent"), model=mk.get("model"),
                                         provider=mk.get("provider"), direction="reply", tool=name, **rbase))
                return
            job.message(sid, Msg("tool_call", json_text(inp), nid, tool=name, **mk, **base))
            if out is not None or failed:
                job.message(sid, Msg("tool_result", failure, f"{nid}:out", author_kind="tool", tool=name, **rbase))
        elif t == "file":
            job.message(sid, Msg("context", f"[file] {data.get('filename') or data.get('url') or ''}", nid, **base))
