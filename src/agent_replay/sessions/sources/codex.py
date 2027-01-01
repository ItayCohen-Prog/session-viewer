"""OpenAI Codex: rollout JSONL files plus thread metadata from Codex's SQLite state.

Rollout layouts handled:

* current: ``{"timestamp", "ordinal", "type": "session_meta"|"response_item"|…, "payload"}``
* without ``ordinal`` (CLI ≤ 0.14x), with prompts and answers repeated as ``event_msg``
  records and ``session_meta`` repeated on every resume
* early 2025: a bare header object (``{"id", "timestamp", "instructions", "git"}``)
  followed by bare response items and ``{"record_type": "state"}`` markers
* event-only (oldest CLI): just ``event_msg`` user_message / agent_message / agent_reasoning

``history.jsonl`` lists every prompt with its session id. A session whose rollout is gone
becomes a "prompts only" session ``codex-history:<id>``, hidden once the real rollout or
a T3 Code thread that drove it is indexed.
"""

from __future__ import annotations

import mmap
import re
import sqlite3
from pathlib import Path

import orjson

from ..archive import MirrorRoot
from ..model import (Msg, diagnostic_channels, json_text, parse_ts, provider_for_model, to_text,
                     tool_exit_code, tool_failure_status, tool_result_envelope, tool_status_text)
from .base import ExportContext, HostImport, ParseJob, Source, home

SRC = "codex"

HARNESS = {
    "codex_exec": "codex exec",
    "codex-tui": "Codex CLI",
    "codex_cli_rs": "Codex CLI",
    "Codex Desktop": "Codex Desktop",
    "T3 Code": "Codex (T3 Code)",
    "t3code_desktop": "Codex (T3 Code)",
    "aria": "Codex (Aria)",
    "codex_vscode": "Codex IDE",
}

_ID_RE = re.compile(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})(?:_[^/]*)?\.jsonl$")
COLLAB_MESSAGE_CALLS = {"spawn_agent", "send_message", "followup_task", "send_input"}
T3_CALLS = {"delegate_task", "t3_thread_send", "t3_thread_launch", "create_threads", "schedule_task"}
INJECTED_PREFIXES = (
    "# AGENTS.md instructions", "<environment_context>", "<user_instructions>", "<INSTRUCTIONS>",
    "# Files mentioned by the user", "<in-app-browser-context", "<permissions instructions>",
    "<skill>", "<turn_aborted>", "<user_shell_command>", "<recommended_plugins>",
)
HUMAN_KINDS = {"user.text", "user.image"}
_MSG_TYPE_RE = re.compile(r"Message Type:\s*(\w+)")
_NOTIFY_PATH_RE = re.compile(r'"agent_path"\s*:\s*"([0-9a-f-]{36})"')
# Newer models label each assistant message: progress commentary or the turn's answer.
_PHASE_FINAL = {"commentary": False, "final_answer": True}
# Codex wraps agent-to-agent messages in a header: "Message Type: …\nTask name: …\nSender: …\nPayload:\n".
_ENVELOPE_RE = re.compile(r"\s*Message Type:[^\n]*\n(?:[^\n]*\n)*?Payload:[ \t]*\n?")
ENCRYPTED = "(message content is encrypted by Codex)"
_INPUT_RE = re.compile(r"<input>(.*?)</input>", re.S)
_SOURCE_THREAD_RE = re.compile(r"<source_thread_id>\s*([0-9a-f-]{36})\s*</source_thread_id>")
IDE_CONTEXT = "# Context from my IDE setup:"
IDE_REQUEST = "## My request for Codex:"
HISTORY_PREFIX = "codex-history:"
# Response item types; the early-2025 layout writes them without a response_item wrapper.
ITEM_TYPES = {
    "message", "reasoning", "function_call", "function_call_output", "custom_tool_call",
    "custom_tool_call_output", "local_shell_call", "local_shell_call_output", "web_search_call",
    "tool_search_call", "tool_search_output", "agent_message", "compaction", "image_generation_call",
}


def strip_envelope(text: str) -> str:
    """The payload of a Codex agent message, without the routing header."""
    m = _ENVELOPE_RE.match(text)
    body = text[m.end():] if m else text
    body = body.strip()
    if body.endswith("[encrypted]"):
        body = body[: -len("[encrypted]")].rstrip()
        body = f"{body}\n{ENCRYPTED}" if body else ENCRYPTED
    return body


def _tool_output(item: dict) -> tuple[str, bool]:
    """Read structured and JSON-encoded tool results, never arbitrary nested logs."""
    out = tool_result_envelope(item.get("output"))
    data = out if isinstance(out, dict) else {}
    failed = any(r.get("isError") is True or r.get("is_error") is True for r in (item, data))
    # Serialized protocol records stay intact for the transcript reader.
    raw = item.get("output")
    text = raw if isinstance(raw, str) else diagnostic_channels(out) or to_text(out)
    if code := tool_exit_code(data, item):
        text = f"[exit {code}]\n{text}".rstrip()
    if not failed:
        text = tool_status_text(text, tool_failure_status(data, item))
    return text, failed


class CodexSource(Source):
    name = SRC
    label = "Codex"
    parser_version = 13

    def mirror_roots(self) -> list[MirrorRoot]:
        return self._roots(home(".codex"), SRC)

    @staticmethod
    def _roots(c: Path, prefix: str) -> list[MirrorRoot]:
        return [
            MirrorRoot(SRC, c / "sessions", f"{prefix}/sessions", include=lambda r: r.endswith(".jsonl")),
            MirrorRoot(SRC, c / "archived_sessions", f"{prefix}/archived_sessions",
                       include=lambda r: r.endswith(".jsonl")),
            MirrorRoot(SRC, c / "session_index.jsonl", f"{prefix}/session_index.jsonl"),
            MirrorRoot(SRC, c / "history.jsonl", f"{prefix}/history.jsonl"),
        ]

    def watch_paths(self):
        c = home(".codex")
        return [c / "sessions", c / "archived_sessions", c / "session_index.jsonl", c / "state_5.sqlite-wal"]

    def handles(self, rel: str) -> bool:
        return rel.startswith(f"{SRC}/") and rel.endswith(".jsonl")

    # -- export: thread metadata from state_5.sqlite ---------------------------------
    def export(self, ctx: ExportContext) -> list[str]:
        db = home(".codex", "state_5.sqlite")
        if not db.exists():
            return []
        stamp = _stamp(db)
        if ctx.get_cursor(SRC, "state_stamp") == stamp and not ctx.full:
            return []
        try:
            con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
            try:
                out = _state_records(con)
            finally:
                con.close()
        except sqlite3.Error:
            return []
        ctx.archive.write_export(SRC, f"{SRC}/state/threads.jsonl", str(db), out, append=False, versions="never")
        ctx.set_cursor(SRC, "state_stamp", stamp)
        return [f"{SRC}/state/threads.jsonl"]

    def host_import(self, imp: HostImport) -> list[str]:
        c = imp.profile / ".codex"
        if not c.is_dir():
            return []
        base = imp.prefix(SRC)
        changed = imp.mirror(self._roots(c, base))
        db = c / "state_5.sqlite"
        if db.exists():
            ctx = imp.ctx()
            stamp = _stamp(db)
            if ctx.get_cursor(SRC, imp.key("state_stamp")) != stamp or imp.full:
                try:
                    with imp.sqlite_copy(db) as con:
                        out = _state_records(con)
                except sqlite3.Error:
                    out = None
                if out is not None:
                    rel = f"{base}/state/threads.jsonl"
                    if ctx.archive.write_export(SRC, rel, str(db), out, append=False, versions="never"):
                        changed.append(rel)
                    ctx.set_cursor(SRC, imp.key("state_stamp"), stamp)
        return changed

    # -- parsing -----------------------------------------------------------------------
    def parse(self, job: ParseJob) -> None:
        if job.inner == f"{SRC}/session_index.jsonl":
            for _, _, d in job.json_lines():
                if d.get("id") and d.get("thread_name"):
                    job.session(f"codex:{d['id']}", SRC, title=d["thread_name"], title_rank=3)
            return
        if job.inner == f"{SRC}/state/threads.jsonl":
            self._parse_state(job)
            return
        if job.inner == f"{SRC}/history.jsonl":
            self._parse_history(job)
            return
        self._parse_rollout(job)

    def _parse_history(self, job: ParseJob) -> None:
        st = job.state
        if job.full:
            st.clear()
        for offset, length, d in job.json_lines():
            native = d.get("session_id")
            text = d.get("text")
            if not native or not isinstance(text, str) or not text.strip():
                continue
            sid = f"{HISTORY_PREFIX}{native}"
            if native not in st:
                st[native] = 1
                job.session(sid, SRC, harness="Codex (prompts only)", origin="human", root_id=sid,
                            native_session=native, prompts_only=True,
                            title=" ".join(text.split())[:120], title_rank=1)
            job.message(sid, Msg("user", text, f"{d.get('ts')}:{offset}", ts=parse_ts(d.get("ts")),
                                 author_kind="human", author="human", raw_ref=job.ref(offset, length)))

    def finalize(self, indexer) -> None:
        from .claude import hide_prompt_only_sessions

        hide_prompt_only_sessions(indexer.conn, HISTORY_PREFIX, "codex:", indexer)
        self._attribute_agent_messages(indexer.conn)

    @staticmethod
    def _attribute_agent_messages(conn) -> None:
        """Name the sending model of Codex multi-agent messages.

        Codex addresses agents by path: ``/root`` is the thread that started the tree and
        ``/root/<name>`` a sub-agent (``agent_path`` in its session_meta). The first prompt of
        a sub-agent comes from its parent, and ``<subagent_notification>`` carries the child's
        thread id. Each sender is resolved to its thread, whose model (and link) the message gets.

        Ancestry comes from Codex's own spawn links, not ``parent_id``: when T3 drove the root
        thread, its sub-agents are re-hung under the T3 thread for display. The parser never
        sets a model or link on these messages, so every pass recomputes them in full.
        """
        native_parent = dict(conn.execute(
            """SELECT dst, min(src) FROM links
               WHERE src >= 'codex:' AND src < 'codex;' AND dst >= 'codex:' AND dst < 'codex;'
                 AND kind IN ('subagent', 'fork', 'reviewer') GROUP BY dst"""
        ).fetchall())
        sessions = {}
        for sid, parent, model, extra in conn.execute(
            "SELECT id, parent_id, model, extra FROM sessions WHERE id >= 'codex:' AND id < 'codex;'"
        ):
            path = None
            if extra and "agent_path" in extra:
                path = (orjson.loads(extra) or {}).get("agent_path")
            parent = native_parent.get(sid) or (parent if parent and parent.startswith("codex:") else None)
            sessions[sid] = (parent, model, path)

        def root(sid: str) -> str:
            seen = set()
            while sessions.get(sid, (None,))[0] in sessions and sid not in seen:
                seen.add(sid)
                sid = sessions[sid][0]
            return sid

        by_path = {}
        for sid, (_, _, path) in sessions.items():
            if path:
                by_path[(root(sid), path)] = sid
        rows = conn.execute(
            """SELECT id, session_id, author, tool, CASE WHEN tool = 'subagent_notification' THEN text END,
                      model, provider, link_session FROM messages
               WHERE session_id >= 'codex:' AND session_id < 'codex;' AND kind = 'agent'
                 AND (author LIKE '/root%' OR author = 'parent agent' OR tool = 'subagent_notification')"""
        ).fetchall()
        updates = []
        for mid, sid, author, tool, text, cur_model, cur_provider, cur_link in rows:
            target = None
            if author == "parent agent":
                target = sessions.get(sid, (None,))[0]
            elif author and author.startswith("/root"):
                r = root(sid)
                target = r if author == "/root" else by_path.get((r, author))
            elif tool == "subagent_notification":
                m = _NOTIFY_PATH_RE.search(text or "")
                target = f"codex:{m.group(1)}" if m else None
            if target == sid or target not in sessions or not sessions[target][1]:
                target = None  # unresolved: a session never sends to itself
            model = sessions[target][1] if target else None
            new = (model, provider_for_model(model) if model else None, target)
            if new != (cur_model, cur_provider, cur_link):
                updates.append((*new, mid))
        if updates:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.executemany("UPDATE messages SET model=?, provider=?, link_session=? WHERE id=?", updates)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def _parse_state(self, job: ParseJob) -> None:
        for _, _, d in job.json_lines():
            if d.get("kind") == "edge":
                parent = d.get("parent_thread_id") or d.get("parent_id")
                child = d.get("child_thread_id") or d.get("child_id")
                if parent and child:
                    job.link(f"codex:{parent}", f"codex:{child}", "subagent")
                continue
            tid = d.get("id")
            if not tid:
                continue
            fields = dict(title=d.get("title") or None, title_rank=2,
                          thread_source=d.get("thread_source"), archived=bool(d.get("archived")),
                          agent_nickname=d.get("agent_nickname"), agent_path=d.get("agent_path"))
            if d.get("first_user_message") and not d.get("title"):
                fields["title"] = d["first_user_message"]
                fields["title_rank"] = 1
            job.session(f"codex:{tid}", SRC, **fields)

    def _parse_rollout(self, job: ParseJob) -> None:
        m = _ID_RE.search(job.rel)
        st = job.state
        if job.full:
            st.clear()
        sid = st.get("sid") or (f"codex:{m.group(1)}" if m else f"codex:{job.inner}")
        st["sid"] = sid
        tag = job.rel.rsplit("/", 1)[-1][-16:-6]
        calls: dict = st.setdefault("calls", {})
        if "has_response_items" not in st:
            # Old CLIs log each prompt and answer twice (event_msg and response_item); the
            # events are only used when a file has no response items at all.
            st["has_response_items"] = _contains(job.path, b'"response_item"') or _contains(
                job.path, b'"type":"message"')

        for offset, length, d in job.json_lines():
            t = d.get("type")
            p = d.get("payload") or {}
            if "payload" not in d:
                if t is None and not st.get("meta") and d.get("id") and (
                        "instructions" in d or "git" in d or "timestamp" in d):
                    t, p = "session_meta", d  # early-2025 bare header
                elif d.get("record_type") == "state":
                    continue
                elif t in ITEM_TYPES:
                    t, p = "response_item", d  # early-2025 bare item
            ts = parse_ts(d.get("timestamp"))
            if ts is None:
                ts = st.get("last_ts")  # early-2025 items carry no timestamp
            else:
                st["last_ts"] = ts
            ordinal = d.get("ordinal")
            ref = job.ref(offset, length)
            nid = f"{tag}:{offset}"

            if t == "session_meta":
                if st.get("meta"):
                    continue  # a resume, or the copied parent history
                st["meta"] = True
                self._session_meta(job, sid, p, st)
                continue
            inherited = False
            start_ord = st.get("history_start")
            if start_ord is not None and ordinal is not None and ordinal < start_ord:
                inherited = True
            base = dict(ts=ts, raw_ref=ref, inherited=inherited)

            if t == "turn_context":
                st["model"] = p.get("model") or ((p.get("collaboration_mode") or {}).get("settings") or {}).get("model") or st.get("model")
                if p.get("effort") or ((p.get("collaboration_mode") or {}).get("settings") or {}).get("reasoning_effort"):
                    st["effort"] = p.get("effort") or p["collaboration_mode"]["settings"]["reasoning_effort"]
                continue
            if t == "event_msg":
                et = p.get("type")
                if et == "thread_settings_applied":
                    ts_ = p.get("thread_settings") or {}
                    st["model"] = ts_.get("model") or st.get("model")
                elif et in ("error", "stream_error"):
                    text = to_text(p.get("message") or p.get("error") or et)
                    job.message(sid, Msg("event", text, nid, tool="error", **base))
                elif et == "turn_aborted":
                    job.message(sid, Msg("event", f"Turn aborted ({p.get('reason', 'interrupted')})", nid,
                                         tool="run_status", model=st.get("model"), **base))
                elif et in ("user_message",) and not st.get("has_response_items"):
                    # Old CLI versions: only events carry the prompt.
                    text = p.get("message") or ""
                    if text.strip():
                        job.message(sid, Msg("user", text, nid, author_kind="human", author="human", **base))
                elif et == "agent_message" and not st.get("has_response_items"):
                    if (p.get("message") or "").strip():
                        job.message(sid, Msg("output", p["message"], nid, author_kind="model",
                                             author=st.get("model"), model=st.get("model"),
                                             final=_PHASE_FINAL.get(p.get("phase")),
                                             tool="commentary" if p.get("phase") == "commentary" else None,
                                             **base))
                elif et in ("agent_reasoning", "agent_reasoning_raw_content") and not st.get("has_response_items"):
                    if (p.get("text") or "").strip():
                        job.message(sid, Msg("thinking", p["text"], nid, author_kind="model",
                                             author=st.get("model"), model=st.get("model"), **base))
                continue
            if t == "compacted":
                job.message(sid, Msg("event", "Conversation compacted", nid, **base))
                continue
            if t == "realtime_item":
                seg = p.get("transcript_segment") or p
                role = seg.get("role")
                text = seg.get("text") or ""
                if text.strip():
                    if role == "user":
                        job.message(sid, Msg("user", text, nid, author_kind="human", author="human (voice)", **base))
                    else:
                        job.message(sid, Msg("output", text, nid, author_kind="model", author=st.get("model"),
                                             model=st.get("model"), **base))
                continue
            if t != "response_item":
                continue
            st["has_response_items"] = True
            self._response_item(job, sid, p, nid, base, st, calls)

        if st.get("model") and not st.get("model_noted"):
            st["model_noted"] = True

    def _session_meta(self, job: ParseJob, sid: str, p: dict, st: dict) -> None:
        originator = p.get("originator")
        source = p.get("source")
        harness = HARNESS.get(originator, f"Codex ({originator})" if originator else "Codex")
        fields = dict(project=p.get("cwd"), harness=harness, originator=originator,
                      cli_version=p.get("cli_version"), started_at=parse_ts(p.get("timestamp")))
        git = p.get("git") or {}
        if git.get("branch"):
            fields["git_branch"] = git["branch"]
        origin = "human"
        relation = None
        parent = None
        if source == "exec" or originator == "codex_exec":
            origin = "program"
        if isinstance(source, dict) and "subagent" in source:
            sub = source["subagent"]
            origin = "model"
            relation = "subagent"
            if isinstance(sub, dict):
                spawn = sub.get("thread_spawn") or {}
                if spawn.get("parent_thread_id"):
                    parent = f"codex:{spawn['parent_thread_id']}"
                    fields["agent_path"] = spawn.get("agent_path")
                    fields["agent_nickname"] = spawn.get("agent_nickname")
                    fields["agent_role"] = spawn.get("agent_role")
                elif sub.get("other") == "guardian":
                    relation = "reviewer"
                    fields["harness"] = "Codex auto-review"
            elif sub == "review":
                relation = "reviewer"
        if p.get("parent_thread_id"):
            parent = f"codex:{p['parent_thread_id']}"
            relation = relation or "subagent"
        if p.get("forked_from_id") and not parent:
            parent = f"codex:{p['forked_from_id']}"
            relation = "fork"
        hs = p.get("subagent_history_start_ordinal")
        if isinstance(hs, int) and _contains(job.path, f'"ordinal":{hs},'.encode()):
            # Records before this ordinal are the parent's history, copied in at spawn. Some
            # Codex versions set it to the parent's ordinal instead; then no record of this
            # file reaches it and nothing was copied.
            st["history_start"] = hs
        if p.get("agent_nickname"):
            fields["agent_nickname"] = p["agent_nickname"]
        prov = p.get("base_instructions") or {}
        if isinstance(prov, dict):
            model = (prov.get("provenance") or {}).get("model")
            if model:
                st["model"] = model
        st["origin"] = origin
        st["guardian"] = fields.get("harness") == "Codex auto-review"
        job.session(sid, SRC, origin=origin, relation=relation, parent_id=parent,
                    model_provider=p.get("model_provider"), **fields)
        if parent:
            job.link(parent, sid, relation or "subagent")

    def _response_item(self, job, sid, p, nid, base, st, calls) -> None:
        pt = p.get("type")
        model = st.get("model")
        pid = p.get("id")
        if pid:
            base = {**base, "global_key": f"codex:{pid}"}
        if pt == "message":
            role = p.get("role")
            content = p.get("content") or []
            if role == "assistant":
                text = to_text(content)
                if text.strip():
                    phase = p.get("phase")
                    job.message(sid, Msg("output", text, pid or nid, author_kind="model", author=model,
                                         model=model, final=_PHASE_FINAL.get(phase),
                                         tool="commentary" if phase == "commentary" else None, **base))
                return
            if role in ("developer", "system"):
                text = to_text(content)
                if text.strip():
                    job.message(sid, Msg("context", text, pid or nid, **base))
                return
            if role == "user":
                self._user_message(job, sid, p, content, pid or nid, base, st)
            return
        if pt == "reasoning":
            parts = [s.get("text", "") for s in (p.get("summary") or []) if isinstance(s, dict)]
            parts += [c.get("text", "") for c in (p.get("content") or []) if isinstance(c, dict)]
            text = "\n\n".join(x for x in parts if x)
            if text.strip():
                job.message(sid, Msg("thinking", text, pid or nid, author_kind="model", author=model,
                                     model=model, **base))
            return
        if pt in ("custom_tool_call", "function_call", "local_shell_call", "web_search_call", "tool_search_call"):
            name = p.get("name") or pt.replace("_call", "")
            ns = p.get("namespace")
            call_id = p.get("call_id") or pid or nid
            raw = p.get("input") if pt == "custom_tool_call" else p.get("arguments") or p.get("action")
            args = raw
            if isinstance(raw, str):
                try:
                    args = orjson.loads(raw)
                except orjson.JSONDecodeError:
                    args = raw
            short = name.split(".")[-1].split("__")[-1]
            if (ns == "collaboration" and short in COLLAB_MESSAGE_CALLS) or short in T3_CALLS:
                calls[call_id] = "agent"
                body = ""
                rcpt = None
                if isinstance(args, dict):
                    rcpt = args.get("task_name") or args.get("agent") or args.get("threadId") or args.get("target")
                    if isinstance(rcpt, dict):
                        rcpt = rcpt.get("model") or rcpt.get("providerInstanceId")
                    msg = args.get("message") or args.get("task") or args.get("prompt") or args.get("items")
                    if isinstance(msg, str) and msg.startswith("gAAAA"):
                        body = "(message content is encrypted by Codex)"
                    else:
                        body = msg if isinstance(msg, str) else json_text(msg)
                    if args.get("title"):
                        body = f"**{args['title']}**\n\n{body}"
                else:
                    body = str(args)
                job.message(sid, Msg("agent", body, call_id, author_kind="model", author=model, model=model,
                                     recipient=str(rcpt) if rcpt else short, direction="out", tool=short, **base))
                return
            text = args if isinstance(args, str) else json_text(args)
            job.message(sid, Msg("tool_call", text, call_id, author_kind="model", author=model, model=model,
                                 tool=f"{ns}.{name}" if ns and ns not in ("functions",) else name, **base))
            return
        if pt in ("custom_tool_call_output", "function_call_output", "local_shell_call_output", "tool_search_output"):
            call_id = p.get("call_id") or pid or nid
            text, failed = _tool_output(p)
            job.message(sid, Msg("tool_result", text, f"res:{call_id}", author_kind="tool",
                                 tool="error" if failed else None, **base))
            return
        if pt == "agent_message":
            raw = to_text(p.get("content"))
            author = p.get("author")
            recipient = p.get("recipient")
            m = _MSG_TYPE_RE.search(raw)
            mtype = m.group(1) if m else None
            text = strip_envelope(raw) or raw
            direction = "reply" if mtype == "FINAL_ANSWER" else "in"
            job.message(sid, Msg("agent", text, pid or nid, author_kind="model", author=author,
                                 recipient=recipient, direction=direction, tool=mtype, **base))
            return
        if pt == "compaction":
            job.message(sid, Msg("event", "Conversation compacted", pid or nid, **base))

    def _user_message(self, job, sid, p, content, nid, base, st) -> None:
        kinds = ((p.get("internal_chat_message_metadata_passthrough") or {}).get("content_item_kinds"))
        human_parts: list[str] = []
        ctx_parts: list[str] = []
        for i, item in enumerate(content):
            if not isinstance(item, dict):
                continue
            kind = kinds[i] if isinstance(kinds, list) and i < len(kinds) else None
            itype = item.get("type")
            text = item.get("text") if isinstance(item.get("text"), str) else ""
            if itype in ("input_image", "image", "local_image"):
                (human_parts if kind in (None, "user.image") else ctx_parts).append("[image]")
                continue
            if kind is not None and kind not in HUMAN_KINDS:
                ctx_parts.append(text)
                continue
            s = text.lstrip()
            if s.startswith(IDE_CONTEXT):
                # Codex IDE extension: editor state, then the prompt after a marker.
                head, sep, ask = text.partition(IDE_REQUEST)
                ctx_parts.append(head.strip())
                if sep and ask.strip():
                    human_parts.append(ask.strip())
                continue
            if s.startswith(INJECTED_PREFIXES) or (s.startswith("<image name=") or s == "</image>"):
                if not (s.startswith("<image") or s == "</image>"):
                    ctx_parts.append(text)
                continue
            human_parts.append(text)
        if ctx_parts and any(x.strip() for x in ctx_parts):
            job.message(sid, Msg("context", "\n\n".join(ctx_parts), f"{nid}:ctx", **base))
        text = "\n".join(x for x in human_parts if x).strip()
        if not text:
            return
        if text.startswith("<realtime_delegation>"):
            # The voice (realtime) model hands over what the user said; the rest is its transcript.
            m = _INPUT_RE.search(text)
            if m and m.group(1).strip():
                job.message(sid, Msg("context", text, f"{nid}:ctx2", tool="realtime_delegation", **base))
                job.message(sid, Msg("user", m.group(1).strip(), nid, author_kind="human", author="human (voice)",
                                     **base))
                if not st.get("title_set"):
                    st["title_set"] = True
                    job.session(sid, SRC, title=" ".join(m.group(1).split())[:120], title_rank=1)
                return
        if text.startswith("<codex_delegation>"):
            m = _INPUT_RE.search(text)
            src_thread = _SOURCE_THREAD_RE.search(text)
            job.message(sid, Msg("agent", m.group(1).strip() if m else text, nid, author_kind="model",
                                 author="delegating agent", direction="in", tool="codex_delegation",
                                 link_session=f"codex:{src_thread.group(1)}" if src_thread else None, **base))
            return
        if text.startswith("<subagent_notification>"):
            job.message(sid, Msg("agent", text, nid, author_kind="program", author="Codex", direction="reply",
                                 tool="subagent_notification", **base))
            return
        if text.startswith("<codex_internal_context"):
            job.message(sid, Msg("agent", text, nid, author_kind="program", author="Codex goal",
                                 direction="in", tool="goal", **base))
            return
        if st.get("guardian"):
            job.message(sid, Msg("agent", text, nid, author_kind="program", author="Codex auto-review",
                                 direction="in", **base))
        elif text.startswith("<heartbeat"):
            job.message(sid, Msg("agent", text, nid, author_kind="program", author="automation",
                                 direction="in", **base))
        elif st.get("origin") == "program":
            job.message(sid, Msg("agent", text, nid, author_kind="program", author="codex exec caller",
                                 direction="in", **base))
        elif st.get("origin") == "model":
            job.message(sid, Msg("agent", text, nid, author_kind="model", author="parent agent",
                                 direction="in", **base))
        else:
            job.message(sid, Msg("user", text, nid, author_kind="human", author="human", **base))
            if not st.get("title_set"):
                st["title_set"] = True
                job.session(sid, SRC, title=" ".join(text.split())[:120], title_rank=1)


def _stamp(db: Path) -> str:
    wal = db.with_name(db.name + "-wal")
    return f"{db.stat().st_mtime}:{wal.stat().st_mtime if wal.exists() else 0}"


def _state_records(con: sqlite3.Connection) -> bytes:
    con.row_factory = sqlite3.Row
    cols = {r[1] for r in con.execute("PRAGMA table_info(threads)")}
    want = [c for c in ("id", "title", "first_user_message", "source", "thread_source", "originator",
                        "model", "model_provider", "reasoning_effort", "agent_path", "agent_nickname",
                        "archived", "cwd", "created_at") if c in cols]
    # updated_at / rollout_path change on every write while Codex runs and nothing here uses
    # them; leaving them out keeps this export (and the re-parse it causes) stable.
    rows = con.execute(f"SELECT {', '.join(want)} FROM threads").fetchall()
    edges = []
    if con.execute("SELECT 1 FROM sqlite_master WHERE name='thread_spawn_edges'").fetchone():
        edges = [dict(r) for r in con.execute("SELECT * FROM thread_spawn_edges")]
    out = b"".join(orjson.dumps({"kind": "thread", **dict(r)}) + b"\n" for r in rows)
    out += b"".join(orjson.dumps({"kind": "edge", **e}) + b"\n" for e in edges)
    return out


def _contains(path: Path, needle: bytes) -> bool:
    try:
        with open(path, "rb") as f:
            if path.stat().st_size == 0:
                return False
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                return mm.find(needle) != -1
    except (OSError, ValueError):
        return False
