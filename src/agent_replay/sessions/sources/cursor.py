"""Cursor: agent transcripts, IDE composers, SDK agent runs and cursor-agent CLI chats.

Four stores describe Cursor conversations:

* ``~/.cursor/projects/<slug>/agent-transcripts/<id>/<id>.jsonl`` (plus ``subagents/``):
  user prompts, visible text and tool calls, no reasoning or tool results. Mirrored.
* ``~/.config/Cursor/User/globalStorage/state.vscdb``: IDE composers and their bubbles
  (reasoning, tool calls with results). Exported to ``cursor/ide/<composerId>.jsonl``.
* ``~/.cursor/projects/<slug>/sdk-agent-store/<hash>/index.db``: SDK runs (T3 Code drives
  Cursor this way). Streamed deltas are merged into whole blocks when exported to
  ``cursor/sdk/<agentId>.jsonl``.
* ``~/.config/cursor/chats/<md5(cwd)>/<chatId>/store.db``: cursor-agent CLI chats, a
  content-addressed blob store whose root blob lists the message blobs in order.
  Exported to ``cursor/cli/<convId>/<chatId>.jsonl``.

The transcripts duplicate the other three stores, which carry more detail; ``finalize``
marks a transcript as a hidden mirror of the IDE/CLI/SDK session it copies, and an SDK
run as a hidden mirror of the T3 Code thread that drove it.

Another machine's stores are imported under ``cursor/hosts/<host>/`` with the same layout.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

import orjson

from ..archive import MirrorRoot
from ..model import (Msg, diagnostic_channels, json_text, parse_ts, to_text,
                     tool_exit_code, tool_failure_status, tool_result_envelope, tool_status_text)
from .base import ExportContext, HostImport, ParseJob, Source, home

SRC = "cursor"
# Changing the parser alone cannot recover diagnostics omitted by an older
# database export. Invalidate the database and record cursors together.
EXPORT_VERSION = 2
PROJECTS = home(".cursor", "projects")
IDE_DB = home(".config", "Cursor", "User", "globalStorage", "state.vscdb")
IDE_WORKSPACES = home(".config", "Cursor", "User", "workspaceStorage")
CLI_CHATS = home(".config", "cursor", "chats")

TERMINAL_RUNS = ("FINISHED", "ERROR", "CANCELLED", "EXPIRED", "FAILED")
TASK_TOOLS = {"Task", "task", "task_v2", "run_subagent"}
DELEGATION_TOOLS = {"delegate_task": "task", "t3_thread_send": "message", "t3_thread_launch": "message",
                    "create_threads": "threads", "schedule_task": "prompt"}
# Harness-injected blocks that may appear inside <user_query>.
INJECTED_TAGS = ("t3_code_orchestration_instructions", "runtime_info", "pull_request_linking",
                 "system_reminder", "attached_files", "image_files", "manually_attached_skills",
                 "agent_skills", "cursor_commands", "user_info", "rules", "git_status")

_TS_RE = re.compile(r"<timestamp>(.*?)</timestamp>\s*", re.S)
_QUERY_RE = re.compile(r"<user_query>(.*?)(?:</user_query>|\Z)", re.S)
_REQUEST_RE = re.compile(r"<user_request>(.*?)</user_request>", re.S)
_BLOCK_RE = re.compile(r"<([a-z][a-z0-9_]*)(?:\s[^>]*)?>.*?</\1>", re.S)
_INJECTED_RE = re.compile(r"<(%s)(?:\s[^>]*)?>.*?</\1>\s*" % "|".join(INJECTED_TAGS), re.S)
_POWERED_RE = re.compile(r"powered by (?:Cursor )?([A-Z][A-Za-z]*(?: \d+(?:\.\d+)*)?)")
_STAMP_RE = re.compile(r"\w+, (\w{3})\w* (\d{1,2}), (\d{4}), (\d{1,2}):(\d{2}) ([AP]M)(?: \(UTC([+-]\d{1,2})(?::(\d{2}))?\))?")
_MONTHS = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
                                         "Nov", "Dec"), 1)}


# -- helpers shared by the four stores ---------------------------------------------------
def _ro(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
    con.execute("PRAGMA query_only=ON")
    return con


@contextmanager
def _ro_ctx(path: Path):
    con = _ro(path)
    try:
        yield con
    finally:
        con.close()


def _same(key: str) -> str:
    return key


def file_uri_path(uri: str) -> str:
    """``file:///c%3A/Users/x`` -> ``C:\\Users\\x``; POSIX paths stay as they are."""
    path = unquote(urlparse(uri).path) if uri.startswith(("file://", "vscode-remote://")) else uri
    return windows_path(path)


def windows_path(path: str) -> str:
    m = re.match(r"^/?([A-Za-z]):[\\/](.*)$", path or "")
    if not m:
        return path
    return f"{m.group(1).upper()}:\\" + m.group(2).replace("/", "\\")


def _sig(*paths: Path) -> str:
    parts = []
    for p in paths:
        try:
            st = p.stat()
            parts.append(f"{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            parts.append("-")
    return "|".join(parts)


def _j(text):
    if text is None or text == "":
        return None
    try:
        return orjson.loads(text)
    except (orjson.JSONDecodeError, TypeError):
        return text


def _key(text: str) -> str:
    return hashlib.blake2b(" ".join(text.split()).encode(), digest_size=8).hexdigest()


def _dumps(rec: dict) -> bytes:
    return orjson.dumps(rec, option=orjson.OPT_NON_STR_KEYS) + b"\n"


def stamp_ts(text: str) -> float | None:
    """Parse Cursor's ``Tuesday, Oct 6, 2026, 3:19 AM (UTC+3)`` timestamps."""
    m = _STAMP_RE.search(text or "")
    if not m:
        return None
    mon, day, year, hour, minute, ampm, off_h, off_m = m.groups()
    if mon not in _MONTHS:
        return None
    h = int(hour) % 12 + (12 if ampm == "PM" else 0)
    sign = -1 if off_h and off_h.startswith("-") else 1
    offset = timedelta(hours=abs(int(off_h)) if off_h else 0, minutes=int(off_m or 0)) * sign
    try:
        dt = datetime(int(year), _MONTHS[mon], int(day), h, int(minute), tzinfo=timezone(offset))
    except ValueError:
        return None
    return dt.timestamp()


def model_slug(name: str | None) -> str | None:
    """'Grok 4.7' -> 'grok-4.7'."""
    if not name:
        return None
    return "-".join(name.strip().lower().split())


def split_prompt(text: str, plain: bool = False) -> tuple[float | None, str, list[str], bool]:
    """Split a Cursor user message into (timestamp, human text, injected context, is_notification).

    ``plain``: the text is what the human typed (IDE bubbles), not a model-facing prompt.
    """
    text = text or ""
    ts = None
    m = _TS_RE.search(text)
    if m:
        ts = stamp_ts(m.group(1))
        text = text[: m.start()] + text[m.end():]
    if "<system_notification>" in text:
        return ts, text.strip(), [], True
    context: list[str] = []
    q = _QUERY_RE.search(text)
    if q:
        outside = (text[: q.start()] + text[q.end():]).strip()
        query = q.group(1)
        req = _REQUEST_RE.search(query)
        if req:
            rest = (query[: req.start()] + query[req.end():]).strip()
            query = req.group(1)
            if rest:
                context.append(rest)
        else:
            injected = [b.group(0).strip() for b in _INJECTED_RE.finditer(query)]
            if injected:
                context.extend(injected)
                query = _INJECTED_RE.sub("", query)
        if outside:
            blocks = [b.group(0) for b in _BLOCK_RE.finditer(outside)]
            loose = _BLOCK_RE.sub("", outside).strip()
            context.extend(blocks)
            if loose and loose != "[Image]":
                query = loose + "\n" + query
            elif loose == "[Image]":
                query = "[image]\n" + query.strip()
        return ts, query.strip(), context, False
    if plain:
        injected = [b.group(0).strip() for b in _INJECTED_RE.finditer(text)]
        return ts, _INJECTED_RE.sub("", text).strip(), injected, False
    # No <user_query>: the whole message is harness context (system info, tool lists).
    return ts, "", [text.strip()] if text.strip() else [], False


def is_program_prompt(query: str) -> bool:
    return "T3 Code is watching" in query or query.startswith("Update on pull request")


def emit_prompt(job: ParseJob, sid: str, nid: str, text: str, base: dict, *, ts=None,
                parent: str | None = None, delegated: bool = False, plain: bool = False) -> str:
    """Emit one Cursor user message (context + prompt). Returns the cleaned prompt."""
    p_ts, query, context, notification = split_prompt(text, plain)
    ts = p_ts or ts
    b = {**base, "ts": ts}
    if context:
        job.message(sid, Msg("context", "\n\n".join(context), f"{nid}:ctx", **b))
    if notification:
        job.message(sid, Msg("agent", query, nid, author_kind="program", author="Cursor",
                             direction="reply", tool="notification", **b))
        return ""
    if not query:
        return ""
    if parent is not None:
        job.message(sid, Msg("agent", query, nid, author_kind="model", author="parent agent",
                             direction="in", link_session=parent, **b))
    elif is_program_prompt(query):
        job.message(sid, Msg("agent", query, nid, author_kind="program", author="T3 Code",
                             direction="in", **b))
    elif delegated:
        job.message(sid, Msg("agent", query, nid, author_kind="model", author="delegating agent",
                             direction="in", tool="T3 Code", **b))
    else:
        job.message(sid, Msg("user", query, nid, author_kind="human", author="human", **b))
    return query


def task_text(args: dict) -> str:
    desc = args.get("description") or ""
    prompt = args.get("prompt") or ""
    return (f"**{desc}**\n\n" if desc else "") + (prompt if isinstance(prompt, str) else json_text(prompt))


def delegation_text(tool: str, args: dict) -> tuple[str, str]:
    body = args.get(DELEGATION_TOOLS[tool])
    body = body if isinstance(body, str) else json_text(body)
    target = args.get("target") or args.get("threadId") or args.get("title")
    if isinstance(target, dict):
        target = target.get("model") or target.get("providerInstanceId")
    if args.get("title"):
        body = f"**{args['title']}**\n\n{body}"
    return body or "", str(target or "T3 Code")


def pb_fields(data: bytes):
    """Minimal protobuf walker: yield (field number, wire type, value)."""
    i, n = 0, len(data)

    def varint(i):
        r = s = 0
        while True:
            if i >= n:
                raise ValueError("truncated varint")
            x = data[i]
            i += 1
            r |= (x & 0x7F) << s
            s += 7
            if x < 0x80:
                return r, i

    while i < n:
        key, i = varint(i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            v, i = varint(i)
        elif wire == 1:
            v, i = data[i:i + 8], i + 8
        elif wire == 2:
            ln, i = varint(i)
            v, i = data[i:i + ln], i + ln
        elif wire == 5:
            v, i = data[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        yield field, wire, v


def root_message_ids(root: bytes) -> list[str]:
    return [v.hex() for f, w, v in pb_fields(root) if f == 1 and w == 2 and len(v) == 32]


def store_meta(con: sqlite3.Connection) -> dict:
    row = con.execute("SELECT value FROM meta WHERE key='0'").fetchone()
    if not row:
        return {}
    try:
        return orjson.loads(bytes.fromhex(row[0]))
    except (ValueError, orjson.JSONDecodeError):
        return {}


class CursorSource(Source):
    name = SRC
    label = "Cursor"
    parser_version = 16

    def is_incremental(self, rel: str) -> bool:
        # IDE composer files are append-only logs where a bubble's latest copy wins.
        return "/ide/" not in rel

    def mirror_roots(self) -> list[MirrorRoot]:
        return [self._projects_root(PROJECTS, SRC)]

    @staticmethod
    def _projects_root(projects: Path, prefix: str) -> MirrorRoot:
        def include(rel: str) -> bool:
            parts = rel.split("/")
            return len(parts) > 2 and parts[1] in ("agent-transcripts", "agent-tools")

        return MirrorRoot(SRC, projects, f"{prefix}/projects", include=include,
                          prune_dirs=frozenset({"sdk-agent-store", "terminals", "mcps", "canvases",
                                                "assets", "node_modules", ".git"}))

    def handles(self, rel: str) -> bool:
        if not rel.startswith(SRC + "/") or not rel.endswith(".jsonl"):
            return False
        return "/agent-tools/" not in rel and "/compaction/" not in rel

    # == export ==============================================================================
    def export(self, ctx: ExportContext) -> list[str]:
        changed: list[str] = []
        for step in (self._export_ide, self._export_sdk, self._export_cli):
            try:
                changed += step(ctx)
            except sqlite3.Error:
                continue
        return changed

    def host_import(self, imp: HostImport) -> list[str]:
        base = imp.prefix(SRC)
        ctx = imp.ctx()
        changed = imp.mirror([self._projects_root(imp.profile / ".cursor" / "projects", base)])
        user = imp.first("AppData/Roaming/Cursor/User", ".config/Cursor/User")
        steps = []
        if user is not None:
            steps.append(lambda: self._export_ide(ctx, user / "globalStorage" / "state.vscdb",
                                                  user / "workspaceStorage", base, imp.key, imp.sqlite_copy))
        steps.append(lambda: self._export_sdk(ctx, imp.profile / ".cursor" / "projects", base, imp.key,
                                              imp.sqlite_copy))
        chats = imp.first(".cursor/chats", ".config/cursor/chats")
        if chats is not None:
            steps.append(lambda: self._export_cli(ctx, chats, base, imp.key, imp.sqlite_copy))
        for step in steps:
            try:
                changed += step()
            except sqlite3.Error:
                continue
        return changed

    # -- IDE ----------------------------------------------------------------------------
    def _export_ide(self, ctx: ExportContext, db: Path | None = None, workspaces: Path | None = None,
                    prefix: str = SRC, ckey=_same, opener=_ro_ctx) -> list[str]:
        db = db or IDE_DB
        workspaces = workspaces or IDE_WORKSPACES
        if not db.exists():
            return []
        sig = _sig(db, Path(f"{db}-wal")) + f":v{EXPORT_VERSION}"
        if ctx.get_cursor(SRC, ckey("ide")) == sig and not ctx.full:
            return []
        changed = []
        with opener(db) as con:
            headers = {}
            try:
                cur = con.execute("SELECT * FROM composerHeaders")  # older Cursor builds lack some columns
                cols = [c[0] for c in cur.description]
                for row in cur:
                    r = dict(zip(cols, row))
                    headers[r.get("composerId")] = {"workspaceId": r.get("workspaceId"),
                                                    "isSubagent": bool(r.get("isSubagent")),
                                                    "subagentTypeName": r.get("subagentTypeName")}
            except sqlite3.Error:
                pass
            composers = {}
            for key, value in con.execute(
                "SELECT key, value FROM cursorDiskKV WHERE key >= 'composerData:' AND key < 'composerData;'"
            ):
                d = _j(value)
                if isinstance(d, dict) and d.get("fullConversationHeadersOnly"):
                    composers[key[len("composerData:"):]] = (d, value)
            # A composer created from another one starts with copies of its bubbles.
            owner: dict[str, str] = {}
            for cid, (d, _) in sorted(composers.items(), key=lambda kv: kv[1][0].get("createdAt") or 0):
                for item in d.get("fullConversationHeadersOnly") or []:
                    owner.setdefault(item.get("bubbleId"), cid)
            parents = {}
            for cid, (d, _) in composers.items():
                for child in (d.get("subComposerIds") or []) + (d.get("subagentComposerIds") or []):
                    if isinstance(child, str):
                        parents[child] = cid
            for cid, (d, raw) in composers.items():
                lo, hi = f"bubbleId:{cid}:", f"bubbleId:{cid};"
                stamp = con.execute(
                    "SELECT count(*), sum(length(value)) FROM cursorDiskKV WHERE key >= ? AND key < ?", (lo, hi)
                ).fetchone()
                h = hashlib.sha1(f"{raw}|{stamp}".encode()).hexdigest() + f":v{EXPORT_VERSION}"
                key = ckey(f"ide:{cid}")
                try:
                    prev = orjson.loads(ctx.get_cursor(SRC, key) or "null")
                except orjson.JSONDecodeError:
                    prev = None  # older plain-hash cursor: rewrite the file once in the new format
                prev = prev if isinstance(prev, dict) else None
                if prev is not None and prev.get("h") == h and not ctx.full:
                    continue
                bubbles = {}
                for k, v in con.execute("SELECT key, value FROM cursorDiskKV WHERE key >= ? AND key < ?", (lo, hi)):
                    b = _j(v)
                    if isinstance(b, dict):
                        bubbles[k[len(lo):]] = b
                hdr = headers.get(cid, {})
                head = {
                    "rec": "composer", "id": cid, "name": d.get("name"), "subtitle": d.get("subtitle"),
                    "createdAt": d.get("createdAt"), "lastUpdatedAt": d.get("lastUpdatedAt"),
                    "unifiedMode": d.get("unifiedMode"), "status": d.get("status"),
                    "modelConfig": d.get("modelConfig"), "parent": parents.get(cid),
                    "isSubagent": hdr.get("isSubagent") or bool(d.get("isSubagent")),
                    "subagentTypeName": hdr.get("subagentTypeName"),
                    "workspace": self._workspace(d, hdr.get("workspaceId"), workspaces),
                    "contextTokensUsed": d.get("contextTokensUsed"), "usageData": d.get("usageData") or None,
                }
                recs: list[tuple[str, bytes]] = []
                for item in d.get("fullConversationHeadersOnly") or []:
                    b = bubbles.get(item.get("bubbleId"))
                    if b is not None:
                        rec = _compact_bubble(b)
                        if owner.get(b.get("bubbleId"), cid) != cid:
                            rec["copied_from"] = owner[b["bubbleId"]]
                            head["forked_from"] = head.get("forked_from") or owner[b["bubbleId"]]
                        recs.append((b.get("bubbleId"), _dumps(rec)))
                head["order"] = [bid for bid, _ in recs]
                rel = f"{prefix}/ide/{cid}.jsonl"
                # Append-only: a bubble that changes (streaming, edits) is appended again and
                # the parser keeps its latest copy, so no earlier revision is ever lost.
                head_b = _dumps(head)
                digest = lambda data: hashlib.blake2b(data, digest_size=8).hexdigest()  # noqa: E731
                if prev is None or not ctx.archive.path(rel).exists() or ctx.full:
                    ctx.archive.write_export(SRC, rel, f"{db}#{cid}", head_b + b"".join(r for _, r in recs),
                                             append=False)
                    state = {"h": h, "head": digest(head_b), "b": {bid: digest(r) for bid, r in recs}}
                else:
                    state = prev
                    out = []
                    if state.get("head") != digest(head_b):
                        out.append(head_b)
                        state["head"] = digest(head_b)
                    seen = state.setdefault("b", {})
                    for bid, r in recs:
                        if seen.get(bid) != digest(r):
                            out.append(r)
                            seen[bid] = digest(r)
                    if out:
                        ctx.archive.write_export(SRC, rel, f"{db}#{cid}", b"".join(out), append=True)
                    state["h"] = h
                ctx.set_cursor(SRC, key, orjson.dumps(state).decode())
                changed.append(rel)
            changed += self._export_orphans(ctx, con, set(composers), db, prefix, ckey)
        ctx.set_cursor(SRC, ckey("ide"), sig)
        return changed

    def _export_orphans(self, ctx, con, composers: set[str], db: Path, prefix: str, ckey) -> list[str]:
        """Sub-agent bubbles whose composer record is gone (``bubbleId:task-<toolCallId>:…``)."""
        groups: dict[str, int] = {}
        for (k,) in con.execute("SELECT key FROM cursorDiskKV WHERE key >= 'bubbleId:' AND key < 'bubbleId;'"):
            cid = k[len("bubbleId:"):].split(":", 1)[0]
            if cid not in composers:
                groups[cid] = groups.get(cid, 0) + 1
        changed = []
        for cid in sorted(groups):
            lo, hi = f"bubbleId:{cid}:", f"bubbleId:{cid};"
            stamp = con.execute(
                "SELECT count(*), sum(length(value)) FROM cursorDiskKV WHERE key >= ? AND key < ?", (lo, hi)
            ).fetchone()
            key = ckey(f"ide-orphan:{cid}")
            h = hashlib.sha1(str(stamp).encode()).hexdigest() + f":v{EXPORT_VERSION}"
            if ctx.get_cursor(SRC, key) == h and not ctx.full:
                continue
            bubbles = [b for (v,) in con.execute("SELECT value FROM cursorDiskKV WHERE key >= ? AND key < ?", (lo, hi))
                       if isinstance(b := _j(v), dict)]
            bubbles.sort(key=lambda b: str(b.get("createdAt") or ""))
            if not bubbles:
                continue
            # Some ids join the call id and the function-call id with a newline.
            call_id = (cid[len("task-"):] if cid.startswith("task-") else cid).split("\n", 1)[0]
            parent = None
            for (k,) in con.execute(
                "SELECT key FROM cursorDiskKV WHERE key >= 'bubbleId:' AND key < 'bubbleId;' AND instr(value, ?) > 0 "
                "AND NOT (key >= ? AND key < ?) LIMIT 1", (f'"{call_id}', lo, hi)
            ):
                parent = k[len("bubbleId:"):].split(":", 1)[0]
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", cid)
            head = {"rec": "composer", "id": safe, "name": None, "createdAt": bubbles[0].get("createdAt"),
                    "lastUpdatedAt": bubbles[-1].get("createdAt"), "parent": parent,
                    "isSubagent": parent is not None or cid.startswith("task-"), "orphan": True}
            out = [_dumps(head), *(_dumps(_compact_bubble(b)) for b in bubbles)]
            rel = f"{prefix}/ide/{safe}.jsonl"
            # As with regular composers, retain bubbles that have since
            # disappeared from the native store.
            ctx.archive.write_export(SRC, rel, f"{db}#{cid}", b"".join(out), append=not ctx.full)
            ctx.set_cursor(SRC, key, h)
            changed.append(rel)
        return changed

    @staticmethod
    def _workspace(d: dict, workspace_id: str | None, workspaces: Path | None = None) -> str | None:
        workspaces = workspaces or IDE_WORKSPACES
        ident = d.get("workspaceIdentifier") or {}
        uri = ident.get("uri") or {}
        if isinstance(uri, dict) and uri.get("fsPath"):
            return windows_path(uri["fsPath"])
        wid = workspace_id or ident.get("id")
        if not wid or wid == "empty-window":
            return None
        try:
            ws = orjson.loads((workspaces / wid / "workspace.json").read_bytes())
        except (OSError, orjson.JSONDecodeError):
            return None
        folder = ws.get("folder") or ws.get("workspace")
        if isinstance(folder, str) and folder.startswith(("file://", "vscode-remote://")):
            return file_uri_path(folder)
        return folder

    # -- SDK agent store ------------------------------------------------------------------
    def _export_sdk(self, ctx: ExportContext, projects: Path | None = None, prefix: str = SRC, ckey=_same,
                    opener=_ro_ctx) -> list[str]:
        projects = projects or PROJECTS
        changed = []
        for index_db in sorted(projects.glob("*/sdk-agent-store/*/index.db")):
            key = ckey(f"sdkdb:{index_db.parent.parent.parent.name}/{index_db.parent.name}")
            sig = _sig(index_db, Path(f"{index_db}-wal")) + f":v{EXPORT_VERSION}"
            if ctx.get_cursor(SRC, key) == sig and not ctx.full:
                continue
            try:
                with opener(index_db) as con:
                    con.row_factory = sqlite3.Row
                    for agent in con.execute("SELECT * FROM agents ORDER BY created_at").fetchall():
                        rel = self._export_sdk_agent(ctx, con, index_db, dict(agent), prefix, ckey, opener)
                        if rel:
                            changed.append(rel)
            except sqlite3.Error:
                continue
            ctx.set_cursor(SRC, key, sig)
        return changed

    def _export_sdk_agent(self, ctx, con, index_db: Path, agent: dict, prefix: str = SRC, ckey=_same,
                          opener=_ro_ctx) -> str | None:
        aid = agent["agent_id"]
        rel = f"{prefix}/sdk/{aid}.jsonl"
        key = ckey(f"sdk:{aid}")
        st = _j(ctx.get_cursor(SRC, key)) or {}
        fresh = ctx.full or not st or not ctx.archive.path(rel).exists()
        if fresh:
            st = {}
        out: list[bytes] = []
        meta = _j(agent.pop("metadata_json", None)) or {}
        agent.pop("latest_checkpoint_ref_json", None)
        head = {"rec": "agent", **agent, "initialMode": meta.get("initialMode") if isinstance(meta, dict) else None,
                "store": str(index_db.parent)}
        # Status and updated_at change while a run is live; write them only alongside new runs.
        stable = {k: v for k, v in head.items() if k not in ("status", "updated_at", "active_run_id")}
        ah = hashlib.sha1(orjson.dumps(stable, option=orjson.OPT_SORT_KEYS)).hexdigest()
        done = set(st.get("runs") or [])
        runs = [dict(r) for r in con.execute(
            "SELECT * FROM runs WHERE agent_id=? ORDER BY turn_number", (aid,))]
        refreshed = None
        if done and st.get("v") != EXPORT_VERSION:
            existing = {r["run_id"]: r for r in runs if r["run_id"] in done}
            refreshed = self._refresh_sdk_tools(ctx.archive.path(rel), con, existing)
        st["v"] = EXPORT_VERSION
        new = [r for r in runs if r["run_id"] not in done and r["status"] in TERMINAL_RUNS]
        if ah != st.get("ah") or new:
            out.append(_dumps(head))
            st["ah"] = ah
        if new:
            prompts = self._sdk_prompts(index_db, aid, opener)
            used = st.get("prompt_rowid", 0)
            for run in new:
                prompt, used = _pick_prompt(prompts, used, parse_ts(run.get("started_at") or run.get("created_at")))
                out += self._sdk_run_records(con, run, prompt)
                done.add(run["run_id"])
            st["prompt_rowid"] = used
            st["runs"] = sorted(done)
        if refreshed is not None:
            # Replacement saves the previous version and forces reindexing
            # even when the new file has the same byte count.
            ctx.archive.write_export(SRC, rel, f"{index_db}#{aid}", refreshed + b"".join(out), append=False)
        elif out:
            ctx.archive.write_export(SRC, rel, f"{index_db}#{aid}", b"".join(out), append=not fresh)
        ctx.set_cursor(SRC, key, orjson.dumps(st).decode())
        return rel if out or refreshed is not None else None

    @classmethod
    def _refresh_sdk_tools(cls, path, con, runs):
        """Enrich matching calls in place in the log's order, never re-pair prompts.

        Cursor can prune old event streams independently of the prompt store.
        Preserve every archived line without a matching call and only keep one
        run's fresh records in memory at a time.
        """
        if not runs:
            return None
        current = None
        tools = {}
        changed = False
        output = bytearray()
        with path.open("rb") as archive:
            for line in archive:
                old = _j(line)
                if isinstance(old, dict) and old.get("rec") == "item" and old.get("type") == "tool":
                    rid = old.get("run_id")
                    if rid in runs and rid != current:
                        current = rid
                        records = cls._sdk_run_records(con, runs[rid], None)
                        tools = {(r["seq"], r["call_id"]): r for r in map(orjson.loads, records)
                                 if r.get("type") == "tool"}
                    if rid in runs and (new := tools.get((old.get("seq"), old.get("call_id")))):
                        updated = {**old, **_tool_fields(new)}
                        if new.get("result") is not None:
                            updated["result"] = _merge_result(old.get("result"), new["result"])
                        if updated != old:
                            line = _dumps(updated)
                            changed = True
                output.extend(line)
        return bytes(output) if changed else None

    @staticmethod
    def _sdk_prompts(index_db: Path, aid: str, opener=_ro_ctx) -> list[tuple[int, float | None, str]]:
        store = index_db.parent / "agents" / ("agent-" + hashlib.sha256(aid.encode()).hexdigest()) / "store.db"
        if not store.exists():
            return []
        out = []
        try:
            with opener(store) as con:
                for rowid, data in con.execute(
                    "SELECT rowid, data FROM blobs WHERE substr(data, 1, 15) = CAST('{\"role\":\"user\",' AS BLOB) "
                    "ORDER BY rowid"
                ):
                    try:
                        msg = orjson.loads(data)
                    except orjson.JSONDecodeError:
                        continue
                    text = to_text(msg.get("content"))
                    if "<user_query>" not in text:
                        continue
                    m = _TS_RE.search(text)
                    out.append((rowid, stamp_ts(m.group(1)) if m else None, text))
        except sqlite3.Error:
            pass
        return out

    @staticmethod
    def _sdk_run_records(con, run: dict, prompt: str | None) -> list[bytes]:
        blocks: list[dict] = []
        tools: dict[str, dict] = {}
        cur = None
        last_status = (None, None)
        for seq, created, payload in con.execute(
            "SELECT seq, created_at, payload_json FROM run_events WHERE run_id=? ORDER BY seq", (run["run_id"],)
        ):
            p = _j(payload)
            m = (p or {}).get("message") if isinstance(p, dict) else None
            if not isinstance(m, dict):
                continue
            t = m.get("type")
            if t in ("thinking", "assistant"):
                kind = "thinking" if t == "thinking" else "text"
                if kind == "thinking":
                    text = m.get("text")
                else:
                    parts = (m.get("message") or {}).get("content") or []
                    text = parts if isinstance(parts, str) else "".join(
                        p.get("text") or "" for p in parts if isinstance(p, dict))
                if cur is not None and cur["type"] == kind:
                    cur["text"] += text or ""
                    cur["last_seq"] = seq
                else:
                    cur = {"type": kind, "seq": seq, "last_seq": seq, "ts": created, "text": text or ""}
                    blocks.append(cur)
                if m.get("thinking_duration_ms"):
                    cur["duration_ms"] = m["thinking_duration_ms"]
            elif t == "tool_call":
                cur = None
                cid = m.get("call_id") or f"seq{seq}"
                blk = tools.get(cid)
                if blk is None:
                    blk = tools[cid] = {"type": "tool", "seq": seq, "ts": created, "call_id": cid}
                    blocks.append(blk)
                blk["name"] = m.get("name") or blk.get("name")
                # The SDK can publish status, stderr and output as separate
                # updates to one call. An absent field is not a reset.
                blk.update(_tool_fields(m))
                if m.get("args"):
                    blk["args"] = m["args"]
                if m.get("result") is not None:
                    blk["result"] = _merge_result(blk.get("result"), m["result"])
                    blk["done_ts"] = created
            elif t == "status":
                cur = None
                last_status = (seq, created)
        if run.get("status") != "FINISHED" or run.get("error_code"):
            blocks.append({"type": "status", "seq": last_status[0] if last_status[0] is not None else "end",
                           "ts": run.get("finished_at") or run.get("cancelled_at") or last_status[1],
                           "status": run.get("status"), "error": run.get("error_code")})
        head = {"rec": "run", **{k: run.get(k) for k in (
            "run_id", "agent_id", "turn_number", "status", "model", "error_code", "created_at", "started_at",
            "finished_at", "cancelled_at")},
            "params": _j(run.get("model_params_json")), "usage": _j(run.get("usage_json")),
            "result": run.get("result"), "prompt": prompt}
        out = [_dumps(head)]
        for i, b in enumerate(blocks):
            if b["type"] in ("thinking", "text") and not b["text"].strip():
                continue
            out.append(_dumps({"rec": "item", "run_id": run["run_id"], "turn": run.get("turn_number"), "i": i, **b}))
        return out

    # -- cursor-agent CLI -----------------------------------------------------------------
    def _export_cli(self, ctx: ExportContext, chats: Path | None = None, prefix: str = SRC, ckey=_same,
                    opener=_ro_ctx) -> list[str]:
        chats = chats or CLI_CHATS
        changed = []
        for store in sorted(chats.glob("*/*/store.db")):
            conv, chat = store.parent.parent.name, store.parent.name
            rel = f"{prefix}/cli/{conv}/{chat}.jsonl"
            key = ckey(f"cli:{conv}/{chat}")
            meta_path = store.parent / "meta.json"
            sig = _sig(store, Path(f"{store}-wal"), meta_path)
            st = _j(ctx.get_cursor(SRC, key)) or {}
            if st.get("sig") == sig and not ctx.full:
                continue
            try:
                out, append, st = self._cli_records(store, meta_path, st, ctx.full or not ctx.archive.path(rel).exists(),
                                                    opener)
            except (sqlite3.Error, ValueError):
                continue
            st["sig"] = sig
            if out:
                ctx.archive.write_export(SRC, rel, str(store), b"".join(out), append=append)
                changed.append(rel)
            ctx.set_cursor(SRC, key, orjson.dumps(st).decode())
        return changed

    @staticmethod
    def _cli_records(store: Path, meta_path: Path, st: dict, fresh: bool, opener=_ro_ctx):
        try:
            file_meta = orjson.loads(meta_path.read_bytes())
        except (OSError, orjson.JSONDecodeError):
            file_meta = {}
        with opener(store) as con:
            meta = store_meta(con)
            meta.pop("blobEncryptionKey", None)
            root_id = meta.get("latestRootBlobId")
            row = con.execute("SELECT data FROM blobs WHERE id=?", (root_id,)).fetchone() if root_id else None
            ids = root_message_ids(row[0]) if row else []
            n = st.get("n", 0)
            prefix_ok = not fresh and n <= len(ids) and \
                hashlib.sha1("".join(ids[:n]).encode()).hexdigest() == st.get("h")
            start = n if prefix_ok else 0
            out = []
            head = {"rec": "meta", **{k: v for k, v in file_meta.items()},
                    **{f"store_{k}": v for k, v in meta.items() if k != "latestRootBlobId"}}
            mh = hashlib.sha1(orjson.dumps(head, option=orjson.OPT_SORT_KEYS)).hexdigest()
            if not prefix_ok or mh != st.get("mh"):
                out.append(_dumps(head))
            for i in range(start, len(ids)):
                r = con.execute("SELECT data FROM blobs WHERE id=?", (ids[i],)).fetchone()
                if r is None or not bytes(r[0][:1]) == b"{":
                    continue
                try:
                    msg = orjson.loads(r[0])
                except orjson.JSONDecodeError:
                    continue
                out.append(_dumps({"rec": "msg", "i": i, "id": ids[i], "role": msg.get("role"),
                                   "msg_id": msg.get("id"), "content": _compact_cli_content(msg.get("content"))}))
        new_state = {"n": len(ids), "h": hashlib.sha1("".join(ids).encode()).hexdigest(), "mh": mh}
        return out, prefix_ok, new_state

    # == parse ===============================================================================
    def parse(self, job: ParseJob) -> None:
        kind = job.inner.split("/")[1]
        if kind == "projects":
            self._parse_transcript(job)
        elif kind == "ide":
            self._parse_ide(job)
        elif kind == "sdk":
            self._parse_sdk(job)
        elif kind == "cli":
            self._parse_cli(job)

    # -- transcripts ----------------------------------------------------------------------
    @staticmethod
    def transcript_ids(rel: str) -> tuple[str, str | None, str, str]:
        """(session id, parent id, transcript dir name, project slug) for a transcript path."""
        parts = rel.split("/")
        # cursor/projects/<slug>/agent-transcripts/<dir>/<dir>.jsonl
        # cursor/projects/<slug>/agent-transcripts/<dir>/subagents/<child>.jsonl
        slug, top = parts[2], parts[4]
        # agent-* ids come from the SDK and are unique (T3 Code records them as cursor:<id>).
        # Plain ids are chat ids that cursor-agent reuses across workspaces on --resume.
        base = f"cursor:{top}" if top.startswith("agent-") else f"cursor:{slug}:{top}"
        if len(parts) >= 7 and parts[5] == "subagents":
            return f"{base}:{parts[6][: -len('.jsonl')]}", base, top, slug
        return base, None, top, slug

    def _parse_transcript(self, job: ParseJob) -> None:
        sid, parent, top, slug = self.transcript_ids(job.inner)
        st = job.state
        if job.full:
            st.clear()
        try:
            mtime = job.path.stat().st_mtime
        except OSError:
            mtime = None
        if not st.get("init"):
            st["init"] = True
            fields = dict(harness="Cursor (agent transcript)", native_id=top, project_slug=slug,
                          root_id=parent or sid)
            if parent:
                fields.update(parent_id=parent, relation="subagent", origin="model",
                              harness="Cursor (agent transcript) sub-agent")
            job.session(sid, SRC, **fields)
        job.session(sid, SRC, updated_at=mtime)
        tasks = st.setdefault("tasks", {})
        for offset, length, d in job.json_lines():
            base = {"raw_ref": job.ref(offset, length)}
            if d.get("type") == "turn_ended":
                status = str(d.get("status") or "").lower()
                if status not in ("", "success") or d.get("error"):
                    stopped = status in {"failed", "error", "cancelled", "canceled", "interrupted",
                                         "aborted", "declined", "expired", "timed_out"} or d.get("error")
                    job.message(sid, Msg("event", f"Turn ended ({status}): {d.get('error') or ''}".strip(),
                                         f"{offset}", tool="run_status" if stopped else None, **base))
                continue
            role = d.get("role")
            content = (d.get("message") or {}).get("content")
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            if role == "user":
                text = "\n".join(b.get("text", "") for b in content or [] if isinstance(b, dict))
                first = parent is not None and not st.get("first")
                query = emit_prompt(job, sid, f"{offset}", text, base, parent=parent if first else None)
                if query:
                    if not st.get("first"):
                        st["first"] = True
                        job.session(sid, SRC, prompt_key=_key(query))
                continue
            if role != "assistant":
                continue
            for i, b in enumerate(content or []):
                if not isinstance(b, dict):
                    continue
                nid = f"{offset}:{i}"
                if b.get("type") == "text":
                    if (b.get("text") or "").strip():
                        job.message(sid, Msg("output", b["text"], nid, author_kind="model", **base))
                elif b.get("type") == "tool_use":
                    self._transcript_tool(job, sid, nid, b.get("name") or "tool", b.get("input") or {}, base, tasks)
        if tasks:
            job.session(sid, SRC, task_calls=dict(tasks))

    @staticmethod
    def _transcript_tool(job, sid, nid, name, inp, base, tasks) -> None:
        tool, args = name, inp
        if name == "CallDynamicTool" and isinstance(inp, dict):
            args = inp.get("arguments") or {}
            tool = f"{inp.get('namespace')}.{inp.get('toolName')}" if inp.get("namespace") else inp.get("toolName")
            short = inp.get("toolName") or ""
        else:
            short = name
        if short in TASK_TOOLS and isinstance(args, dict):
            text = task_text(args)
            tasks[_key(args.get("prompt") or "")] = nid
            job.message(sid, Msg("agent", text, nid, author_kind="model", direction="out",
                                 recipient=args.get("subagent_type") or "sub-agent", tool="Task", **base))
        elif short in DELEGATION_TOOLS and isinstance(args, dict):
            body, target = delegation_text(short, args)
            job.message(sid, Msg("agent", body, nid, author_kind="model", direction="out", recipient=target,
                                 tool=short, **base))
        else:
            job.message(sid, Msg("tool_call", json_text(args), nid, author_kind="model", tool=tool, **base))

    # -- IDE ------------------------------------------------------------------------------
    def _parse_ide(self, job: ParseJob) -> None:
        # The file is an append-only log: keep the latest composer record and the latest
        # copy of each bubble, in the composer's current order (bubbles no longer listed are
        # kept, after the others, so nothing archived disappears from the index).
        head = None
        bubbles: dict[str, tuple[int, int, dict]] = {}
        first_seen: list[str] = []
        for offset, length, d in job.json_lines():
            if d.get("rec") == "composer":
                head = (offset, length, d)
            elif d.get("rec") == "bubble":
                bid = d.get("bubbleId") or f"o{offset}"
                if bid not in bubbles:
                    first_seen.append(bid)
                bubbles[bid] = (offset, length, d)
        if head is None:
            return
        order = [b for b in (head[2].get("order") or []) if b in bubbles]
        listed = set(order)
        order += [b for b in first_seen if b not in listed] if order else first_seen
        sid = None
        model = None
        for offset, length, d in [head] + [bubbles[b] for b in order]:
            base = {"raw_ref": job.ref(offset, length)}
            if d.get("rec") == "composer":
                cid = d["id"]
                sid = f"cursor-ide:{cid}"
                mc = d.get("modelConfig") or {}
                parent = f"cursor-ide:{d['parent']}" if d.get("parent") else None
                sub = bool(parent or d.get("isSubagent"))
                fork = f"cursor-ide:{d['forked_from']}" if d.get("forked_from") and not sub else None
                job.session(
                    sid, SRC, title=d.get("name"), title_rank=2, project=d.get("workspace"),
                    harness="Cursor IDE" + (" sub-agent" if sub else ""),
                    origin="model" if sub else "human",
                    relation="subagent" if sub else ("fork" if fork else None),
                    parent_id=parent or fork, root_id=parent or fork or sid,
                    started_at=parse_ts(d.get("createdAt")), updated_at=parse_ts(d.get("lastUpdatedAt")),
                    mode=d.get("unifiedMode"), status=d.get("status"), subtitle=d.get("subtitle"),
                    model=mc.get("modelName"), model_config=mc or None, subagent_type=d.get("subagentTypeName"), native_id=cid,
                )
                if parent:
                    job.link(parent, sid, "subagent")
                elif fork:
                    job.link(fork, sid, "fork")
                continue
            if sid is None or d.get("rec") != "bubble":
                continue
            bid = d.get("bubbleId") or f"o{offset}"
            ts = parse_ts(d.get("createdAt"))
            b = {**base, "ts": ts, "inherited": bool(d.get("copied_from"))}
            # A composer default is mutable. Only the bubbles within a
            # turn can identify its model, including the user's selection.
            if d.get("type") == 1 or d.get("model"):
                model = d.get("model")
            if d.get("type") == 1:
                text = d.get("text") or d.get("richText") or ""
                emit_prompt(job, sid, bid, text, b, ts=ts, plain=True)
                continue
            mk = dict(author_kind="model", author=model, model=model)
            if (d.get("thinking") or "").strip():
                job.message(sid, Msg("thinking", d["thinking"], f"{bid}:think", **mk, **b))
            tf = d.get("tool")
            if tf:
                name = tf.get("name") or "tool"
                args = _j(tf.get("params")) or _j(tf.get("rawArgs")) or {}
                text, failed = _tool_outcome(tf)
                delegated = name in TASK_TOOLS and isinstance(args, dict)
                if delegated:
                    job.message(sid, Msg("agent", task_text(args), bid, direction="out",
                                         recipient=args.get("subagent_type") or "sub-agent", tool=name, **mk, **b))
                else:
                    job.message(sid, Msg("tool_call", json_text(args), bid, tool=name, **mk, **b))
                if delegated and not failed:
                    if tf.get("result") is not None:
                        job.message(sid, Msg("agent", text, f"{bid}:out", author_kind="model",
                                             author="sub-agent", direction="reply", tool=name, **b))
                elif tf.get("result") is not None or text:
                    job.message(sid, Msg("tool_result", text, f"{bid}:out", author_kind="tool", tool=name, **b))
            if (d.get("text") or "").strip():
                # A bubble may also own the call ID. Give the answer a
                # distinct stable identity so indexing cannot deduplicate it.
                job.message(sid, Msg("output", d["text"], f"{bid}:text" if tf else bid, **mk, **b))

    # -- SDK ------------------------------------------------------------------------------
    def _parse_sdk(self, job: ParseJob) -> None:
        aid = job.rel.rsplit("/", 1)[1][: -len(".jsonl")]
        sid = f"cursor-sdk:{aid}"
        st = job.state
        if job.full:
            st.clear()
        for offset, length, d in job.json_lines():
            base = {"raw_ref": job.ref(offset, length)}
            rec = d.get("rec")
            if rec == "agent":
                name = d.get("name") or ""
                t3 = name.startswith("T3 Code ")
                st["delegated"] = ":delegated-task:" in name
                job.session(
                    sid, SRC, project=d.get("workspace_ref"),
                    harness="Cursor SDK (T3 Code)" if t3 else "Cursor SDK",
                    origin="program" if t3 else "human", root_id=sid,
                    started_at=parse_ts(d.get("created_at")), updated_at=parse_ts(d.get("updated_at")),
                    t3_thread_id=name[len("T3 Code "):] if t3 else None, agent_name=name or None,
                    native_id=aid, agent_status=d.get("status"),
                )
                continue
            if rec == "run":
                st["model"] = d.get("model")
                st["stopped"] = bool(d.get("error_code") or d.get("status") in TERMINAL_RUNS and d["status"] != "FINISHED")
                ts = parse_ts(d.get("started_at") or d.get("created_at"))
                job.session(sid, SRC, updated_at=parse_ts(d.get("finished_at")))
                query = emit_prompt(job, sid, f"{d['run_id']}:prompt", d.get("prompt") or "", base, ts=ts,
                                    delegated=st.get("delegated") and d.get("turn_number") == 1)
                st["promptless"] = not query
                continue
            if rec != "item":
                continue
            model = st.get("model")
            nid = f"{d['run_id']}:{d.get('seq')}"
            b = {**base, "ts": parse_ts(d.get("ts"))}
            mk = dict(author_kind="model", author=model, model=model)
            t = d.get("type")
            boundary = st.pop("promptless", False)
            if boundary and t != "status":
                job.message(sid, Msg("event", "Run started without a recorded request",
                                     f"{d['run_id']}:boundary", tool="missing_prompt", **b))
            if t == "thinking":
                job.message(sid, Msg("thinking", d.get("text") or "", nid, **mk, **b))
            elif t == "text":
                job.message(sid, Msg("output", d.get("text") or "", nid,
                                     final=False if st.get("stopped") else None, **mk, **b))
            elif t == "status":
                status = (d.get("status") or "ended").lower()
                stopped = st.get("stopped") or d.get("error")
                # FINISHED describes the lifecycle, not whether the request
                # succeeded. Keep a failure visible even on a boundary event.
                if stopped and status in ("finished", "ended"):
                    status = f"error ({status})"
                text = f"Run {status}" + (f": {d['error']}" if d.get("error") else "")
                # When a run contains just its status, that existing event is
                # the boundary. Avoid adding a second entry in the reader.
                tool = "missing_prompt" if boundary else ("run_status" if stopped else None)
                job.message(sid, Msg("event", text, nid, tool=tool, model=model, **b))
            elif t == "tool":
                self._sdk_tool(job, sid, nid, d, mk, b)

    @staticmethod
    def _sdk_tool(job, sid, nid, d, mk, b) -> None:
        name = d.get("name") or "tool"
        args = d.get("args") or {}
        res = d.get("result")
        text, failed = _tool_outcome(d)
        rb = {**b, "ts": parse_ts(d.get("done_ts")) or b["ts"]}
        if name in TASK_TOOLS and isinstance(args, dict):
            job.message(sid, Msg("agent", task_text(args), nid, direction="out",
                                 recipient=args.get("subagent_type") or "sub-agent", tool="task", **mk, **b))
            if failed:
                job.message(sid, Msg("tool_result", text,
                                     f"{nid}:out", author_kind="tool", tool="task", **rb))
            elif res is not None:
                job.message(sid, Msg("agent", _task_result(res), f"{nid}:out", author_kind="model",
                                     author="sub-agent", direction="reply", tool="task", **rb))
            return
        tool = name
        if name == "mcp" and isinstance(args, dict):
            short = args.get("toolName") or args.get("name") or ""
            tool = f"mcp:{args.get('providerIdentifier') or args.get('serverName') or ''}.{short}".replace(":.", ":")
            inner = args.get("args") or args.get("arguments")
            if short in DELEGATION_TOOLS and isinstance(inner, dict):
                body, target = delegation_text(short, inner)
                job.message(sid, Msg("agent", body, nid, direction="out", recipient=target, tool=short, **mk, **b))
                if res is not None or text:
                    job.message(sid, Msg("tool_result", text, f"{nid}:out", author_kind="tool",
                                         tool=short, **rb))
                return
        job.message(sid, Msg("tool_call", json_text(args), nid, tool=tool, **mk, **b))
        if res is not None or text:
            job.message(sid, Msg("tool_result", text, f"{nid}:out", author_kind="tool", tool=tool, **rb))

    # -- CLI ------------------------------------------------------------------------------
    def _parse_cli(self, job: ParseJob) -> None:
        parts = job.inner[: -len(".jsonl")].split("/")
        conv, chat = parts[2], parts[3]
        sid = f"cursor-cli:{conv}:{chat}"
        st = job.state
        if job.full:
            st.clear()
        calls = st.setdefault("calls", {})
        for offset, length, d in job.json_lines():
            base = {"raw_ref": job.ref(offset, length)}
            rec = d.get("rec")
            if rec == "meta":
                name = d.get("store_name")
                job.session(
                    sid, SRC, project=d.get("cwd"), harness="Cursor Agent CLI", root_id=sid,
                    title=name if name and name != "New Agent" else None, title_rank=2,
                    started_at=parse_ts(d.get("createdAtMs") or d.get("store_createdAt")),
                    updated_at=parse_ts(d.get("updatedAtMs")), native_id=chat, conv_id=conv,
                    mode=d.get("store_mode"), run_everything=d.get("store_isRunEverything"),
                )
                continue
            if rec != "msg":
                continue
            role = d.get("role")
            mid = f"{d.get('i', offset)}:{d.get('id', '')[:16]}"
            content = d.get("content")
            if role == "system":
                text = to_text(content)
                m = _POWERED_RE.search(text)
                if m:
                    st["model"] = model_slug(m.group(1))
                job.message(sid, Msg("context", text, mid, tool="system_prompt", **base))
                continue
            model = st.get("model")
            mk = dict(author_kind="model", author=model, model=model)
            if role == "user":
                query = emit_prompt(job, sid, mid, to_text(content), base)
                if query and not st.get("first"):
                    st["first"] = True
                    job.session(sid, SRC, prompt_key=_key(query))
                continue
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            for i, part in enumerate(content or []):
                if not isinstance(part, dict):
                    continue
                nid = f"{mid}:{i}"
                pt = part.get("type")
                if role == "assistant":
                    if pt == "reasoning" and (part.get("text") or "").strip():
                        job.message(sid, Msg("thinking", part["text"], nid, **mk, **base))
                    elif pt == "text" and (part.get("text") or "").strip():
                        job.message(sid, Msg("output", part["text"], nid, **mk, **base))
                    elif pt == "tool-call":
                        name = part.get("toolName") or "tool"
                        args = part.get("args") or {}
                        if name in TASK_TOOLS and isinstance(args, dict):
                            calls[part.get("toolCallId")] = "task"
                            job.message(sid, Msg("agent", task_text(args), nid, direction="out",
                                                 recipient=args.get("subagent_type") or "sub-agent", tool=name,
                                                 **mk, **base))
                        else:
                            job.message(sid, Msg("tool_call", json_text(args), nid, tool=name, **mk, **base))
                elif role == "tool" and pt == "tool-result":
                    name = part.get("toolName") or "tool"
                    text, failed = _tool_outcome(part)
                    if calls.get(part.get("toolCallId")) == "task" and not failed:
                        job.message(sid, Msg("agent", text, nid, author_kind="model", author="sub-agent",
                                             direction="reply", tool=name, **base))
                    else:
                        job.message(sid, Msg("tool_result", text, nid, author_kind="tool", tool=name, **base))

    # == cross-store reconciliation ==========================================================
    def finalize(self, indexer) -> None:
        conn = indexer.conn
        rows = conn.execute(
            "SELECT id, parent_id, hidden, model, provider, project, extra FROM sessions WHERE source=?", (SRC,)
        ).fetchall()
        if not rows:
            return
        sessions = {r["id"]: (dict(r), orjson.loads(r["extra"]) if r["extra"] else {}) for r in rows}
        t3_ids = {r[0] for r in conn.execute("SELECT id FROM sessions WHERE source='t3'")}
        t3_native: dict[str, str] = {}
        for r in conn.execute("SELECT id, extra FROM sessions WHERE source='t3' AND extra LIKE '%native_sessions%'"):
            for native in (orjson.loads(r["extra"]).get("native_sessions") or []):
                t3_native[native] = r["id"]
        cli_by_chat: dict[str, list[tuple[str, str | None]]] = {}
        for sid, (_, extra) in sessions.items():
            if sid.startswith("cursor-cli:"):
                cli_by_chat.setdefault(sid.rsplit(":", 1)[1], []).append((sid, extra.get("prompt_key")))

        mirrors: list[tuple[str, str]] = []  # (canonical, mirror)
        for sid, (row, extra) in sessions.items():
            if sid.startswith("cursor-sdk:"):
                aid = sid[len("cursor-sdk:"):]
                t3 = None
                if extra.get("t3_thread_id") and f"t3:{extra['t3_thread_id']}" in t3_ids:
                    t3 = f"t3:{extra['t3_thread_id']}"
                t3 = t3 or t3_native.get(f"cursor:{aid}")
                if t3:
                    mirrors.append((t3, sid))
                elif f"cursor:{aid}" in sessions:
                    mirrors.append((sid, f"cursor:{aid}"))
            elif sid.startswith("cursor:") and row["parent_id"] is None:
                native = extra.get("native_id") or ""
                if f"cursor-ide:{native}" in sessions:
                    mirrors.append((f"cursor-ide:{native}", sid))
                    continue
                cands = cli_by_chat.get(native) or []
                match = [c for c, k in cands if k and k == extra.get("prompt_key")]
                if not match and len(cands) == 1:
                    match = [cands[0][0]]
                if match:
                    mirrors.append((match[0], sid))

        nonempty = {r[0] for r in conn.execute("SELECT id FROM sessions WHERE n_messages > 0")}
        conn.execute("BEGIN IMMEDIATE")
        try:
            for canon, mirror in mirrors:
                if canon not in nonempty or mirror not in nonempty:
                    # Nothing to show on one side (yet): no mirror relation.
                    conn.execute("DELETE FROM links WHERE src=? AND dst=? AND kind='mirror'", (canon, mirror))
                    continue
                conn.execute("UPDATE sessions SET hidden=1 WHERE id=? AND hidden=0", (mirror,))
                conn.execute("INSERT OR IGNORE INTO links(src, dst, kind) VALUES (?,?, 'mirror')", (canon, mirror))
                # A transcript lacks the model and the working directory; take them from the original.
                conn.execute(
                    """UPDATE sessions SET
                           model = coalesce(model, (SELECT model FROM sessions WHERE id=?)),
                           provider = coalesce(provider, (SELECT provider FROM sessions WHERE id=?)),
                           project = coalesce(project, (SELECT project FROM sessions WHERE id=?))
                       WHERE id=?""",
                    (canon, canon, canon, mirror),
                )
            # Sub-agent transcripts: link the parent's Task call to the child session.
            for sid, (row, extra) in sessions.items():
                key = extra.get("prompt_key")
                if not row["parent_id"] or not key or not sid.startswith("cursor:"):
                    continue
                parent = sid.rsplit(":", 1)[0]  # the parse-time parent, before re-parenting
                pextra = sessions.get(parent, (None, {}))[1]
                nid = (pextra.get("task_calls") or {}).get(key)
                if not nid:
                    continue
                uid = f"{parent}#{nid}"
                conn.execute("UPDATE messages SET link_session=? WHERE uid=? AND link_session IS NULL", (sid, uid))
                conn.execute("INSERT OR IGNORE INTO links(src, dst, kind, message_uid) VALUES (?,?,'subagent',?)",
                             (parent, sid, uid))
            # T3 Code keeps its own child thread for each Cursor sub-agent it saw; that copy wins.
            t3_children: dict[str, dict[str, str]] = {}
            for sid, (row, extra) in sessions.items():
                key = extra.get("prompt_key")
                if not row["parent_id"] or not key or not sid.startswith("cursor:"):
                    continue
                link = conn.execute(
                    "SELECT src FROM links WHERE dst=? AND kind='mirror' AND src LIKE 't3:%'",
                    (sid.rsplit(":", 1)[0],),
                ).fetchone()
                if not link:
                    continue
                t3_parent = link[0]
                if t3_parent not in t3_children:
                    t3_children[t3_parent] = {
                        _key(re.sub(r"^\*\*[^\n]*\*\*\n\n", "", r[0] or "")): r[1]
                        for r in conn.execute(
                            "SELECT text, link_session FROM messages WHERE session_id=? AND +kind='agent' "
                            "AND direction='out' AND link_session LIKE 't3:%'", (t3_parent,))
                    }
                child = t3_children[t3_parent].get(key)
                if child:
                    conn.execute("UPDATE sessions SET hidden=1 WHERE id=? AND hidden=0", (sid,))
                    conn.execute("INSERT OR IGNORE INTO links(src, dst, kind) VALUES (?,?, 'mirror')", (child, sid))
            # Children of a hidden mirror hang under the session it mirrors.
            conn.execute(
                """UPDATE sessions SET parent_id = (
                       SELECT l.src FROM links l WHERE l.dst = sessions.parent_id AND l.kind='mirror' LIMIT 1)
                   WHERE source=? AND hidden=0 AND parent_id IN (
                       SELECT s.id FROM sessions s JOIN links l ON l.dst = s.id AND l.kind='mirror'
                       WHERE s.hidden=1)""",
                (SRC,),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise


# -- record shaping ---------------------------------------------------------------------------
def _merge_result(old, new):
    if not isinstance(old, dict) or not isinstance(new, dict):
        return new
    merged = {**old, **new}
    if isinstance(old.get("value"), dict) and isinstance(new.get("value"), dict):
        merged["value"] = {**old["value"], **new["value"]}
    return merged


def _tool_fields(data: dict) -> dict:
    fields = ("status", "error", "isError", "is_error", "exitCode", "exit_code", "stdout", "stderr")
    out = {k: data[k] for k in fields if data.get(k) not in (None, "")}
    if code := tool_exit_code(data):
        out["exit_code"] = code
    return out


def _compact_bubble(b: dict) -> dict:
    tf = b.get("toolFormerData") or None
    tool = None
    if isinstance(tf, dict) and tf.get("name"):
        tool = {k: tf.get(k) for k in ("name", "toolCallId", "params", "rawArgs", "result")
                if tf.get(k) not in (None, "")}
        tool.update(_tool_fields(tf))
    thinking = b.get("thinking")
    rec = {
        "rec": "bubble", "bubbleId": b.get("bubbleId"), "type": b.get("type"), "createdAt": b.get("createdAt"),
        "text": b.get("text") or None, "thinking": (thinking or {}).get("text") if isinstance(thinking, dict) else None,
        "thinkingDurationMs": b.get("thinkingDurationMs"), "tool": tool,
        "model": (b.get("modelInfo") or {}).get("modelName"), "capabilityType": b.get("capabilityType"),
        "requestId": b.get("requestId"), "turnDurationMs": b.get("turnDurationMs"),
        "isSimulatedMsg": b.get("isSimulatedMsg"), "simulatedMsgReason": b.get("simulatedMsgReason"),
        "isSteer": b.get("isSteer"),
    }
    if not rec["text"] and b.get("richText") and b.get("type") == 1:
        rec["richText"] = _prosemirror_text(b["richText"])
    return {k: v for k, v in rec.items() if v not in (None, "", False)}


def _prosemirror_text(rich) -> str:
    doc = _j(rich) if isinstance(rich, str) else rich
    out: list[str] = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "text":
                out.append(node.get("text") or "")
            for child in node.get("content") or []:
                walk(child)
            if node.get("type") == "paragraph":
                out.append("\n")

    walk(doc)
    return "".join(out).strip()


def _compact_cli_content(content):
    if not isinstance(content, list):
        return content
    out = []
    for part in content:
        if not isinstance(part, dict):
            out.append(part)
            continue
        p = {k: v for k, v in part.items() if k not in ("providerOptions", "experimental_content", "signature")}
        out.append(p)
    return out


def _tool_outcome(item: dict) -> tuple[str, bool]:
    """Cursor can carry the status alongside the result or inside its envelope."""
    res = tool_result_envelope(item.get("result"))
    value = res.get("value") if isinstance(res, dict) else None
    status = tool_failure_status(res, value, item)
    text = _result_text(item.get("result"))
    streams = diagnostic_channels({key: item.get(key) for key in ("stdout", "stderr")})
    if streams and streams != text:
        text = "\n".join(filter(None, (text, streams)))
    if item.get("error"):
        text = f"[error] {json_text(item['error'])}\n{text}".rstrip()
    text = tool_status_text(text, status)
    if code := tool_exit_code(item, res, value):
        return f"[exit {code}]\n{text}".rstrip(), True
    return text, status is not None


def _result_text(res) -> str:
    if res is None:
        return ""
    if isinstance(res, str):
        parsed = _j(res) if res[:1] in "{[" else None
        if isinstance(parsed, dict) and "references" in parsed:
            return to_text([r.get("chunk") or r.get("title") for r in parsed["references"] if isinstance(r, dict)])
        return res
    if isinstance(res, dict):
        return diagnostic_channels(res) or json_text(res.get("value", res))
    return json_text(res)


def _task_result(res) -> str:
    """The sub-agent's final answer from an SDK task result (which embeds the whole run)."""
    res = tool_result_envelope(res)
    val = res.get("value") if isinstance(res, dict) else None
    steps = val.get("conversationSteps") if isinstance(val, dict) else None
    if isinstance(steps, list):
        for step in reversed(steps):
            msg = step.get("assistantMessage") if isinstance(step, dict) else None
            if isinstance(msg, dict) and (msg.get("text") or "").strip():
                return msg["text"]
    return _result_text(res)


def _pick_prompt(prompts, used_rowid: int, started: float | None):
    """Pick the user prompt that started a run: the newest unused one sent before it began."""
    cands = [p for p in prompts if p[0] > used_rowid]
    if not cands:
        return None, used_rowid
    chosen = cands[0]
    if started is not None:
        before = [p for p in cands if p[1] is not None and p[1] <= started + 90]
        if before:
            chosen = before[-1]
    return chosen[2], chosen[0]


