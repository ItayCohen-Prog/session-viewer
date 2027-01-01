"""T3 Code: threads, turn items and delegation graph from ~/.t3/userdata/statev2.sqlite.

T3 records who wrote each message (the human, another agent over MCP, or T3 itself),
keeps plaintext reasoning for every provider, and links parent and child threads. The
provider's own transcript of the same conversation (Claude, Codex or Cursor) is marked
as a hidden mirror of the T3 thread so nothing is counted twice.

Export format: one append-only JSONL file per thread under ``t3/threads/``. Records
carry a ``rec`` type and are applied last-writer-wins by id when parsed.

Older installs only have the v1 database (``state.sqlite``: projection_threads,
projection_thread_messages, projection_thread_activities). Imported hosts with such a
database are exported from those tables as ``legacy_*`` records, the same shape v2 uses
for threads it imported from v1.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from bisect import bisect_left, bisect_right
from pathlib import Path

import orjson

from ..model import (Msg, diagnostic_channels, json_text, parse_ts, provider_for_model, to_text,
                     tool_exit_code, tool_failure_status, tool_result_envelope, tool_status_text)
from .base import ExportContext, HostImport, ParseJob, Source, home

SRC = "t3"
DB = home(".t3", "userdata", "statev2.sqlite")
FINAL = ("completed", "failed", "cancelled", "interrupted", "declined", "rolled_back", "skipped")
SKIP_EVENTS = ("node.updated", "thread.visited", "thread.pull-request-synced")

INSTANCE_LABELS = {"claudeAgent": "Claude", "codex": "Codex", "cursor": "Cursor", "grok": "Grok",
                   "opencode": "OpenCode", "pi": "Pi", "antigravity": "Antigravity"}
NATIVE_PREFIX = {"claudeAgent": "claude", "codex": "codex", "cursor": "cursor"}
DELEGATION_TOOLS = {"delegate_task": "task", "t3_thread_send": "message", "t3_thread_launch": "message",
                    "create_threads": "threads", "schedule_task": "prompt"}
AGENT_TOOLS = {"Agent", "Task"}
LEGACY_ACTIVITIES = ("tool.completed", "task.completed", "user-input.requested", "user-input.resolved",
                     "context-compaction", "runtime.error")


def _is_codex_commentary(job, ip: dict) -> bool:
    """T3 does not keep Codex's message phase; the Codex transcript of the same item does.
    Codex rollouts sort before T3 exports in an index pass, so it is usually there already."""
    ref = ip.get("nativeItemRef") or {}
    conn = getattr(job.indexer, "conn", None)  # absent when one record is re-read for its full text
    if ref.get("driver") != "codex" or not ref.get("nativeId") or conn is None:
        return False
    row = conn.execute(
        "SELECT 1 FROM messages WHERE nkey=? AND kind='output' AND tool='commentary' LIMIT 1",
        (f"codex:{ref['nativeId']}",)).fetchone()
    return row is not None


def _prompt_keys(conn, sid: str) -> set[str]:
    from .claude import prompt_key

    return {prompt_key(t) for (t,) in conn.execute(
        "SELECT text FROM messages WHERE session_id=? AND +kind IN ('user','agent')", (sid,))}


def _covered(conn, sid: str, have: set[str], if_empty: bool) -> bool:
    """Whether at least 80% of a session's prompts are among ``have`` (a shared start of 12+
    characters counts: pasted text is expanded in one copy and not the other)."""
    from .claude import prompt_key

    keys = [prompt_key(t) for (t,) in conn.execute(
        "SELECT text FROM messages WHERE session_id=? AND inherited=0 AND "
        "(kind='user' OR (kind='agent' AND direction='in'))", (sid,))]
    if not keys:
        return if_empty
    hit = sum(1 for k in keys if k in have or (len(k) >= 12 and any(
        len(h) >= 12 and (k.startswith(h) or h.startswith(k)) for h in have)))
    return hit >= 0.8 * len(keys)


def _richness(conn, sid: str) -> int:
    """How much conversation a session holds: prompts, answers and agent messages."""
    row = conn.execute("SELECT counts FROM sessions WHERE id=?", (sid,)).fetchone()
    if not row or not row[0]:
        return 0
    c = orjson.loads(row[0])
    return int(c.get("user", 0)) + int(c.get("output", 0)) + int(c.get("agent", 0))


def _file_for(thread_id: str, prefix: str = SRC) -> str:
    h = hashlib.sha1(thread_id.encode()).hexdigest()[:16]
    tail = re.sub(r"[^A-Za-z0-9_-]+", "-", thread_id)[-40:].strip("-")
    return f"{prefix}/threads/{tail}-{h}.jsonl"


def _j(text):
    if text is None:
        return None
    try:
        return orjson.loads(text)
    except (orjson.JSONDecodeError, TypeError):
        return text


def _record_time(row, runs):
    payload = row.get("p") or {}
    run = runs.get(row.get("run_id"), {})
    ts = parse_ts(row.get("created_at") or payload.get("createdAt") or payload.get("completedAt")
                  or row.get("updated_at"))
    # Edits can arrive well after the original answer.
    end = parse_ts(run.get("completed_at"))
    if end is not None and ts is not None:
        ts = min(end, ts)
    return ts


def _associate_runs(rows, runs):
    """Recover missing projection links only for unambiguous run times.

    Run intervals may overlap. Sweep their endpoints once, using an exact
    role boundary to break ties when two adjacent runs share a timestamp.
    """
    events = []
    for row in rows:
        if not row.get("run_id"):
            ts = _record_time(row, runs)
            if ts is not None:
                events.append((ts, 1, row))
    if not events:
        return
    boundaries = {}
    for rid, run in runs.items():
        start, end = parse_ts(run.get("requested_at")), parse_ts(run.get("completed_at"))
        if start is not None and end is not None and start <= end:
            events.extend(((start, 0, rid), (end, 2, rid)))
        for role, ts in (("user", start), ("assistant", end)):
            if ts is not None:
                key = (role, ts)
                boundaries[key] = rid if key not in boundaries else None

    active = set()
    for ts, kind, value in sorted(events, key=lambda e: e[:2]):
        if kind == 0:
            active.add(value)
        elif kind == 2:
            active.discard(value)
        else:
            role = value.get("role") or (value.get("type") or "").removesuffix("_message")
            rid = boundaries.get((role, ts))
            if rid is None and len(active) == 1:
                rid = next(iter(active))
            if rid:
                value["run_id"] = rid


def _merge_projections(items, messages):
    """Combine duplicate message projections before filtering and clock inference.

    Keep the item ordinal and native ID. Prefer the explicit run on either
    projection over the item's edit time, and keep sender metadata from both.
    """
    for item in items:
        if item.get("type") not in ("user_message", "assistant_message"):
            continue
        payload = item.get("p") or {}
        message = messages.pop(payload.get("messageId"), None)
        if message is None:
            continue
        if not item.get("run_id"):
            item["run_id"] = message.get("run_id")
        item["created_at"] = message.get("created_at")
        original = message.get("p") or {}
        item["p"] = {**original, **{k: v for k, v in payload.items() if v is not None}}
        if not (payload.get("text") or "").strip() and original.get("text"):
            item["p"]["text"] = original["text"]
            item["_ref"] = message["_ref"]
            item["id"] = message["id"]


def _timeline(items, messages, runs):
    """Insert message-only rows in the turn stream without reordering ordinal items.

    The projections are exported separately. An item's update can arrive hours after
    its creation, so a global sort on updated_at can move a tool past the next turn.
    """
    items.sort(key=lambda x: x.get("ordinal") or 0)
    if not messages:
        yield from items
        return

    linked = [m for m in messages if m.get("run_id")]
    unlinked = [m for m in messages if not m.get("run_id")]

    # An unlinked message must be inserted against the complete linked
    # timeline, including answers that exist only in the message projection.
    stream = _insert_messages(items, linked, runs)
    if unlinked:
        stream = _insert_messages(list(stream), unlinked, runs)
    yield from stream


def _insert_messages(items, missing, runs):
    if not missing:
        yield from items
        return
    anchors = {None: []}
    prompts = {}
    for i, it in enumerate(items):
        rid = it.get("run_id")
        ts = _record_time(it, runs)
        anchors[None].append((ts, i))
        if rid:
            anchors.setdefault(rid, []).append((ts, i))
            if it.get("type") == "user_message" or it.get("role") == "user":
                prompts.setdefault(rid, i)

    # Ordinal is authoritative. Cap late updates at the next item's time,
    # so an edit cannot drag every subsequent timestamp forward.
    for sequence in anchors.values():
        ceiling = float("inf")
        for j in range(len(sequence) - 1, -1, -1):
            ts, i = sequence[j]
            if ts is not None:
                ceiling = min(ts, ceiling)
            sequence[j] = (ceiling, i)

    slots = {}
    # A whole run can be present only in the messages projection. Give it a
    # slot between its neighboring runs, independent of their edit timestamps.
    ordered = sorted(runs, key=lambda rid: runs[rid].get("ordinal") or 0)
    run_order = {rid: i for i, rid in enumerate(ordered)}
    before = len(items)
    message_only = {}
    for rid in reversed(ordered):
        if rid in anchors:
            before = anchors[rid][0][1]
        else:
            message_only[rid] = before
    for m in missing:
        rid = m.get("run_id")
        assistant = m.get("role") == "assistant"
        run = runs.get(rid) or {}
        ts = _record_time(m, runs)
        if ts is None:
            ts = parse_ts(run.get("completed_at" if assistant else "requested_at"))
        seq = anchors.get(rid, anchors[None])
        if rid in message_only:
            pos = message_only[rid]
        elif not seq:
            pos = 0
        elif ts is None or seq[0][0] == float("inf"):
            pos = seq[-1][1] + 1 if assistant else seq[0][1]
        else:
            # An answer follows items with the same timestamp. A prompt precedes them.
            j = bisect_right(seq, (ts, len(items))) if assistant else bisect_left(seq, (ts, -1))
            pos = seq[j][1] if j < len(seq) else seq[-1][1] + 1
        if assistant and rid in prompts:
            pos = max(pos, prompts[rid] + 1)
        slots.setdefault(pos, []).append((run_order.get(rid, -1), ts or 0, assistant, m))

    for i in range(len(items) + 1):
        if i in slots:
            for _, _, _, m in sorted(slots[i], key=lambda row: row[:3]):
                yield m
        if i < len(items):
            yield items[i]


def _stopped(row):
    status = str(row.get("status") or "").lower()
    return status if status in {"failed", "error", "cancelled", "canceled", "interrupted",
                                "declined", "aborted", "expired", "timed_out"} else None


def _by_run(timeline, runs):
    """Keep a run's prompts, parallel tools and response in one indexed turn.

    The normalized index has sequential turn boundaries. T3 item ordinals
    describe arrival order, so an older run can still emit results after a
    second run starts. Within each run we retain the original item order.
    """
    rows_by_run = {}
    order = []
    for row in timeline:
        rid = row.get("run_id")
        if not rid:
            order.append((None, row))
        elif rid not in rows_by_run:
            order.append((rid, None))
            rows_by_run[rid] = [row]
        else:
            rows_by_run[rid].append(row)
    # A provider can stop before any items are finalized. Keep its position
    # among the other runs, even when there is no prompt to replay.
    for rid, run in runs.items():
        if rid not in rows_by_run and _stopped(run):
            rows_by_run[rid] = [{"rec": "empty_run", "run_id": rid}]
            order.append((rid, None))
    # The runs projection is exported in ordinal order. Keep unknown runs
    # and messages outside a run in their original positions.
    known = iter(sorted((rid for rid in runs if rid in rows_by_run),
                        key=lambda rid: runs[rid].get("ordinal") or 0))
    for rid, other in order:
        if rid is None:
            yield other
        else:
            yield from rows_by_run[next(known) if rid in runs else rid]


def _with_run_status(timeline, runs):
    """Attach an otherwise silent failure to this run, before the next prompt."""
    rows = list(timeline)
    last, failed, explicit = {}, {}, set()
    for row in rows:
        rid = row.get("run_id")
        if rid:
            last[rid] = row
            if row.get("type") in ("run_interrupt_request", "run_interrupt_result"):
                explicit.add(rid)
            if row.get("type") == "assistant_message" and _stopped(row):
                failed[rid] = _stopped(row)
    for row in rows:
        if row.get("rec") == "empty_run":
            rid = row["run_id"]
            run = runs[rid]
            yield {"rec": "run_status", "run_id": rid, "id": f"run-status:{rid}", "empty": True,
                   "status": _stopped(run), "ts": parse_ts(run.get("completed_at"))}
            continue
        yield row
        rid = row.get("run_id")
        if rid:
            if rid in explicit or last[rid] is not row:
                continue
            run = runs.get(rid, {})
            status = _stopped(run) or failed.get(rid)
        else:
            run = {}
            status = _stopped(row) if row.get("type") == "assistant_message" else None
        if status:
            yield {"rec": "run_status", "run_id": rid, "id": f"run-status:{rid or row['id']}",
                   "status": status, "ts": parse_ts(run.get("completed_at") or row.get("updated_at"))}


class T3Source(Source):
    name = SRC
    label = "T3 Code"
    parser_version = 27
    incremental = False

    def watch_paths(self):
        return []  # T3 writes constantly; the collector polls it instead.

    # -- export ------------------------------------------------------------------------
    def export(self, ctx: ExportContext) -> list[str]:
        if not DB.exists():
            return []
        try:
            con = sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
            con.execute("PRAGMA query_only=ON")
        except sqlite3.Error:
            return []
        try:
            return self._export(con, ctx)
        finally:
            con.close()

    def _export(self, con: sqlite3.Connection, ctx: ExportContext, prefix: str = SRC,
                key=lambda k: k, db: Path | None = None) -> list[str]:
        db = db or DB
        con.row_factory = sqlite3.Row
        max_seq = con.execute("SELECT max(sequence) FROM orchestration_events").fetchone()[0] or 0
        cursor = ctx.get_cursor(SRC, key("seq"))
        if cursor is not None and int(cursor) >= max_seq and not ctx.full:
            return []
        # T3 thins out its event log after a day or two, so after some missed runs the events
        # alone could overlook a thread: its own time of last change is checked as well.
        seen_until = ctx.get_cursor(SRC, key("updated_at"))
        newest = con.execute("SELECT max(updated_at) FROM orchestration_v2_projection_threads").fetchone()[0]
        if cursor is None or seen_until is None or ctx.full:
            threads = [r[0] for r in con.execute("SELECT thread_id FROM orchestration_v2_projection_threads")]
        else:
            threads = [
                r[0]
                for r in con.execute(
                    f"""SELECT stream_id FROM orchestration_events
                        WHERE application_event_version=2 AND sequence > ? AND aggregate_kind='thread'
                          AND event_type NOT IN ({','.join('?' * len(SKIP_EVENTS))})
                        UNION SELECT thread_id FROM orchestration_v2_projection_threads WHERE updated_at >= ?""",
                    (int(cursor), *SKIP_EVENTS, seen_until),
                )
            ]
        changed = []
        for tid in threads:
            try:
                if self._export_thread(con, ctx, tid, prefix, key, db):
                    changed.append(_file_for(tid, prefix))
            except sqlite3.Error:
                continue
        ctx.set_cursor(SRC, key("seq"), str(max_seq))
        if newest is not None:
            ctx.set_cursor(SRC, key("updated_at"), newest)
        return changed

    def _export_thread(self, con, ctx, tid: str, prefix: str = SRC, key=lambda k: k, db: Path | None = None) -> bool:
        db = db or DB
        ckey = key(f"thr:{tid}")
        state = _j(ctx.get_cursor(SRC, ckey)) or {}
        out: list[bytes] = []
        rel = _file_for(tid, prefix)

        t = con.execute(
            """SELECT t.*, p.title AS project_title, p.workspace_root
               FROM orchestration_v2_projection_threads t
               LEFT JOIN projection_projects p USING(project_id) WHERE t.thread_id=?""",
            (tid,),
        ).fetchone()
        if t is None:
            return False
        thread = dict(t)
        thread["payload"] = _j(thread.pop("payload_json"))
        natives = [
            {"driver": r["driver"] or r["provider"], "payload": _j(r["payload_json"])}
            for r in con.execute(
                "SELECT driver, provider, payload_json FROM orchestration_v2_projection_provider_threads WHERE thread_id=?",
                (tid,),
            )
        ]
        thread["natives"] = [
            {"driver": n["driver"], "nativeId": ((n["payload"] or {}).get("nativeThreadRef") or {}).get("nativeId")}
            for n in natives
        ]
        payload = thread["payload"] or {}
        if not state.get("legacy_done") and payload.get("historyOrigin") == "v1_import":
            out += self._legacy_records(con, tid)
            state["legacy_done"] = True

        th = hashlib.sha1(orjson.dumps(thread, option=orjson.OPT_SORT_KEYS)).hexdigest()
        if th != state.get("th"):
            out.append(orjson.dumps({"rec": "thread", **thread}) + b"\n")
            state["th"] = th

        runs = [dict(r) for r in con.execute(
            "SELECT run_id, ordinal, provider, status, requested_at, completed_at, payload_json "
            "FROM orchestration_v2_projection_runs WHERE thread_id=? ORDER BY ordinal", (tid,))]
        for r in runs:
            r["payload"] = _j(r.pop("payload_json"))
            ms = (r["payload"] or {}).get("modelSelection") or {}
            r["model"] = ms.get("model")
            r["instance"] = ms.get("instanceId") or r["provider"]
            r["options"] = ms.get("options")
            r.pop("payload")
        rh = hashlib.sha1(orjson.dumps(runs)).hexdigest()
        if rh != state.get("rh"):
            out.append(orjson.dumps({"rec": "runs", "runs": runs}) + b"\n")
            state["rh"] = rh

        subs = [dict(r) for r in con.execute(
            "SELECT subagent_id, child_thread_id, origin, provider, status, payload_json "
            "FROM orchestration_v2_projection_subagents WHERE thread_id=?", (tid,))]
        for s in subs:
            p = _j(s.pop("payload_json")) or {}
            s.update({"title": p.get("title"), "model": p.get("model")})
        sh = hashlib.sha1(orjson.dumps(subs)).hexdigest()
        if sh != state.get("sh"):
            out.append(orjson.dumps({"rec": "subagents", "subagents": subs}) + b"\n")
            state["sh"] = sh

        since = state.get("u", "")
        newest = since
        for r in con.execute(
            "SELECT turn_item_id, run_id, ordinal, type, status, updated_at, payload_json "
            "FROM orchestration_v2_projection_turn_items WHERE thread_id=? AND updated_at > ? ORDER BY ordinal",
            (tid, since),
        ):
            if r["status"] not in FINAL or r["type"] == "checkpoint":
                continue
            p = _j(r["payload_json"]) or {}
            if p.get("streaming"):
                continue
            out.append(orjson.dumps({"rec": "item", "id": r["turn_item_id"], "run_id": r["run_id"],
                                     "ordinal": r["ordinal"], "type": r["type"], "status": r["status"],
                                     "updated_at": r["updated_at"], "p": p}) + b"\n")
            newest = max(newest, r["updated_at"])
        for r in con.execute(
            "SELECT message_id, run_id, role, created_at, updated_at, payload_json "
            "FROM orchestration_v2_projection_messages WHERE thread_id=? AND updated_at > ? AND streaming=0",
            (tid, since),
        ):
            p = _j(r["payload_json"]) or {}
            out.append(orjson.dumps({"rec": "message", "id": r["message_id"], "run_id": r["run_id"],
                                     "role": r["role"], "created_at": r["created_at"],
                                     "updated_at": r["updated_at"], "p": p}) + b"\n")
            newest = max(newest, r["updated_at"])
        state["u"] = newest
        if out:
            ctx.archive.write_export(SRC, rel, f"{db}#{tid}", b"".join(out), append=True)
        ctx.set_cursor(SRC, ckey, orjson.dumps(state).decode())
        return bool(out)

    # -- other machines ------------------------------------------------------------------
    def host_import(self, imp: HostImport) -> list[str]:
        changed: list[str] = []
        base = imp.prefix(SRC)
        ctx = imp.ctx()
        dbs = []
        v2 = imp.first(".t3/userdata/statev2.sqlite")
        if v2 is not None:
            dbs.append((v2, base, "v2"))
        else:
            v1 = imp.first(".t3/userdata/state.sqlite")
            if v1 is not None:
                dbs.append((v1, base, "v1"))
        dev = imp.first(".t3/dev/statev2.sqlite") or imp.first(".t3/dev/state.sqlite")
        if dev is not None:
            dbs.append((dev, f"{base}/dev", "v2" if dev.name == "statev2.sqlite" else "v1"))
        for db, prefix, kind in dbs:
            label = prefix[len(base):] or "/"
            stamp = "|".join(str(Path(f"{db}{x}").stat().st_mtime_ns) if Path(f"{db}{x}").exists() else "-"
                             for x in ("", "-wal"))
            skey = imp.key(f"stamp:{label}")
            if ctx.get_cursor(SRC, skey) == stamp and not imp.full:
                continue
            try:
                with imp.sqlite_copy(db) as con:
                    if kind == "v2":
                        changed += self._export(con, ctx, prefix, lambda k, lb=label: imp.key(f"{lb}:{k}"), db)
                    else:
                        changed += self._export_v1(con, ctx, prefix, db)
            except sqlite3.Error:
                continue
            ctx.set_cursor(SRC, skey, stamp)
        return changed

    def _export_v1(self, con, ctx, prefix: str, db: Path) -> list[str]:
        """Threads of a v1-only database, as legacy records (written whole each time)."""
        con.row_factory = sqlite3.Row
        changed = []
        tcols = {r[1] for r in con.execute("PRAGMA table_info(projection_threads)")}
        for t in con.execute(
            """SELECT t.*, p.title AS project_title, p.workspace_root FROM projection_threads t
               LEFT JOIN projection_projects p USING(project_id)"""
        ).fetchall():
            t = dict(t)
            tid = t["thread_id"]
            ms = _j(t.get("model_selection_json")) if "model_selection_json" in tcols else None
            ms = ms if isinstance(ms, dict) else {}
            thread = {
                "rec": "thread", "thread_id": tid, "title": t.get("title"),
                "project_title": t.get("project_title"), "workspace_root": t.get("workspace_root"),
                "created_at": t.get("created_at"), "updated_at": t.get("updated_at"),
                "archived_at": t.get("archived_at"), "deleted_at": t.get("deleted_at"),
                "provider_instance_id": ms.get("instanceId"), "natives": [],
                "payload": {"historyOrigin": "v1", "branch": t.get("branch"), "worktreePath": t.get("worktree_path"),
                            "modelSelection": ms, "runtimeMode": t.get("runtime_mode"),
                            "interactionMode": t.get("interaction_mode")},
            }
            out = [orjson.dumps(thread) + b"\n", *self._legacy_records(con, tid)]
            rel = _file_for(tid, prefix)
            if ctx.archive.write_export(SRC, rel, f"{db}#{tid}", b"".join(out), append=False):
                changed.append(rel)
        return changed

    def _legacy_records(self, con, tid: str) -> list[bytes]:
        out = []
        rt = con.execute("SELECT * FROM provider_session_runtime WHERE thread_id=?", (tid,)).fetchone()
        if rt:
            rt = dict(rt)  # older databases lack some columns
            resume = _j(rt.get("resume_cursor_json")) or {}
            native = resume.get("resume") or resume.get("threadId") if isinstance(resume, dict) else None
            runtime = _j(rt.get("runtime_payload_json")) or {}
            out.append(orjson.dumps({"rec": "legacy_runtime", "provider": rt.get("provider_name"),
                                     "instance": rt.get("provider_instance_id"), "nativeId": native,
                                     "cwd": runtime.get("cwd") if isinstance(runtime, dict) else None}) + b"\n")
        models = {}
        ecols = {r[1] for r in con.execute("PRAGMA table_info(orchestration_events)")}
        version = "application_event_version=1 AND " if "application_event_version" in ecols else ""
        for r in con.execute(
            f"SELECT payload_json FROM orchestration_events WHERE {version}"
            "stream_id=? AND event_type='thread.turn-start-requested'", (tid,)
        ):
            p = _j(r[0]) or {}
            if p.get("messageId"):
                models[p["messageId"]] = (p.get("modelSelection") or {}).get("model")
        for r in con.execute(
            "SELECT message_id, turn_id, role, text, created_at FROM projection_thread_messages "
            "WHERE thread_id=? ORDER BY created_at", (tid,)
        ):
            out.append(orjson.dumps({"rec": "legacy_message", **dict(r), "model": models.get(r["message_id"])}) + b"\n")
        for r in con.execute(
            "SELECT activity_id, turn_id, kind, summary, payload_json, created_at, sequence "
            f"FROM projection_thread_activities WHERE thread_id=? AND kind IN ({','.join('?' * len(LEGACY_ACTIVITIES))}) "
            "ORDER BY created_at, sequence", (tid, *LEGACY_ACTIVITIES)
        ):
            d = dict(r)
            d["payload"] = _j(d.pop("payload_json"))
            out.append(orjson.dumps({"rec": "legacy_activity", **d}) + b"\n")
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='projection_thread_proposed_plans'").fetchone():
            for r in con.execute(
                "SELECT plan_id, turn_id, plan_markdown, created_at FROM projection_thread_proposed_plans "
                "WHERE thread_id=? ORDER BY created_at", (tid,)
            ):
                out.append(orjson.dumps({"rec": "legacy_plan", **dict(r)}) + b"\n")
        return out

    # -- parse ---------------------------------------------------------------------------
    def parse(self, job: ParseJob) -> None:
        thread = None
        runs: dict = {}
        subs: list = []
        items: dict = {}
        messages: dict = {}
        legacy: list = []
        legacy_rt = None
        for offset, length, d in job.json_lines():
            rec = d.get("rec")
            if rec == "thread":
                thread = d
            elif rec == "runs":
                runs = {r["run_id"]: r for r in d.get("runs", [])}
            elif rec == "subagents":
                subs = d.get("subagents", [])
            elif rec == "item":
                d["_ref"] = job.ref(offset, length)
                items[d["id"]] = d
            elif rec == "message":
                d["_ref"] = job.ref(offset, length)
                messages[d["id"]] = d
            elif rec in ("legacy_message", "legacy_activity", "legacy_plan"):
                d["_ref"] = job.ref(offset, length)
                legacy.append(d)
            elif rec == "legacy_runtime":
                legacy_rt = d
        if thread is None:
            return
        tid = thread["thread_id"]
        sid = f"t3:{tid}"
        p = thread.get("payload") or {}
        lineage = p.get("lineage") or {}
        ms = p.get("modelSelection") or {}
        instance = (thread.get("provider_instance_id") or ms.get("instanceId") or thread.get("default_provider")
                    or (legacy_rt or {}).get("instance") or (legacy_rt or {}).get("provider"))
        created_by = p.get("createdBy")
        source_kind = p.get("creationSource")
        parent = lineage.get("parentThreadId")
        relation = None
        if parent:
            relation = "delegated" if source_kind == "mcp" else "subagent"
        natives = [n for n in thread.get("natives", []) if n.get("nativeId")]
        if legacy_rt and legacy_rt.get("nativeId"):
            natives.append({"driver": legacy_rt.get("instance") or legacy_rt.get("provider"),
                            "nativeId": legacy_rt["nativeId"]})
        job.session(
            sid, SRC,
            title=thread.get("title"), title_rank=3,
            project=p.get("worktreePath") or thread.get("workspace_root") or (legacy_rt or {}).get("cwd"),
            project_title=thread.get("project_title"),
            harness=f"T3 Code ({INSTANCE_LABELS.get(instance, instance)})" if instance else "T3 Code",
            origin="human" if created_by == "user" else ("model" if created_by == "agent" else "human"),
            relation=relation,
            parent_id=f"t3:{parent}" if parent else None,
            root_id=f"t3:{lineage['rootThreadId']}" if lineage.get("rootThreadId") else sid,
            git_branch=p.get("branch"),
            started_at=parse_ts(thread.get("created_at")),
            updated_at=parse_ts(thread.get("updated_at")),
            t3_thread_id=tid,
            provider_instance=instance,
            model=ms.get("model"),  # shown only when no turn names its own model
            default_model=ms.get("model"),
            model_options=ms.get("options"),
            native_sessions=[f"{NATIVE_PREFIX.get(n['driver'], n['driver'])}:{n['nativeId']}" for n in natives],
            pull_requests=[pr.get("url") for pr in (p.get("pullRequests") or []) if isinstance(pr, dict)],
            archived=bool(thread.get("archived_at")),
            deleted=bool(thread.get("deleted_at")),
            created_by=created_by, creation_source=source_kind,
        )
        if parent:
            job.link(f"t3:{parent}", sid, relation or "subagent")
        for s in subs:
            if s.get("child_thread_id"):
                job.link(sid, f"t3:{s['child_thread_id']}", "delegated" if s.get("origin") == "app_owned" else "subagent")

        legacy_ids = set()
        # Messages, tool activity and plans are exported table by table; interleave them by time.
        legacy.sort(key=lambda d: (d.get("created_at") or "", d.get("sequence") or 0))
        # The current thread selection can change long after these turns.
        # Keep it as session metadata and use only turn-local labels below.
        model = None
        for d in legacy:
            if d.get("rec") == "legacy_message" and (d.get("role") == "user" or d.get("model")):
                model = d.get("model")
            elif d.get("kind") == "user-input.resolved":
                model = None
            self._legacy_msg(job, sid, d, model)
            if d.get("rec") == "legacy_message":
                legacy_ids.add(d.get("message_id"))
        imported = p.get("historyOrigin") == "v1_import"

        _merge_projections(items.values(), messages)
        stream = [it for it in items.values() if (it.get("p") or {}).get("messageId") not in legacy_ids]
        fallback = [m for m in messages.values() if m["id"] not in legacy_ids]
        _associate_runs(stream + fallback, runs)
        if imported and legacy:
            # The old projected copy has no run IDs. Only discard it after
            # resolving rows belonging to turns started since the migration.
            stream = [it for it in stream if it.get("run_id")]
            fallback = [m for m in fallback if m.get("run_id")]
        timeline = _timeline(stream, fallback, runs)
        previous_run = None
        pending_request = False
        for m in _with_run_status(_by_run(timeline, runs), runs):
            mp = m.get("p") or {}
            rid = m.get("run_id")
            run = runs.get(rid) or {}
            request = ((m.get("type") == "user_message" or m.get("role") == "user")
                       and (mp.get("text") or "").strip()
                       and not (mp.get("createdBy") == "agent" and
                                (mp.get("delegatedCompletion") or mp.get("notification"))))
            if rid and rid != previous_run:
                # A partial export may contain tool activity without its prompt.
                # Do not let it inherit a previous run's prompt or final answer.
                if not request and not pending_request and not m.get("empty"):
                    job.message(sid, Msg("event", "Run started without a recorded request",
                                         f"run-boundary:{rid}", tool="missing_prompt",
                                         ts=parse_ts(run.get("requested_at"))))
                previous_run = rid
                pending_request = False
            elif not rid and request:
                pending_request = True
            elif m.get("role") == "assistant" or m.get("type") == "assistant_message":
                pending_request = False
            model = run.get("model")
            if m["rec"] == "run_status":
                job.message(sid, Msg("event", f"Run {m['status']}", m["id"], ts=m["ts"],
                                     tool="missing_prompt" if m.get("empty") else "run_status", model=model))
                continue
            if m["rec"] == "item":
                self._item(job, sid, m, mp, model, run)
                continue
            ts = parse_ts(m.get("created_at"))
            text = mp.get("text") or ""
            if not text.strip():
                continue
            base = dict(ts=ts, raw_ref=m["_ref"])
            if m.get("role") == "assistant":
                job.message(sid, Msg("output", text, m["id"], author_kind="model", author=model, model=model,
                                     final=False if _stopped(run) else None, **base))
            else:
                self._user_like(job, sid, m["id"], text, mp, base)

    def _user_like(self, job, sid, nid, text, mp, base) -> None:
        created_by = mp.get("createdBy")
        src = mp.get("creationSource")
        sender = mp.get("senderThreadId")
        if created_by == "agent":
            if mp.get("delegatedCompletion") or (mp.get("notification") or {}):
                job.message(sid, Msg("agent", text, nid, author_kind="program", author="T3 Code",
                                     direction="reply", **base))
            else:
                job.message(sid, Msg("agent", text, nid, author_kind="model", author=None, direction="in",
                                     link_session=f"t3:{sender}" if sender else None,
                                     tool=src, **base))
        else:
            job.message(sid, Msg("user", text, nid, author_kind="human", author="human",
                                 tool=src if src in ("mobile",) else None, **base))

    def _item(self, job, sid, it, ip, model, run) -> None:
        typ = it.get("type")
        status = it.get("status")
        failure = tool_status_text("", status)
        nid = it["id"]
        ts = parse_ts(ip.get("completedAt") or ip.get("createdAt") or it.get("created_at") or it.get("updated_at"))
        base = dict(ts=ts, raw_ref=it["_ref"])
        mk = dict(author_kind="model", author=model, model=model)
        if typ == "user_message":
            text = ip.get("text") or ""
            if text.strip():
                self._user_like(job, sid, nid, text, ip, base)
        elif typ == "assistant_message":
            text = ip.get("text") or ""
            if text.strip():
                commentary = _is_codex_commentary(job, ip)
                job.message(sid, Msg("output", text, nid, **mk, **base,
                                     final=False if commentary or _stopped(it) or _stopped(run) else None,
                                     tool="commentary" if commentary else None))
        elif typ == "reasoning":
            text = ip.get("text") or ""
            if text.strip():
                job.message(sid, Msg("thinking", text, nid, **mk, **base))
        elif typ == "command_execution":
            job.message(sid, Msg("tool_call", ip.get("input") or "", nid, tool="shell", **mk, **base))
            out = ip.get("output")
            code = tool_exit_code(ip, out)
            status = tool_failure_status(out, ip, it)
            text = diagnostic_channels(out) or to_text(out)
            for key in ("stdout", "stderr"):
                extra = to_text(ip.get(key))
                if extra and extra not in text:
                    text = "\n".join(filter(None, (text, extra)))
            if text or code or status:
                if code:
                    text = f"[exit {code}]" + (f"\n{text}" if text else "")
                job.message(sid, Msg("tool_result", tool_status_text(text, status), f"{nid}:out",
                                     author_kind="tool", tool="shell", **base))
        elif typ == "dynamic_tool":
            name = ip.get("toolName") or "tool"
            short = name.split("__")[-1].split(".")[-1]
            inp = ip.get("input")
            # delegate_task also produces a `subagent` item with the prompt, result and child
            # link; that item is the agent message, this call is only the tool invocation.
            if short in DELEGATION_TOOLS and short != "delegate_task" and isinstance(inp, dict):
                body = inp.get(DELEGATION_TOOLS[short])
                body = body if isinstance(body, str) else json_text(body)
                target = inp.get("target") or inp.get("threadId")
                if isinstance(target, dict):
                    target = target.get("model") or target.get("providerInstanceId")
                if inp.get("title"):
                    body = f"**{inp['title']}**\n\n{body}"
                job.message(sid, Msg("agent", body, nid, direction="out", recipient=str(target or "T3 Code"),
                                     tool=short, **mk, **base))
            else:
                job.message(sid, Msg("tool_call", json_text(inp), nid, tool=name, **mk, **base))
            out = ip.get("output")
            if name.startswith(("mcp:", "mcp__", "mcp.")):
                out = tool_result_envelope(out)
            code = tool_exit_code(ip, out)
            status = tool_failure_status(out, ip, it)
            if out is not None or status or code:
                text = diagnostic_channels(ip.get("output")) or to_text(ip.get("output"))
                if code:
                    text = f"[exit {code}]\n{text}".rstrip()
                job.message(sid, Msg("tool_result", tool_status_text(text, status), f"{nid}:out",
                                     author_kind="tool", tool=name, **base))
        elif typ == "subagent":
            child = f"t3:{ip['childThreadId']}" if ip.get("childThreadId") else None
            title = ip.get("title")
            prompt = ip.get("prompt") or ""
            job.message(sid, Msg("agent", (f"**{title}**\n\n" if title else "") + prompt, nid, direction="out",
                                 recipient=ip.get("driver") or "sub-agent", link_session=child, tool="subagent",
                                 **mk, **base))
            out = tool_result_envelope(ip.get("result"))
            result = diagnostic_channels(ip.get("result")) or to_text(ip.get("result"))
            if code := tool_exit_code(out, ip, it):
                result = f"[exit {code}]\n{result}".rstrip()
            status = tool_failure_status(out, ip, it)
            if status:
                job.message(sid, Msg("tool_result", tool_status_text(result, status), f"{nid}:result",
                                     author_kind="tool", tool="subagent", link_session=child, **base))
            elif result:
                job.message(sid, Msg("agent", result, f"{nid}:result", author_kind="model", author=None,
                                     direction="reply", link_session=child, tool="subagent", **base))
        elif typ == "file_change":
            job.message(sid, Msg("tool_call", f"{ip.get('fileName', '')}\n\n{ip.get('diffStr', '')}", nid,
                                 tool="file_change", **mk, **base))
            if failure:
                job.message(sid, Msg("tool_result", failure, f"{nid}:out", author_kind="tool", tool="file_change", **base))
        elif typ == "file_search":
            job.message(sid, Msg("tool_call", ip.get("pattern") or ip.get("title") or "", nid,
                                 tool="file_search", **mk, **base))
            res = ip.get("results")
            if res or failure:
                text = "\n".join(r.get("fileName", "") for r in res or [] if isinstance(r, dict))
                job.message(sid, Msg("tool_result", tool_status_text(text, status),
                                     f"{nid}:out", author_kind="tool", tool="file_search", **base))
        elif typ == "web_search":
            job.message(sid, Msg("tool_call", "\n".join(ip.get("patterns") or []) or ip.get("title") or "",
                                 nid, tool="web_search", **mk, **base))
            res = ip.get("results")
            if res or failure:
                job.message(sid, Msg("tool_result", tool_status_text(json_text(res) if res else "", status), f"{nid}:out", author_kind="tool",
                                     tool="web_search", **base))
        elif typ == "notification":
            text = ip.get("summary") or json_text(ip.get("source"))
            src = ip.get("source") or {}
            child = f"t3:{src['childThreadId']}" if src.get("childThreadId") else None
            job.message(sid, Msg("agent", text, nid, author_kind="program", author="T3 Code", direction="reply",
                                 link_session=child, **base))
        elif typ == "user_input_request":
            qs = ip.get("questions") or []
            text = "\n".join(f"- {q.get('question') or q.get('id')}" for q in qs if isinstance(q, dict))
            job.message(sid, Msg("event", f"Asked the user:\n{text}", nid, **mk, **base))
            ans = ip.get("questionAnswer") or ip.get("answers")
            if ans:
                job.message(sid, Msg("user", to_text(ans) if not isinstance(ans, dict) else json_text(ans),
                                     f"{nid}:answer", author_kind="human", author="human", **base))
        elif typ == "approval_request":
            job.message(sid, Msg("event", f"Approval requested ({ip.get('requestKind')}): {ip.get('prompt', '')}",
                                 nid, **base))
        elif typ == "todo_list":
            steps = ip.get("steps") or []
            text = "\n".join(f"[{'x' if s.get('status') == 'completed' else ' '}] {s.get('text')}" for s in steps)
            job.message(sid, Msg("event", f"Plan:\n{text}", nid, **mk, **base))
        elif typ in ("compaction", "error", "run_interrupt_request", "run_interrupt_result"):
            text = ip.get("title") or typ
            failure = ip.get("failure") or {}
            if failure.get("message"):
                text += f": {failure['message']}"
            job.message(sid, Msg("event", text, nid, tool=typ, model=model, **base))

    def _legacy_msg(self, job, sid, d, default_model) -> None:
        ts = parse_ts(d.get("created_at"))
        base = dict(ts=ts, raw_ref=d["_ref"])
        if d["rec"] == "legacy_message":
            role = d.get("role")
            text = d.get("text") or ""
            if not text.strip():
                return
            model = d.get("model") or default_model
            nid = f"v1:{d['message_id']}"
            if role == "user":
                job.message(sid, Msg("user", text, nid, author_kind="human", author="human", **base))
            elif role == "reasoning":
                job.message(sid, Msg("thinking", text, nid, author_kind="model", author=model, model=model, **base))
            else:
                job.message(sid, Msg("output", text, nid, author_kind="model", author=model, model=model, **base))
            return
        if d["rec"] == "legacy_plan":
            if (d.get("plan_markdown") or "").strip():
                job.message(sid, Msg("event", f"Plan:\n{d['plan_markdown']}", f"v1:{d['plan_id']}",
                                     author_kind="model", author=default_model, model=default_model, **base))
            return
        kind = d.get("kind")
        p = d.get("payload") or {}
        nid = f"v1:{d['activity_id']}"
        mk = dict(author_kind="model", author=default_model, model=default_model)
        if kind == "tool.completed":
            self._legacy_tool(job, sid, nid, d, p, mk, base)
        elif kind == "task.completed":
            summary = p.get("summary") or d.get("summary") or kind
            if tool_status_text("", p.get("status")):
                job.message(sid, Msg("tool_result", tool_status_text(summary, p["status"]), nid,
                                     author_kind="tool", tool="task", **base))
            elif p.get("title") and summary.strip() != (p.get("title") or "").strip():
                # A sub-agent (Claude Task/Agent) handing back its result; the record names
                # the model it ran on.
                sub_model = p.get("model")
                job.message(sid, Msg("agent", summary, nid, author_kind="model", author=sub_model or "sub-agent",
                                     model=sub_model, direction="reply", tool="task", **base))
            else:
                job.message(sid, Msg("event", f"Task completed: {summary}", nid, **base))
        elif kind in ("context-compaction", "runtime.error"):
            job.message(sid, Msg("event", d.get("summary") or kind, nid, tool=kind, **base))
        elif kind == "user-input.requested":
            job.message(sid, Msg("event", f"Asked the user: {d.get('summary')}", nid, **base))
        elif kind == "user-input.resolved":
            job.message(sid, Msg("user", d.get("summary") or json_text(p), nid, author_kind="human",
                                 author="human", **base))

    @staticmethod
    def _legacy_tool(job, sid, nid, d, p, mk, base) -> None:
        data = p.get("data") or {}
        item = data.get("item") if isinstance(data.get("item"), dict) else {}
        it = p.get("itemType")
        name = data.get("toolName") or it or "tool"
        inp = data.get("input")
        # v1 generic tools store literal command output in data.result. Only
        # a typed MCP or delegation record can carry a serialized envelope.
        result = data.get("result")
        outcome = tool_result_envelope(result) if name in AGENT_TOOLS or it == "mcp_tool_call" else result
        status = tool_failure_status(p, data, item, outcome, tool_result_envelope(item.get("result")))
        if inp is None and item:
            # Codex items carry their own input and output.
            if it == "command_execution":
                name, inp, result = "shell", item.get("command"), item.get("aggregatedOutput")
                if item.get("exitCode") not in (None, 0):
                    result = f"[exit {item.get('exitCode')}]\n{result or ''}"
            elif it == "file_change":
                name = "file_change"
                inp = "\n\n".join(f"{c.get('path')}\n{c.get('diff') or ''}" for c in item.get("changes") or []
                                   if isinstance(c, dict))
            elif it == "mcp_tool_call":
                name = f"mcp:{item.get('server')}.{item.get('tool')}"
                inp, result = item.get("arguments"), item.get("result") or item.get("error")
            elif it == "web_search":
                name = "web_search"
                inp = item.get("query") or json_text(item.get("action"))
            elif it == "image_view":
                name, inp = "image_view", item.get("path")
            elif it == "collab_agent_tool_call":
                tool = item.get("tool") or "agent"
                if item.get("prompt"):
                    job.message(sid, Msg("agent", item["prompt"], nid, direction="out", tool=tool,
                                         recipient=", ".join(item.get("receiverThreadIds") or []) or "sub-agent",
                                         **mk, **base))
                    if status:
                        text = diagnostic_channels(item.get("result")) or to_text(item.get("error") or item.get("result"))
                        job.message(sid, Msg("tool_result", tool_status_text(text, status), f"{nid}:out",
                                             author_kind="tool", tool=tool, **base))
                    return
                name, inp = f"collaboration.{tool}", {k: v for k, v in item.items() if k not in ("type", "id")}
        short = name.split("__")[-1]
        if name in AGENT_TOOLS and isinstance(inp, dict):
            desc = inp.get("description") or ""
            prompt = inp.get("prompt") or ""
            job.message(sid, Msg("agent", (f"**{desc}**\n\n" if desc else "") + prompt, nid, direction="out",
                                 recipient=inp.get("subagent_type") or "sub-agent", tool=name, **mk, **base))
            text = diagnostic_channels(result)
            if status:
                text = text or to_text(result)
                job.message(sid, Msg("tool_result", tool_status_text(text, status), f"{nid}:out",
                                     author_kind="tool", tool=name, **base))
            elif text and not text.startswith("Async agent launched"):
                sub_model = (result.get("resolvedModel") or result.get("model")) if isinstance(result, dict) else None
                job.message(sid, Msg("agent", text, f"{nid}:out", author_kind="model",
                                     author=sub_model or "sub-agent", model=sub_model,
                                     direction="reply", tool=name, **base))
            elif text:
                job.message(sid, Msg("tool_result", text, f"{nid}:out", author_kind="tool", tool=name, **base))
            return
        if short in DELEGATION_TOOLS and isinstance(inp, dict):
            body = inp.get(DELEGATION_TOOLS[short])
            body = body if isinstance(body, str) else json_text(body)
            target = inp.get("target") or inp.get("threadId")
            if isinstance(target, dict):
                target = target.get("model") or target.get("providerInstanceId")
            if inp.get("title"):
                body = f"**{inp['title']}**\n\n{body}"
            job.message(sid, Msg("agent", body or "", nid, direction="out", recipient=str(target or "T3 Code"),
                                 tool=short, **mk, **base))
        else:
            text = json_text(inp) if inp is not None and not isinstance(inp, str) else (
                inp or p.get("detail") or d.get("summary") or "")
            job.message(sid, Msg("tool_call", text, nid, tool=name, **mk, **base))
        if status or result not in (None, ""):
            text = (diagnostic_channels(result) or json_text(result)) if result is not None else ""
            job.message(sid, Msg("tool_result", tool_status_text(text, status), f"{nid}:out",
                                 author_kind="tool", tool=name, **base))

    # -- cross-source reconciliation -----------------------------------------------------
    def finalize(self, indexer) -> None:
        conn = indexer.conn
        rows = conn.execute(
            "SELECT id, extra FROM sessions WHERE source='t3' AND n_messages>0 AND extra LIKE '%native_sessions%'"
        ).fetchall()
        owners: dict[str, list[str]] = {}  # provider-native session -> T3 threads naming it
        for r in rows:
            extra = orjson.loads(r["extra"]) if r["extra"] else {}
            for native in extra.get("native_sessions") or []:
                owners.setdefault(native, []).append(r["id"])
        # Provider-native sub-agents mirrored by T3 child threads end with the agent id.
        for child in conn.execute(
            "SELECT id, parent_id, extra FROM sessions WHERE source='t3' AND relation='subagent' AND n_messages>0"
        ):
            agent_id = child["id"].rsplit("%3A", 1)[-1].rsplit(":", 1)[-1]
            for native, t3ids in list(owners.items()):
                if child["parent_id"] in t3ids and native.startswith("claude:"):
                    owners.setdefault(f"{native}:{agent_id}", []).append(child["id"])
        # T3 threads that name the same provider session (a thread resumed or re-imported
        # several times) are one group with their provider transcripts.
        root: dict[str, str] = {}

        def find(x: str) -> str:
            while root.setdefault(x, x) != x:
                root[x] = root[root[x]]
                x = root[x]
            return x

        for native, t3ids in owners.items():
            for t in t3ids:
                root[find(t)] = find(native)
        groups: dict[str, tuple[list[str], list[str]]] = {}
        for x in root:
            threads, natives = groups.setdefault(find(x), ([], []))
            (natives if x in owners else threads).append(x)
        # A provider transcript that is not (or no longer) indexed is never linked to.
        indexed = {r[0] for r in conn.execute("SELECT id FROM sessions WHERE n_messages > 0")}
        conn.execute("BEGIN IMMEDIATE")
        try:
            # Decide per group which copy is shown. Normally the richest T3 thread (T3 knows
            # who wrote each message) and the provider transcripts are mirrors of it. If one
            # provider transcript holds clearly more conversation (T3 kept a stub), that one is
            # shown instead. Another T3 thread of the group is hidden too when its prompts are
            # all in the shown copy; one with prompts of its own stays visible. Both flags and
            # both link directions are set every time, so a later catch-up flips back cleanly.
            def set_hidden(sid_: str, value: int) -> bool:
                return conn.execute("UPDATE sessions SET hidden=?, content_version=content_version+1 "
                                    "WHERE id=? AND hidden<>?", (value, sid_, value)).rowcount > 0

            for threads, natives in groups.values():
                rich = {x: _richness(conn, x) for x in threads + natives}
                started = dict(conn.execute(
                    f"SELECT id, coalesce(started_at, 0) FROM sessions WHERE id IN ({','.join('?' * len(threads))})",
                    threads).fetchall())
                lead = max(threads, key=lambda t: (rich[t], -started.get(t, 0), t))
                best = max(natives, key=lambda n: (rich[n], n))
                rt = rich[lead]
                canon = best if rich[best] > max(rt * 1.5, rt + 5) else lead
                copies = [n for n in natives if n != canon and n in indexed]
                for n in natives:
                    if n not in indexed:
                        conn.execute("DELETE FROM links WHERE kind='mirror' AND dst=?", (n,))
                others = [t for t in threads if t != canon]
                if others:
                    have = _prompt_keys(conn, canon)
                    for t in others:
                        if _covered(conn, t, have, rich[t] <= rich[canon]):
                            copies.append(t)
                        else:
                            conn.execute("DELETE FROM links WHERE kind='mirror' AND ((src=? AND dst=?) OR (src=? AND dst=?))",
                                         (canon, t, t, canon))
                            set_hidden(t, 0)
                set_hidden(canon, 0)
                # Only the shown copy is a mirror source within the group (an earlier choice
                # may have left links from another member).
                members = threads + natives
                for x in members:
                    if x != canon:
                        conn.execute(f"DELETE FROM links WHERE kind='mirror' AND src=? "
                                     f"AND dst IN ({','.join('?' * len(members))})", (x, *members))
                for x in copies:
                    conn.execute("INSERT OR IGNORE INTO links(src, dst, kind) VALUES (?,?, 'mirror')", (canon, x))
                    if set_hidden(x, 1):
                        # Children of a now-hidden copy hang under the shown one instead.
                        conn.execute("UPDATE sessions SET parent_id=? WHERE parent_id=? AND hidden=0", (canon, x))
            # Messages sent to another thread (t3_thread_send) point at that thread.
            conn.execute(
                """UPDATE messages SET link_session = 't3:' || recipient,
                       recipient = coalesce((SELECT s.model FROM sessions s WHERE s.id = 't3:' || messages.recipient),
                                            recipient)
                   WHERE kind='agent' AND direction='out' AND link_session IS NULL
                     AND session_id >= 't3:' AND session_id < 't3;'
                     AND EXISTS (SELECT 1 FROM sessions s WHERE s.id = 't3:' || messages.recipient)"""
            )
            # Name the sending model of agent→agent messages once both sides are indexed: a
            # prompt from another thread was written by that thread's model, a reply by the
            # child's model. Sub-agent prompts name the child's model as the recipient.
            conn.execute(
                """UPDATE messages SET
                       author = (SELECT s.model FROM sessions s WHERE s.id = messages.link_session),
                       model = coalesce(model, (SELECT s.model FROM sessions s WHERE s.id = messages.link_session)),
                       provider = coalesce(provider,
                                           (SELECT s.provider FROM sessions s WHERE s.id = messages.link_session))
                   WHERE kind='agent' AND direction IN ('in','reply') AND link_session IS NOT NULL
                     AND (author IS NULL OR model IS NULL)
                     AND session_id >= 't3:' AND session_id < 't3;'
                     AND EXISTS (SELECT 1 FROM sessions s WHERE s.id = messages.link_session AND s.model IS NOT NULL)"""
            )
            conn.execute(
                """UPDATE messages SET recipient = (SELECT s.model FROM sessions s WHERE s.id = messages.link_session)
                   WHERE kind='agent' AND direction='out' AND tool='subagent' AND link_session IS NOT NULL
                     AND session_id >= 't3:' AND session_id < 't3;'
                     AND EXISTS (SELECT 1 FROM sessions s WHERE s.id = messages.link_session AND s.model IS NOT NULL)
                     AND recipient IS NOT (SELECT s.model FROM sessions s WHERE s.id = messages.link_session)"""
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
