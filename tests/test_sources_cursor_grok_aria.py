"""Cursor, Grok Bot and Aria sources against small synthetic stores."""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
from pathlib import Path

import orjson
import pytest

from agent_replay.sessions.archive import Archive
from agent_replay.sessions.db import connect_writer
from agent_replay.sessions.indexer import Indexer
from agent_replay.sessions.sources import aria, cursor, grok_bot
from agent_replay.sessions.sources.aria import AriaSource
from agent_replay.sessions.sources.base import ExportContext
from agent_replay.sessions.sources.cursor import CursorSource, pb_fields, root_message_ids, split_prompt, stamp_ts
from agent_replay.sessions.sources.grok_bot import GrokBotSource


# -- harness ------------------------------------------------------------------------------
class Env:
    def __init__(self, tmp: Path, sources):
        self.conn = connect_writer(tmp / "data" / "index.db")
        self.archive = Archive(self.conn, tmp / "data" / "archive")
        self.sources = sources
        self.indexer = Indexer(self.conn, self.archive, sources)

    def sync(self, full: bool = False) -> list[str]:
        changed = []
        for s in self.sources:
            changed += self.archive.mirror_roots(s.mirror_roots())
            changed += s.export(ExportContext(self.archive, self.conn, full=full)) or []
        if self.indexer.run():
            self.indexer.finalize()
        return changed

    def q(self, sql, *args):
        return self.conn.execute(sql, args).fetchall()

    def messages(self, sid):
        return [dict(r) for r in self.q("SELECT * FROM messages WHERE session_id=? ORDER BY seq", sid)]

    def session(self, sid):
        r = self.q("SELECT * FROM sessions WHERE id=?", sid)
        if not r:
            return None
        d = dict(r[0])
        d["extra"] = orjson.loads(d["extra"]) if d["extra"] else {}
        return d

    def errors(self):
        return self.q("SELECT path, index_error FROM archive_files WHERE index_error IS NOT NULL")


def jl(*records) -> str:
    return "".join(json.dumps(r) + "\n" for r in records)


def user_line(query: str, stamp="Tuesday, Oct 6, 2026, 3:19 AM (UTC+3)", extra=""):
    text = f"<timestamp>{stamp}</timestamp>\n<user_query>\n{query}\n{extra}</user_query>"
    return {"role": "user", "message": {"content": [{"type": "text", "text": text}]}}


def assistant_line(*blocks):
    return {"role": "assistant", "message": {"content": list(blocks)}}


@pytest.fixture
def cursor_env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr(cursor, "PROJECTS", home / ".cursor" / "projects")
    monkeypatch.setattr(cursor, "IDE_DB", home / "Cursor" / "state.vscdb")
    monkeypatch.setattr(cursor, "IDE_WORKSPACES", home / "Cursor" / "workspaceStorage")
    monkeypatch.setattr(cursor, "CLI_CHATS", home / ".config" / "cursor" / "chats")
    return home, Env(tmp_path, [CursorSource()])


# -- pure helpers -------------------------------------------------------------------------
def test_stamp_ts():
    from datetime import datetime, timezone

    ts = stamp_ts("Tuesday, Oct 6, 2026, 3:19 AM (UTC+3)")
    assert datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M") == "2026-10-06 00:19"
    assert stamp_ts("Monday, Oct 5, 2026, 12:05 PM (UTC-4:30)") is not None
    assert stamp_ts("nothing here") is None


def test_split_prompt():
    text = ("<timestamp>Tuesday, Oct 6, 2026, 3:19 AM (UTC+3)</timestamp>\n<user_query>\n"
            "<t3_code_orchestration_instructions>orchestrate</t3_code_orchestration_instructions>\n"
            "Fix the bug\n<runtime_info>runtime</runtime_info>\n</user_query>")
    ts, query, ctx, note = split_prompt(text)
    assert ts and query == "Fix the bug" and not note
    assert any("orchestrate" in c for c in ctx) and any("runtime" in c for c in ctx)

    ts, query, ctx, _ = split_prompt("<user_query>\n<user_request>Real ask</user_request>\n<runtime_info>x</runtime_info>\n</user_query>")
    assert query == "Real ask" and ctx

    _, query, ctx, _ = split_prompt("<user_info>OS: linux</user_info>")
    assert query == "" and ctx == ["<user_info>OS: linux</user_info>"]

    _, query, _, note = split_prompt("<system_notification>task done</system_notification>\n<user_query>tell</user_query>")
    assert note

    _, query, _, _ = split_prompt("just typed text", plain=True)
    assert query == "just typed text"


def test_protobuf_root():
    ids = [hashlib.sha256(bytes([i])).digest() for i in range(3)]
    root = b"".join(b"\x0a\x20" + i for i in ids) + b"\x50\x01" + b"\x92\x01\x03cli"
    assert root_message_ids(root) == [i.hex() for i in ids]
    assert [f for f, _, _ in pb_fields(root)] == [1, 1, 1, 10, 18]


# -- Cursor agent transcripts -----------------------------------------------------------------
def write(path: Path, text: str, mode="w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode) as f:
        f.write(text)


def test_transcripts_subagents_and_idempotency(cursor_env):
    home, env = cursor_env
    base = home / ".cursor" / "projects" / "home-x" / "agent-transcripts" / "agent-aaa"
    task_prompt = "Research the news\nwith sources"
    write(base / "agent-aaa.jsonl", jl(
        user_line("Plan the reel", extra="<runtime_info>injected</runtime_info>\n"),
        assistant_line({"type": "text", "text": "On it."},
                       {"type": "tool_use", "name": "Read", "input": {"path": "/x"}},
                       {"type": "tool_use", "name": "CallDynamicTool", "input": {
                           "namespace": "cursor", "toolName": "Task",
                           "arguments": {"description": "News", "subagent_type": "generalPurpose",
                                         "prompt": task_prompt}}}),
        {"type": "turn_ended", "status": "error", "error": "User aborted request"},
    ))
    write(base / "subagents" / "child-1.jsonl", jl(
        user_line(task_prompt), assistant_line({"type": "text", "text": "Found three stories."})))
    env.sync()
    assert not env.errors()

    sid, child = "cursor:agent-aaa", "cursor:agent-aaa:child-1"
    msgs = env.messages(sid)
    kinds = [(m["kind"], m["direction"]) for m in msgs]
    assert kinds == [("context", None), ("user", None), ("output", None), ("tool_call", None),
                     ("agent", "out"), ("event", None)]
    assert msgs[1]["text"] == "Plan the reel" and "injected" in msgs[0]["text"]
    assert msgs[4]["link_session"] == child and msgs[4]["recipient"] == "generalPurpose"
    sub = env.session(child)
    assert sub["parent_id"] == sid and sub["relation"] == "subagent"
    first = env.messages(child)[0]
    assert (first["kind"], first["direction"], first["link_session"]) == ("agent", "in", sid)
    assert env.q("SELECT 1 FROM links WHERE src=? AND dst=? AND kind='subagent'", sid, child)

    n = len(env.q("SELECT id FROM messages"))
    assert env.sync() == []
    assert len(env.q("SELECT id FROM messages")) == n

    # Appending to the transcript parses only the new line.
    write(base / "agent-aaa.jsonl", jl(user_line("Next step")), mode="a")
    env.sync()
    assert [m["text"] for m in env.messages(sid) if m["kind"] == "user"] == ["Plan the reel", "Next step"]


def test_reused_chat_id_across_workspaces(cursor_env):
    home, env = cursor_env
    for slug in ("tmp-a", "tmp-b"):
        write(home / ".cursor" / "projects" / slug / "agent-transcripts" / "u-1" / "u-1.jsonl",
              jl(user_line(f"audit {slug}")))
    env.sync()
    ids = {r[0] for r in env.q("SELECT id FROM sessions")}
    assert ids == {"cursor:tmp-a:u-1", "cursor:tmp-b:u-1"}


# -- Cursor IDE ---------------------------------------------------------------------------------
def make_ide(path: Path, composers: dict[str, dict], bubbles: dict[str, dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE cursorDiskKV (key TEXT UNIQUE ON CONFLICT REPLACE, value BLOB)")
    con.execute("CREATE TABLE composerHeaders (composerId TEXT PRIMARY KEY, workspaceId TEXT, createdAt INTEGER, "
                "lastUpdatedAt INTEGER, isArchived INTEGER, isSubagent INTEGER, recency INTEGER, "
                "checkpointAt INTEGER, subagentTypeName TEXT, value TEXT)")
    for cid, d in composers.items():
        con.execute("INSERT INTO cursorDiskKV VALUES (?,?)", (f"composerData:{cid}", json.dumps(d)))
        con.execute("INSERT INTO composerHeaders(composerId, workspaceId, isSubagent) VALUES (?, 'empty-window', 0)",
                    (cid,))
    for key, b in bubbles.items():
        con.execute("INSERT INTO cursorDiskKV VALUES (?,?)", (f"bubbleId:{key}", json.dumps(b)))
    con.commit()
    con.close()


def test_ide_composers_and_fork(cursor_env):
    home, env = cursor_env
    b_user = {"type": 1, "bubbleId": "b1", "createdAt": "2026-09-11T07:47:45.999Z", "text": "what is up",
              "modelInfo": {"modelName": "grok-4.6"}, "conversationState": "~huge"}
    b_think = {"type": 2, "bubbleId": "b2", "createdAt": "2026-09-11T07:47:50.000Z",
               "thinking": {"text": "Let me check.", "signature": ""}}
    b_tool = {"type": 2, "bubbleId": "b3", "createdAt": "2026-09-11T07:47:51.000Z", "capabilityType": 15,
              "toolFormerData": {"name": "web_search", "params": json.dumps({"searchTerm": "x"}),
                                 "result": json.dumps({"references": [{"chunk": "result text"}]}),
                                 "status": "completed"}}
    b_text = {"type": 2, "bubbleId": "b4", "createdAt": "2026-09-11T07:48:00.000Z", "text": "All good."}
    b_note = {"type": 1, "bubbleId": "b5", "createdAt": "2026-09-11T07:49:00.000Z", "isSimulatedMsg": True,
              "text": "<system_notification>task finished</system_notification>\n<user_query>inform</user_query>"}
    b_more = {"type": 1, "bubbleId": "b6", "createdAt": "2026-09-12T07:00:00.000Z", "text": "continue here"}
    heads = lambda ids: [{"bubbleId": i, "type": 1} for i in ids]  # noqa: E731
    composers = {
        "c1": {"name": "Status check", "createdAt": 1789112865920, "lastUpdatedAt": 1789113062416,
               "modelConfig": {"modelName": "grok-4.6"}, "fullConversationHeadersOnly": heads(["b1", "b2", "b3", "b4", "b5"])},
        "c2": {"name": "Status check (moved)", "createdAt": 1789200000000, "lastUpdatedAt": 1789200000001,
               "modelConfig": {"modelName": "grok-4.7"}, "fullConversationHeadersOnly": heads(["b1", "b4", "b6"])},
        "draft": {"name": None, "createdAt": 1, "fullConversationHeadersOnly": []},
    }
    bubbles = {**{f"c1:{b['bubbleId']}": b for b in (b_user, b_think, b_tool, b_text, b_note)},
               **{f"c2:{b['bubbleId']}": b for b in (b_user, b_text, b_more)}}
    make_ide(cursor.IDE_DB, composers, bubbles)
    env.sync()
    assert not env.errors()
    s = env.session("cursor-ide:c1")
    assert s["title"] == "Status check" and s["harness"] == "Cursor IDE" and s["model"] == "grok-4.6"
    assert s["provider"] == "xai"
    kinds = [(m["kind"], m["direction"]) for m in env.messages("cursor-ide:c1")]
    assert kinds == [("user", None), ("thinking", None), ("tool_call", None), ("tool_result", None),
                     ("output", None), ("agent", "reply")]
    assert env.messages("cursor-ide:c1")[3]["text"] == "result text"
    assert env.session("cursor-ide:draft") is None
    fork = env.session("cursor-ide:c2")
    assert fork["relation"] == "fork" and fork["parent_id"] == "cursor-ide:c1"
    copied = [m for m in env.messages("cursor-ide:c2") if m["inherited"]]
    assert {m["text"] for m in copied} == {"what is up", "All good."}
    archived = (env.archive.dir / "cursor" / "ide" / "c1.jsonl").read_text()
    assert "conversationState" not in archived

    assert env.sync() == []
    # A changed bubble rewrites that composer's file and re-parses it.
    con = sqlite3.connect(cursor.IDE_DB)
    con.execute("UPDATE cursorDiskKV SET value=? WHERE key='bubbleId:c1:b4'", (json.dumps({**b_text, "text": "Done."}),))
    con.commit()
    con.close()
    env.sync()
    outs = [m["text"] for m in env.messages("cursor-ide:c1") if m["kind"] == "output"]
    assert outs == ["Done."]


# -- Cursor SDK agent store ---------------------------------------------------------------------
def make_sdk(root: Path, agent_id: str, name: str, runs: list[dict], events: dict[str, list[dict]], prompts: list[str]):
    root.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(root / "index.db")
    con.executescript("""
        CREATE TABLE agents (agent_id TEXT PRIMARY KEY, workspace_ref TEXT NOT NULL, status TEXT NOT NULL,
            active_run_id TEXT, latest_checkpoint_ref_json TEXT, name TEXT, metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE runs (run_id TEXT PRIMARY KEY, request_id TEXT, agent_id TEXT NOT NULL, turn_number INTEGER NOT NULL,
            status TEXT NOT NULL, model TEXT, model_params_json TEXT, start_checkpoint_ref_json TEXT,
            latest_checkpoint_ref_json TEXT, error_code TEXT, usage_ref TEXT, usage_json TEXT, result TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, started_at TEXT, finished_at TEXT,
            cancelled_at TEXT, expired_at TEXT);
        CREATE TABLE run_events (run_id TEXT NOT NULL, seq INTEGER NOT NULL, offset TEXT NOT NULL,
            event_type TEXT NOT NULL, payload_json TEXT, payload_ref TEXT, idempotency_key TEXT,
            created_at TEXT NOT NULL, PRIMARY KEY (run_id, seq));
    """)
    con.execute("INSERT INTO agents VALUES (?,?,?,?,?,?,?,?,?)",
                (agent_id, "/work/proj", "IDLE", None, None, name,
                 json.dumps({"blobEncryptionKey": "secret", "initialMode": "agent"}),
                 "2026-10-06T14:38:39.242Z", "2026-10-06T14:49:07.359Z"))
    for r in runs:
        con.execute("INSERT INTO runs(run_id, agent_id, turn_number, status, model, created_at, updated_at, "
                    "started_at, finished_at, error_code, result) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (r["run_id"], agent_id, r["turn"], r["status"], "grok-4.7", r["started"], r["started"],
                     r["started"], r.get("finished"), r.get("error"), r.get("result")))
        for seq, m in enumerate(events.get(r["run_id"], []), 1):
            payload = {"type": "sdk_message", "agentId": agent_id, "runId": r["run_id"], "message": m}
            con.execute("INSERT INTO run_events VALUES (?,?,?,?,?,?,?,?)",
                        (r["run_id"], seq, str(seq), "run_stream_event", json.dumps(payload), None, None, r["started"]))
    con.commit()
    con.close()
    store = root / "agents" / ("agent-" + hashlib.sha256(agent_id.encode()).hexdigest()) / "store.db"
    store.parent.mkdir(parents=True)
    con = sqlite3.connect(store)
    con.execute("CREATE TABLE blobs (id TEXT PRIMARY KEY, data BLOB)")
    con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    for i, p in enumerate(prompts):
        data = json.dumps({"role": "user", "content": [{"type": "text", "text": p}]}, separators=(",", ":")).encode()
        con.execute("INSERT INTO blobs VALUES (?,?)", (f"b{i}", data))
    con.commit()
    con.close()


def test_sdk_runs_merge_deltas_and_hide_behind_t3(cursor_env):
    home, env = cursor_env
    aid = "agent-1111"
    thread = "thread:delegated-task:command%3Amcp%3Ax%3Adelegate-task%3Areview-r1"
    events = {"run-1": [
        {"type": "request"}, {"type": "status", "status": "RUNNING"},
        {"type": "thinking", "text": "I am "}, {"type": "thinking", "text": "reviewing."},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Reading "}]}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "files."}]}},
        {"type": "tool_call", "call_id": "c1", "name": "read", "status": "running", "args": {"path": "/a"}},
        {"type": "tool_call", "call_id": "c2", "name": "task", "status": "running",
         "args": {"description": "Sub", "prompt": "do sub work"}},
        {"type": "tool_call", "call_id": "c1", "name": "read", "status": "completed", "args": {"path": "/a"},
         "result": {"status": "success", "value": {"content": "file body"}}},
        {"type": "tool_call", "call_id": "c2", "name": "task", "status": "completed", "args": {},
         "result": {"status": "success", "value": {"conversationSteps": [
             {"assistantMessage": {"text": "sub answer"}}]}}},
        {"type": "thinking", "text": "Done."},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "APPROVE."}]}},
        {"type": "usage", "usage": {"inputTokens": 1}}, {"type": "status", "status": "FINISHED"},
    ], "run-2": [{"type": "status", "status": "ERROR"}]}
    runs = [{"run_id": "run-1", "turn": 1, "status": "FINISHED", "started": "2026-10-06T14:38:39.738Z",
             "finished": "2026-10-06T14:49:07.359Z"},
            {"run_id": "run-2", "turn": 2, "status": "ERROR", "started": "2026-10-06T15:00:00.000Z",
             "error": "Model not found"},
            {"run_id": "run-3", "turn": 3, "status": "RUNNING", "started": "2026-10-06T16:00:00.000Z"}]
    prompts = ["<timestamp>Tuesday, Oct 6, 2026, 5:38 PM (UTC+3)</timestamp>\n<user_query>\nReview PR 1\n</user_query>"]
    make_sdk(home / ".cursor" / "projects" / "p" / "sdk-agent-store" / "h1", aid, f"T3 Code {thread}", runs, events, prompts)
    env.sync()
    assert not env.errors()
    sid = f"cursor-sdk:{aid}"
    msgs = env.messages(sid)
    got = [(m["kind"], m["direction"], m["text"]) for m in msgs]
    assert got == [
        ("agent", "in", "Review PR 1"), ("thinking", None, "I am reviewing."), ("output", None, "Reading files."),
        ("tool_call", None, '{\n  "path": "/a"\n}'), ("tool_result", None, "file body"),
        ("agent", "out", "**Sub**\n\ndo sub work"), ("agent", "reply", "sub answer"),
        ("thinking", None, "Done."), ("output", None, "APPROVE."), ("event", None, "Run error: Model not found"),
    ]
    s = env.session(sid)
    assert s["model"] == "grok-4.7" and s["harness"] == "Cursor SDK (T3 Code)" and s["extra"]["t3_thread_id"] == thread
    assert "secret" not in (env.archive.dir / "cursor" / "sdk" / f"{aid}.jsonl").read_text()
    assert s["hidden"] == 0  # no T3 thread indexed yet

    # An empty T3 thread (nothing indexed yet) does not hide the run.
    env.conn.execute("INSERT INTO sessions(id, source, extra, n_messages) VALUES (?, 't3', ?, 0)",
                     (f"t3:{thread}", json.dumps({"t3_thread_id": thread})))
    env.indexer.finalize()
    assert env.session(sid)["hidden"] == 0
    assert not env.q("SELECT 1 FROM links WHERE src=? AND dst=? AND kind='mirror'", f"t3:{thread}", sid)
    # Once it has messages, the SDK run becomes its hidden mirror.
    env.conn.execute("UPDATE sessions SET n_messages=3 WHERE id=?", (f"t3:{thread}",))
    env.indexer.finalize()
    assert env.session(sid)["hidden"] == 1
    assert env.q("SELECT 1 FROM links WHERE src=? AND dst=? AND kind='mirror'", f"t3:{thread}", sid)

    # A run that finishes later is appended once.
    con = sqlite3.connect(home / ".cursor" / "projects" / "p" / "sdk-agent-store" / "h1" / "index.db")
    con.execute("UPDATE runs SET status='FINISHED', finished_at='2026-10-06T16:10:00.000Z' WHERE run_id='run-3'")
    con.execute("INSERT INTO run_events VALUES ('run-3', 1, '1', 'run_stream_event', ?, NULL, NULL, 'x')",
                (json.dumps({"message": {"type": "assistant", "message": {"content": [{"type": "text", "text": "third"}]}}}),))
    con.commit()
    con.close()
    env.sync()
    env.sync()
    assert [m["text"] for m in env.messages(sid)].count("third") == 1


# -- cursor-agent CLI ---------------------------------------------------------------------------
def blob(obj) -> tuple[str, bytes]:
    data = json.dumps(obj).encode()
    return hashlib.sha256(data).hexdigest(), data


def write_cli(store_dir: Path, messages: list[dict], cwd: str):
    store_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / "meta.json").write_text(json.dumps({"createdAtMs": 1791246975659, "updatedAtMs": 1791247755521,
                                                     "cwd": cwd, "hasConversation": True}))
    con = sqlite3.connect(store_dir / "store.db")
    con.execute("CREATE TABLE IF NOT EXISTS blobs (id TEXT PRIMARY KEY, data BLOB)")
    con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    ids = []
    for m in messages:
        bid, data = blob(m)
        con.execute("INSERT OR REPLACE INTO blobs VALUES (?,?)", (bid, data))
        ids.append(bid)
    root = b"".join(b"\x0a\x20" + bytes.fromhex(i) for i in ids) + b"\x92\x01\x03cli"
    rid = hashlib.sha256(root).hexdigest()
    con.execute("INSERT OR REPLACE INTO blobs VALUES (?,?)", (rid, root))
    meta = {"agentId": store_dir.name, "latestRootBlobId": rid, "name": "New Agent", "mode": "default",
            "createdAt": 1791246975659, "blobEncryptionKey": "secret"}
    con.execute("INSERT OR REPLACE INTO meta VALUES ('0', ?)", (json.dumps(meta).encode().hex(),))
    con.commit()
    con.close()


def test_cli_chat_and_transcript_mirror(cursor_env):
    home, env = cursor_env
    cwd = "/work/today-home"
    conv = hashlib.md5(cwd.encode()).hexdigest()
    chat = "5f0c-chat"
    query = "Review round 3: check the queue"
    msgs = [
        {"role": "system", "content": "You are an AI coding assistant, powered by Grok 4.7. You help."},
        {"role": "user", "content": "<user_info>OS Version: linux</user_info>"},
        {"role": "user", "content": [{"type": "text", "text": f"<timestamp>Monday, Oct 5, 2026, 10:58 AM (UTC+3)</timestamp>\n<user_query>\n{query}\n</user_query>"}]},
        {"role": "assistant", "id": "m1", "content": [
            {"type": "reasoning", "text": "", "signature": "opaque"},
            {"type": "text", "text": "I'll look."},
            {"type": "tool-call", "toolCallId": "t1", "toolName": "Read", "args": {"path": "/a"}},
            {"type": "tool-call", "toolCallId": "t2", "toolName": "Task", "args": {"prompt": "dig", "description": "d"}}]},
        {"role": "tool", "content": [{"type": "tool-result", "toolCallId": "t1", "toolName": "Read", "result": "body",
                                      "experimental_content": [{"type": "text", "text": "body"}]}]},
        {"role": "tool", "content": [{"type": "tool-result", "toolCallId": "t2", "toolName": "Task", "result": "dug"}]},
    ]
    store_dir = home / ".config" / "cursor" / "chats" / conv / chat
    write_cli(store_dir, msgs, cwd)
    # The same run as seen by the agent-transcripts store.
    write(home / ".cursor" / "projects" / "work-today-home" / "agent-transcripts" / chat / f"{chat}.jsonl",
          jl(user_line(query, stamp="Monday, Oct 5, 2026, 10:58 AM (UTC+3)"), assistant_line({"type": "text", "text": "I'll look."})))
    env.sync()
    assert not env.errors()
    sid = f"cursor-cli:{conv}:{chat}"
    s = env.session(sid)
    assert s["project"] == cwd and s["model"] == "grok-4.7" and s["harness"] == "Cursor Agent CLI"
    assert s["title"].startswith("Review round 3")
    got = [(m["kind"], m["direction"]) for m in env.messages(sid)]
    assert got == [("context", None), ("context", None), ("user", None), ("output", None), ("tool_call", None),
                   ("agent", "out"), ("tool_result", None), ("agent", "reply")]
    assert "secret" not in (env.archive.dir / "cursor" / "cli" / conv / f"{chat}.jsonl").read_text()
    transcript = env.session(f"cursor:work-today-home:{chat}")
    assert transcript["hidden"] == 1 and transcript["model"] == "grok-4.7" and transcript["project"] == cwd
    assert env.q("SELECT 1 FROM links WHERE src=? AND kind='mirror'", sid)

    # New messages are appended to the export and parsed incrementally.
    before = (env.archive.dir / "cursor" / "cli" / conv / f"{chat}.jsonl").stat().st_size
    write_cli(store_dir, msgs + [{"role": "assistant", "content": [{"type": "text", "text": "Approved."}]}], cwd)
    env.sync()
    assert (env.archive.dir / "cursor" / "cli" / conv / f"{chat}.jsonl").stat().st_size > before
    texts = [m["text"] for m in env.messages(sid) if m["kind"] == "output"]
    assert texts == ["I'll look.", "Approved."]
    assert env.sync() == []


# -- Grok Bot -----------------------------------------------------------------------------------
ACCT = "google-oauth2%7Cuser_X"


def grok_blob(dir_: Path, key: str, value, version=1):
    stem = base64.b32encode(key.encode()).decode().rstrip("=").lower()
    dir_.mkdir(parents=True, exist_ok=True)
    (dir_ / f"{stem}.blob").write_text(json.dumps({"schemaVersion": version, "value": value}))


def test_grok_bot_keeps_trimmed_entries(tmp_path, monkeypatch):
    d = tmp_path / "grok"
    monkeypatch.setattr(grok_bot, "DIR", d)
    env = Env(tmp_path, [GrokBotSource()])
    bot, other = "bot-1", "bot-2"
    key = f"sand.client.slice.account.{ACCT}.transcript.replicas.{bot}"
    grok_blob(d, f"sand.client.slice.account.{ACCT}.roster.last-roster",
              {"rows": [{"id": bot, "name": "Daily Story Bot", "description": "Stories", "isGroup": False}]}, 4)
    e = [
        {"kind": "message", "id": "t1u", "role": "user", "content": "make a reel", "isStreaming": False, "timestampMs": 1000},
        {"kind": "message", "id": "t1a0", "role": "assistant", "content": "ask insights", "isStreaming": False,
         "timestampMs": 2000, "toAgent": {"id": other, "name": "Insights Bot", "kind": "agent"}},
        {"kind": "message", "id": "t2u", "role": "user", "content": "here are numbers", "isStreaming": False,
         "timestampMs": 3000, "fromAgent": {"id": other, "name": "Insights Bot"}},
        {"kind": "send-message", "id": "t2s0", "message": {"type": "text", "content": "Reel plan ready"}, "timestampMs": 4000},
        {"kind": "send-message", "id": "t2s1", "message": {"type": "widget", "widget": {
            "prompt": "Which one?", "options": [{"label": "A"}, {"label": "B"}]}}, "timestampMs": 5000},
        {"kind": "message", "id": "t3u", "role": "user", "content": "stream", "isStreaming": True, "timestampMs": 6000},
    ]
    grok_blob(d, key, {"entries": e})
    env.sync()
    assert not env.errors()
    sid = f"grok-bot:{bot}"
    s = env.session(sid)
    assert s["title"] == "Daily Story Bot" and s["harness"] == "Grok Bot" and s["provider"] == "xai"
    got = [(m["kind"], m["direction"], m["author"]) for m in env.messages(sid)]
    assert got == [("user", None, "human"), ("agent", "out", "Daily Story Bot"), ("agent", "reply", "Insights Bot"),
                   ("output", None, "Daily Story Bot"), ("output", None, "Daily Story Bot")]
    assert env.messages(sid)[1]["link_session"] == f"grok-bot:{other}"
    assert env.messages(sid)[3]["model"] == "grok"

    # The app trims old entries and records the widget answer; the archive keeps everything.
    e2 = [{**e[4], "respondedValue": "B"}, {"kind": "message", "id": "t4u", "role": "user", "content": "thanks",
                                            "isStreaming": False, "timestampMs": 7000}]
    grok_blob(d, key, {"entries": e2})
    env.sync()
    texts = [(m["kind"], m["text"]) for m in env.messages(sid)]
    assert ("user", "make a reel") in texts and ("user", "B") in texts and ("user", "thanks") in texts
    assert len([t for t in texts if t[1].startswith("Which one?")]) == 1
    n = len(env.messages(sid))
    assert env.sync() == []
    assert len(env.messages(sid)) == n


def test_grok_bot_group_room(tmp_path, monkeypatch):
    d = tmp_path / "grok"
    monkeypatch.setattr(grok_bot, "DIR", d)
    env = Env(tmp_path, [GrokBotSource()])
    room = "room-1"
    grok_blob(d, f"sand.client.slice.account.{ACCT}.transcript.replicas.{room}", {"entries": [
        {"kind": "send-message", "id": "a", "message": {"type": "text", "content": "today's story"},
         "timestampMs": 1000, "author": {"id": "bot-1", "name": "Daily Story Bot"}},
        {"kind": "message", "id": "b", "role": "user", "content": "nice", "isStreaming": False, "timestampMs": 2000},
    ]})
    env.sync()
    s = env.session(f"grok-bot:{room}")
    assert s["harness"] == "Grok Bot (group)"
    got = [(m["kind"], m["direction"], m["author"]) for m in env.messages(f"grok-bot:{room}")]
    assert got == [("agent", "in", "Daily Story Bot"), ("user", None, "human")]


# -- Aria ---------------------------------------------------------------------------------------
def test_aria_fragments_and_hermes(tmp_path, monkeypatch):
    data = tmp_path / "aria"
    monkeypatch.setattr(aria, "DATA", data)
    monkeypatch.setattr(aria, "CONVERSATIONS", data / "conversations")
    monkeypatch.setattr(aria, "HERMES_STATE", data / "hermes-work-state.json")
    env = Env(tmp_path, [AriaSource()])
    conv = "0636d81ff30140f89b0aa36caa402c14"

    def frag(role, text, sec, n):
        return {"timestamp": f"2026-10-10T23:46:{sec:02d}.1000000+00:00", "role": role, "text": text,
                "event_id": f"{conv}:event_{n}", "start_ms": 0, "end_ms": 0, "playback_verified": False}

    path = data / "conversations" / f"conversation-20261011-024638-{conv}.jsonl"
    write(path, jl(frag("user", " Hey", 1, 1), frag("user", " Arya", 2, 2), frag("assistant", " Hi.", 3, 3),
                   frag("user", " check", 10, 4), frag("user", " my calendar", 11, 5), frag("user", " please", 12, 6),
                   frag("assistant", " On it.", 14, 7)))
    hist = {"history": [{"Id": f"{conv}:event_1", "Role": "user", "Text": " Hey"}]}
    state = {"Version": 4, "SelectedSessionId": "aria_x", "Snapshots": [
        {"WorkId": "w1", "State": 2, "Request": "Read the calendar", "LastAction": "Work finished", "Result": "",
         "StartedAtUtc": "2026-10-10T23:46:13.0000000+00:00", "CompletedAtUtc": "2026-10-10T23:47:00.0000000+00:00",
         "Context": json.dumps(hist)},
        {"WorkId": "w2", "State": 5, "Request": "Unrelated old job", "LastAction": "detached", "Result": "",
         "StartedAtUtc": "2026-09-01T10:00:00.0000000+00:00", "Context": ""},
    ]}
    write(data / "hermes-work-state.json", json.dumps(state))
    env.sync()
    assert not env.errors()
    sid = f"aria:{conv}"
    got = [(m["kind"], m["direction"], m["text"]) for m in env.messages(sid)]
    assert got == [("user", None, "Hey Arya"), ("output", None, "Hi."), ("user", None, "check my calendar please"),
                   ("agent", "out", "Read the calendar"), ("output", None, "On it."),
                   ("event", None, "Hermes work finished: Work finished")]
    s = env.session(sid)
    assert s["title"] == "check my calendar please" and s["harness"] == "Aria (voice)"
    assert s["provider"] == "openai"
    assert [m["text"] for m in env.messages("aria:hermes-work") if m["kind"] == "agent"] == ["Unrelated old job"]

    # Hermes state is rewritten (w1 dropped, w2 updated): the archive keeps w1.
    state["Snapshots"] = [{**state["Snapshots"][1], "State": 2, "LastAction": "Work finished"}]
    write(data / "hermes-work-state.json", json.dumps(state))
    env.sync()
    assert ("agent", "out", "Read the calendar") in [(m["kind"], m["direction"], m["text"]) for m in env.messages(sid)]
    assert [m["text"] for m in env.messages("aria:hermes-work") if m["kind"] == "event"] == ["Hermes work finished: Work finished"]

    # More speech appended to the live conversation joins the timeline without duplicates.
    write(path, jl(frag("user", " thanks", 30, 8)), mode="a")
    env.sync()
    users = [m["text"] for m in env.messages(sid) if m["kind"] == "user"]
    assert users == ["Hey Arya", "check my calendar please", "thanks"]
    assert env.sync() == []


@pytest.mark.parametrize("pruned", [False, True])
def test_cursor_diagnostic_upgrade_recovers_old_exports_once_without_losing_history(cursor_env, monkeypatch, pruned):
    from contextlib import closing

    from agent_replay.index import Index
    from agent_replay.mining import mine_index

    home, env = cursor_env
    shell = {"name": "shell", "exitCode": 1, "stderr": "1 failed"}
    bubbles = [
        {"type": 1, "bubbleId": "u", "text": "Run tests"},
        {"type": 2, "bubbleId": "t", "toolFormerData": shell},
        {"type": 2, "bubbleId": "a", "text": "Finished checking."},
    ]
    for i, bubble in enumerate(bubbles):
        bubble["createdAt"] = f"2026-10-06T11:00:0{i}Z"
    heads = [{"bubbleId": b["bubbleId"]} for b in bubbles]
    make_ide(cursor.IDE_DB, {"editor": {"fullConversationHeadersOnly": heads}},
             {f"{cid}:{b['bubbleId']}": b for cid in ("editor", "task-orphan") for b in bubbles})
    store = cursor.PROJECTS / "proj" / "sdk-agent-store" / "sdk"
    runs = [{"run_id": f"r{i}", "turn": i, "status": "FINISHED", "started": f"2026-10-06T1{i}:00:00Z"}
            for i in (1, 2)]
    events = {r["run_id"]: [{"type": "tool_call", "call_id": "c", **shell},
                             {"type": "assistant", "message": {"content": "Checked."}}] for r in runs}
    make_sdk(store, "runner", "Fixture", runs, events,
             ["<user_query>Check A</user_query>", "<user_query>Check B</user_query>"])
    # The previous export discarded these fields and marked both SDK runs done.
    with monkeypatch.context() as old:
        old.setattr(cursor, "EXPORT_VERSION", 1)
        old.setattr(cursor, "_tool_fields", lambda data: {})
        env.sync()
        if pruned:
            with closing(sqlite3.connect(store / "index.db")) as con, con:
                con.execute("DELETE FROM runs WHERE run_id='r1'")
                con.execute("DELETE FROM run_events WHERE run_id='r1'")
            with closing(sqlite3.connect(cursor.IDE_DB)) as con, con:
                con.execute("DELETE FROM cursorDiskKV WHERE key='bubbleId:task-orphan:a'")
        assert not env.errors()
        assert not any(m["kind"] == "tool_result" for m in env.messages("cursor-sdk:runner"))
    sdk = env.archive.path("cursor/sdk/runner.jsonl")
    before = sdk.read_bytes()
    prompts = [m["text"] for m in env.messages("cursor-sdk:runner") if m["kind"] == "user"]
    assert prompts == ["Check A", "Check B"]
    expected = {"cursor/ide/editor.jsonl", "cursor/ide/task-orphan.jsonl", "cursor/sdk/runner.jsonl"}
    assert set(env.sync()) == expected
    assert not env.errors()
    assert next((env.archive.dir / ".versions/cursor/sdk").glob("runner.jsonl.*")).read_bytes() == before
    assert [m["text"] for m in env.messages("cursor-sdk:runner") if m["kind"] == "user"] == prompts
    assert [m["text"] for m in env.messages("cursor-ide:task-orphan") if m["kind"] == "output"] == ["Finished checking."]
    with closing(Index.open(home.parent / "data/index.db")) as index:
        report = mine_index(index)
    assert report.hit_counts == {"tool_error": 4 - int(pruned), "test_failure": 4 - int(pruned)}
    sizes = {path: env.archive.path(path).stat().st_size for path in expected}
    assert not env.sync()
    assert {path: env.archive.path(path).stat().st_size for path in expected} == sizes
