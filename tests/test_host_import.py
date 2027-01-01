"""Importing another machine's data, prompts-only recovery and the older file formats."""

import json
import os
import sqlite3
from pathlib import Path

import orjson
from conftest import index_paths, write_jsonl

from agent_replay.sessions.config import Config
from agent_replay.sessions.db import connect_writer
from agent_replay.sessions.importer import import_host
from agent_replay.sessions.indexer import Indexer
from agent_replay.sessions.archive import Archive
from agent_replay.sessions.sources import all_sources
from agent_replay.sessions.sources.base import split_host
from agent_replay.sessions.sources.claude import ClaudeSource, gptcode_model, resolve_pastes
from agent_replay.sessions.sources.codex import CodexSource, strip_envelope
from agent_replay.sessions.sources.gemini import GeminiSource
from agent_replay.sessions.sources.hermes import parse_history
from agent_replay.sessions.sources.t3 import T3Source
from agent_replay.sessions.sources.vscode import VSCodeSource, load_session

SID = "11111111-2222-3333-4444-555555555555"
SID2 = "99999999-2222-3333-4444-555555555555"
TID = "01a00000-0000-7000-8000-000000000001"


def rows(conn, sid):
    return conn.execute("SELECT kind, direction, author, model, provider, text, inherited FROM messages "
                        "WHERE session_id=? ORDER BY seq", (sid,)).fetchall()


# -- path helpers ---------------------------------------------------------------------------
def test_split_host():
    assert split_host("codex/hosts/windows/sessions/x.jsonl") == ("windows", "codex/sessions/x.jsonl")
    assert split_host("codex/hosts/windows@Other/history.jsonl") == ("windows@Other", "codex/history.jsonl")
    assert split_host("codex/sessions/x.jsonl") == (None, "codex/sessions/x.jsonl")


def test_claude_ids_for_host_and_variant_paths():
    ids = ClaudeSource.ids_for
    assert ids(f"claude-code/projects/-h/{SID}.jsonl") == (f"claude:{SID}", None, SID)
    assert ids(f"claude-code/hosts/windows/projects/C--Users-x/{SID}.jsonl") == (f"claude:{SID}", None, SID)
    assert ids(f"claude-code/hosts/windows/gptcode/projects/C--x/{SID}/subagents/workflows/wf_1/agent-a7.jsonl") \
        == (f"claude:{SID}:a7", f"claude:{SID}", SID)
    src = ClaudeSource()
    assert src.handles(f"claude-code/hosts/windows/cowork/projects/-s/{SID}.jsonl")
    assert src.handles("claude-code/hosts/windows/history.jsonl") and src.handles("claude-code/history.jsonl")
    assert not src.handles(f"claude-code/hosts/windows/projects/-s/{SID}/tool-results/x.jsonl")
    assert not src.handles("claude-code/hosts/windows/paste-cache/ab.txt")


def test_gptcode_models():
    assert gptcode_model("claude-gptcode-gpt-5.6-sol") == ("gpt-5.6-sol", "openai")
    assert gptcode_model("claude-gptcode-haiku-4-5-luna") == ("gpt-5.6-luna", "openai")
    assert gptcode_model("claude-opus-5-5") == ("claude-opus-5-5", None)


# -- Claude: imported transcript + prompts-only recovery ------------------------------------
def _claude_line(uuid, text, ts, role="user", cwd="C:\\Users\\x"):
    if role == "user":
        return {"type": "user", "uuid": uuid, "timestamp": ts, "cwd": cwd, "entrypoint": "cli",
                "message": {"role": "user", "content": text}}
    return {"type": "assistant", "uuid": uuid, "timestamp": ts,
            "message": {"model": "claude-gptcode-gpt-5.6-sol", "content": [{"type": "text", "text": text}]}}


def test_claude_history_prompts_only_and_real_transcript_wins(env):
    conn, archive, tmp = env
    hist = "claude-code/hosts/windows/history.jsonl"
    write_jsonl(archive.path(hist), [
        {"display": "/model", "pastedContents": {}, "timestamp": 1783066870050, "project": "C:\\x", "sessionId": SID},
        {"display": "Look at this [Pasted text #1 +3 lines] please", "timestamp": 1783066871050, "project": "C:\\x",
         "sessionId": SID, "pastedContents": {"1": {"id": 1, "type": "text", "contentHash": "abc"}}},
        {"display": "inline [Pasted text #2]", "timestamp": 1783066872050, "project": "C:\\x", "sessionId": SID2,
         "pastedContents": {"2": {"id": 2, "type": "text", "content": "PASTED"}}},
    ])
    paste = archive.path("claude-code/hosts/windows/paste-cache/abc.txt")
    paste.parent.mkdir(parents=True)
    paste.write_text("line1\nline2\nline3")
    index_paths(conn, archive, [ClaudeSource()], [hist])
    s = conn.execute("SELECT * FROM sessions WHERE id=?", (f"claude-history:{SID}",)).fetchone()
    assert s["harness"] == "Claude Code (prompts only)" and s["hidden"] == 0 and s["project"] == "C:\\x"
    assert s["title"].startswith("Look at this line1")  # the slash command is not the title
    assert json.loads(s["extra"])["host"] == "windows"
    texts = [r["text"] for r in rows(conn, f"claude-history:{SID}")]
    assert texts == ["/model", "Look at this line1\nline2\nline3 please"]
    assert rows(conn, f"claude-history:{SID2}")[0]["text"] == "inline PASTED"

    # The real transcript shows up (on either machine): the prompts-only copy is hidden.
    rel = f"claude-code/projects/-home-x/{SID}.jsonl"
    write_jsonl(archive.path(rel), [_claude_line("u1", "Look at this", "2026-07-01T10:00:00Z")])
    index_paths(conn, archive, [ClaudeSource()], [rel])
    hidden = conn.execute("SELECT hidden FROM sessions WHERE id=?", (f"claude-history:{SID}",)).fetchone()[0]
    assert hidden == 1
    assert conn.execute("SELECT 1 FROM links WHERE src=? AND dst=? AND kind='mirror'",
                        (f"claude:{SID}", f"claude-history:{SID}")).fetchone()
    assert conn.execute("SELECT hidden FROM sessions WHERE id=?", (f"claude-history:{SID2}",)).fetchone()[0] == 0
    # Re-indexing is a no-op.
    n = conn.execute("SELECT count(*) FROM messages").fetchone()[0]
    index_paths(conn, archive, [ClaudeSource()], [hist, rel])
    assert conn.execute("SELECT count(*) FROM messages").fetchone()[0] == n


def test_resolve_pastes_keeps_unknown_placeholders(tmp_path):
    assert resolve_pastes("[Pasted text #3 +2 lines]", {"3": {"id": 3, "contentHash": "nope"}}, tmp_path) \
        == "[Pasted text #3 +2 lines]"


def test_gptcode_transcript_models(env):
    conn, archive, tmp = env
    rel = f"claude-code/hosts/windows/gptcode/projects/C--x/{SID}.jsonl"
    write_jsonl(archive.path(rel), [_claude_line("u1", "hi", "2026-07-13T10:00:00Z"),
                                    _claude_line("a1", "hello", "2026-07-13T10:00:01Z", role="assistant")])
    index_paths(conn, archive, [ClaudeSource()], [rel])
    s = conn.execute("SELECT harness, model, provider FROM sessions WHERE id=?", (f"claude:{SID}",)).fetchone()
    assert tuple(s) == ("gptCode", "gpt-5.6-sol", "openai")


# -- Codex formats -------------------------------------------------------------------------
def test_strip_envelope():
    raw = "Message Type: NEW_TASK\nTask name: /root/a\nSender: /root\nPayload:\n\n[encrypted]"
    assert strip_envelope(raw) == "(message content is encrypted by Codex)"
    assert strip_envelope("Message Type: FINAL_ANSWER\nPayload:\nDone it.") == "Done it."
    assert strip_envelope("no header") == "no header"


def _rollout(archive, rel, lines):
    write_jsonl(archive.path(rel), lines)
    return rel


def test_codex_early_2025_bare_layout(env):
    conn, archive, tmp = env
    rel = _rollout(archive, f"codex/hosts/windows/sessions/2025/05/01/rollout-2025-05-01T10-00-00-{TID}.jsonl", [
        {"id": TID, "timestamp": "2025-05-01T10:00:00Z", "instructions": "be nice", "git": {"branch": "main"}},
        {"record_type": "state"},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<environment_context>x"},
                                                        {"type": "input_text", "text": "Add a test"}]},
        {"type": "reasoning", "id": "rs1", "summary": [{"type": "summary_text", "text": "think"}]},
        {"type": "function_call", "name": "shell", "call_id": "c1", "arguments": '{"command":["ls"]}'},
        {"type": "function_call_output", "call_id": "c1", "output": '{"output":"a.py"}'},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Added."}]},
    ])
    index_paths(conn, archive, [CodexSource()], [rel])
    kinds = [(r["kind"], r["text"]) for r in rows(conn, f"codex:{TID}")]
    assert kinds[0][0] == "context" and kinds[1] == ("user", "Add a test")
    assert [k for k, _ in kinds[2:]] == ["thinking", "tool_call", "tool_result", "output"]
    s = conn.execute("SELECT git_branch, started_at FROM sessions WHERE id=?", (f"codex:{TID}",)).fetchone()
    assert s["git_branch"] == "main" and s["started_at"]


def test_codex_event_only_layout_and_no_duplicates_when_items_follow(env):
    conn, archive, tmp = env
    rel = _rollout(archive, f"codex/sessions/rollout-2025-04-20T10-00-00-{TID}.jsonl", [
        {"timestamp": "2025-04-20T10:00:00Z", "type": "session_meta", "payload": {"id": TID, "cwd": "/x"}},
        {"timestamp": "2025-04-20T10:00:01Z", "type": "event_msg", "payload": {"type": "user_message", "message": "hi"}},
        {"timestamp": "2025-04-20T10:00:02Z", "type": "event_msg", "payload": {"type": "agent_reasoning", "text": "hmm"}},
        {"timestamp": "2025-04-20T10:00:03Z", "type": "event_msg", "payload": {"type": "agent_message", "message": "yo"}},
    ])
    index_paths(conn, archive, [CodexSource()], [rel])
    assert [r["kind"] for r in rows(conn, f"codex:{TID}")] == ["user", "thinking", "output"]
    # Same content logged twice (event first, then the response item): counted once.
    rel2 = _rollout(archive, f"codex/sessions/rollout-2026-06-13T10-00-00-{TID[:-1]}2.jsonl", [
        {"timestamp": "2026-06-13T10:00:00Z", "type": "session_meta", "payload": {"id": TID[:-1] + "2", "cwd": "/x"}},
        {"timestamp": "2026-06-13T10:00:01Z", "type": "event_msg", "payload": {"type": "user_message", "message": "hi"}},
        {"timestamp": "2026-06-13T10:00:01Z", "type": "response_item", "payload": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}},
        {"timestamp": "2026-06-13T10:00:02Z", "type": "session_meta", "payload": {"id": TID[:-1] + "2", "cwd": "/x"}},
    ])
    index_paths(conn, archive, [CodexSource()], [rel2])
    assert [r["kind"] for r in rows(conn, f"codex:{TID[:-1]}2")] == ["user"]


def test_codex_history_start_only_when_history_was_copied(env):
    conn, archive, tmp = env
    meta = {"id": TID, "cwd": "/x", "source": {"subagent": {"thread_spawn": {"parent_thread_id": SID}}},
            "subagent_history_start_ordinal": 80}
    rel = _rollout(archive, f"codex/sessions/rollout-2026-04-24T10-00-00-{TID}.jsonl", [
        {"timestamp": "2026-04-24T10:00:00Z", "ordinal": 0, "type": "session_meta", "payload": meta},
        {"timestamp": "2026-04-24T10:00:01Z", "ordinal": 1, "type": "response_item", "payload": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Do pass 1"}]}},
    ])
    index_paths(conn, archive, [CodexSource()], [rel])
    r = rows(conn, f"codex:{TID}")
    assert [(x["kind"], x["direction"], x["inherited"]) for x in r] == [("agent", "in", 0)]


def test_codex_ide_context_and_wrappers(env):
    conn, archive, tmp = env
    def user(text, o):
        return {"timestamp": "2026-06-13T10:00:01Z", "ordinal": o, "type": "response_item",
                "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}}
    rel = _rollout(archive, f"codex/sessions/rollout-2026-06-13T10-00-00-{TID}.jsonl", [
        {"timestamp": "2026-06-13T10:00:00Z", "ordinal": 0, "type": "session_meta",
         "payload": {"id": TID, "cwd": "/x", "originator": "codex_vscode"}},
        user("# Context from my IDE setup:\n\n## Active file: a.py\n\n## My request for Codex:\nFix a.py\n", 1),
        user("<recommended_plugins>\nHere is a list</recommended_plugins>", 2),
        user("<realtime_delegation>\n  <input>call me later</input>\n  <transcript_delta>…</transcript_delta>", 3),
        user("<codex_delegation>\n  <source_thread_id>" + SID + "</source_thread_id>\n  <input>Audit it</input>", 4),
        user('<subagent_notification>\n{"agent_path":"x","status":{"completed":"done"}}', 5),
        user('<codex_internal_context source="goal">\nContinue working toward the goal.', 6),
        {"timestamp": "2026-06-13T10:00:09Z", "ordinal": 7, "type": "response_item", "payload": {
            "type": "agent_message", "author": "/root/a", "recipient": "/root",
            "content": [{"type": "input_text", "text": "Message Type: FINAL_ANSWER\nTask name: /root/a\nPayload:\nAll good"}]}},
    ])
    index_paths(conn, archive, [CodexSource()], [rel])
    got = [(r["kind"], r["direction"], r["author"], r["text"]) for r in rows(conn, f"codex:{TID}")]
    assert got[0][0] == "context" and got[1] == ("user", None, "human", "Fix a.py")
    assert got[2][0] == "context"
    assert ("user", None, "human (voice)", "call me later") in got
    assert ("agent", "in", "delegating agent", "Audit it") in got
    assert any(k == "agent" and d == "reply" and a == "Codex" for k, d, a, _ in got)
    assert any(k == "agent" and d == "in" and a == "Codex goal" for k, d, a, _ in got)
    assert got[-1] == ("agent", "reply", "/root/a", "All good")
    s = conn.execute("SELECT harness, title FROM sessions WHERE id=?", (f"codex:{TID}",)).fetchone()
    assert s["harness"] == "Codex IDE" and s["title"] == "Fix a.py"
    link = conn.execute("SELECT link_session FROM messages WHERE text='Audit it'").fetchone()[0]
    assert link == f"codex:{SID}"


def test_codex_history_prompts_only(env):
    conn, archive, tmp = env
    hist = "codex/hosts/windows/history.jsonl"
    write_jsonl(archive.path(hist), [{"session_id": TID, "ts": 1776518127, "text": "why is codex slow"},
                                     {"session_id": SID, "ts": 1776518130, "text": "kept"}])
    rel = _rollout(archive, f"codex/sessions/rollout-2026-04-18T10-00-00-{TID}.jsonl", [
        {"timestamp": "2026-04-18T10:00:00Z", "ordinal": 0, "type": "session_meta", "payload": {"id": TID, "cwd": "/x"}},
        {"timestamp": "2026-04-18T10:00:01Z", "ordinal": 1, "type": "response_item", "payload": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": "why is codex slow"}]}},
    ])
    index_paths(conn, archive, [CodexSource()], [hist, rel])
    hidden = dict(conn.execute("SELECT id, hidden FROM sessions WHERE id LIKE 'codex-history:%'").fetchall())
    assert hidden == {f"codex-history:{TID}": 1, f"codex-history:{SID}": 0}


# -- T3 v1-only databases --------------------------------------------------------------------
def _t3_v1_db(path: Path):
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE projection_projects (project_id TEXT, title TEXT, workspace_root TEXT);
    CREATE TABLE projection_threads (thread_id TEXT, project_id TEXT, title TEXT, branch TEXT, worktree_path TEXT,
        created_at TEXT, updated_at TEXT, deleted_at TEXT, model_selection_json TEXT, archived_at TEXT);
    CREATE TABLE projection_thread_messages (message_id TEXT, thread_id TEXT, turn_id TEXT, role TEXT, text TEXT,
        is_streaming INTEGER, created_at TEXT, updated_at TEXT);
    CREATE TABLE projection_thread_activities (activity_id TEXT, thread_id TEXT, turn_id TEXT, tone TEXT, kind TEXT,
        summary TEXT, payload_json TEXT, created_at TEXT, sequence INTEGER);
    CREATE TABLE provider_session_runtime (thread_id TEXT, provider_name TEXT, resume_cursor_json TEXT,
        runtime_payload_json TEXT);
    CREATE TABLE orchestration_events (sequence INTEGER PRIMARY KEY, stream_id TEXT, event_type TEXT,
        payload_json TEXT);
    """)
    con.execute("INSERT INTO projection_projects VALUES ('p1', 'proj', 'C:\\dev\\proj')")
    con.execute("INSERT INTO projection_threads VALUES ('th1','p1','Fix it','main',NULL,'2026-06-02T12:00:00Z',"
                "'2026-06-02T13:00:00Z',NULL,?,NULL)",
                (json.dumps({"instanceId": "codex", "model": "gpt-5.5"}),))
    con.execute("INSERT INTO provider_session_runtime VALUES ('th1','codex',?, '{}')", (json.dumps({"threadId": TID}),))
    con.execute("INSERT INTO orchestration_events VALUES (1,'th1','thread.turn-start-requested',?)",
                (json.dumps({"messageId": "m1", "modelSelection": {"model": "gpt-5.6-sol"}}),))
    con.executemany("INSERT INTO projection_thread_messages VALUES (?,?,?,?,?,0,?,?)", [
        ("m1", "th1", "t1", "user", "Fix the build", "2026-06-02T12:00:01Z", "2026-06-02T12:00:01Z"),
        ("m2", "th1", "t1", "assistant", "Fixed.", "2026-06-02T12:00:09Z", "2026-06-02T12:00:09Z"),
    ])
    con.execute("INSERT INTO projection_thread_activities VALUES ('a1','th1','t1','tool','tool.completed','ran',?,"
                "'2026-06-02T12:00:05Z',1)", (json.dumps({"itemType": "command_execution", "data": {"item": {
                    "command": "npm run build", "aggregatedOutput": "ok", "exitCode": 0}}}),))
    con.commit()
    con.close()


def test_import_profile_end_to_end(tmp_path):
    profile = tmp_path / "Users" / "me"
    data = tmp_path / "data"
    # Claude Code
    write_jsonl(profile / ".claude" / "projects" / "C--Users-me" / f"{SID}.jsonl",
                [_claude_line("u1", "hello windows", "2026-09-01T10:00:00Z")])
    write_jsonl(profile / ".claude" / "history.jsonl",
                [{"display": "gone session", "timestamp": 1783066870050, "project": "C:\\x", "sessionId": SID2}])
    (profile / ".claude" / "projects" / "C--Users-me" / "memory").mkdir()
    (profile / ".claude" / "projects" / "C--Users-me" / "memory" / "MEMORY.md").write_text("private")
    # Codex rollout + state database with a WAL
    write_jsonl(profile / ".codex" / "sessions" / "2026" / "05" / "01" / f"rollout-2026-05-01T10-00-00-{TID}.jsonl", [
        {"timestamp": "2026-05-01T10:00:00Z", "ordinal": 0, "type": "session_meta",
         "payload": {"id": TID, "cwd": "C:\\dev", "originator": "Codex Desktop"}},
        {"timestamp": "2026-05-01T10:00:01Z", "ordinal": 1, "type": "response_item", "payload": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": "codex on windows"}]}},
    ])
    state = sqlite3.connect(profile / ".codex" / "state_5.sqlite")
    state.execute("PRAGMA journal_mode=WAL")
    state.execute("CREATE TABLE threads (id TEXT, title TEXT, created_at INTEGER)")
    state.execute("INSERT INTO threads VALUES (?, 'Windows thread', 1)", (TID,))
    state.commit()
    # (left open so the -wal file exists while importing)
    # T3 v1
    (profile / ".t3" / "userdata").mkdir(parents=True)
    _t3_v1_db(profile / ".t3" / "userdata" / "state.sqlite")
    # Gemini, Grok (empty session is skipped), VS Code
    gem = profile / ".gemini" / "tmp" / "me"
    gem.joinpath("chats").mkdir(parents=True)
    gem.joinpath(".project_root").write_text("c:\\users\\me")
    gem.joinpath("chats", "session-2026-02-21T10-35-3fe445bd.json").write_text(json.dumps({
        "sessionId": "3fe445bd-0000", "startTime": "2026-02-21T10:35:00Z", "messages": [
            {"id": "u", "timestamp": "2026-02-21T10:35:01Z", "type": "user", "content": [{"text": "Hello"}]},
            {"id": "g", "timestamp": "2026-02-21T10:35:02Z", "type": "gemini", "content": "Hi", "model": "gemini-3-pro",
             "thoughts": [{"subject": "Greeting", "description": "say hi"}]}]}))
    grok = profile / ".grok" / "sessions" / "C%3A%5CUsers" / "019f-empty"
    grok.mkdir(parents=True)
    grok.joinpath("chat_history.jsonl").write_text(json.dumps({"type": "system", "content": "You are Grok"}) + "\n")
    grok.joinpath("summary.json").write_text("{}")
    vs = profile / "AppData" / "Roaming" / "Code" / "User" / "workspaceStorage" / "ws1"
    vs.joinpath("chatSessions").mkdir(parents=True)
    vs.joinpath("workspace.json").write_text(json.dumps({"folder": "file:///c%3A/Users/me/proj"}))
    vs.joinpath("chatSessions", "s1.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"kind": 0, "v": {"version": 3, "sessionId": "s1", "creationDate": 1781350000000, "requests": []}},
        {"kind": 1, "k": ["customTitle"], "v": "Fix tree"},
        {"kind": 2, "k": ["requests"], "v": [{"requestId": "r1", "timestamp": 1781350030884,
                                              "message": {"text": "fix the tree"}, "modelId": "copilot/gpt-5-mini",
                                              "response": []}]},
        {"kind": 2, "k": ["requests", 0, "response"], "v": [{"kind": "thinking", "value": "**Plan**"},
                                                            {"value": "Done"}, {"value": " now."}]},
    ]) + "\n")
    before = sorted((str(p), p.stat().st_mtime_ns) for p in profile.rglob("*") if p.is_file())

    cfg = Config(data_dir=data, archive_dir=data / "archive")
    totals = import_host(cfg, "windows", [profile])
    assert totals["codex"] >= 2 and totals["t3"] == 1 and totals["claude-code"] == 2 and totals["grok-cli"] == 0
    after = sorted((str(p), p.stat().st_mtime_ns) for p in profile.rglob("*") if p.is_file())
    assert after == before  # nothing written to the profile
    state.close()
    arch = data / "archive"
    assert (arch / f"claude-code/hosts/windows/projects/C--Users-me/{SID}.jsonl").exists()
    assert not (arch / "claude-code/hosts/windows/projects/C--Users-me/memory").exists()
    assert (arch / "codex/hosts/windows/state/threads.jsonl").exists()
    assert not list((data).glob("tmp*/*"))  # scratch copies are gone

    # Second run: nothing new.
    again = import_host(cfg, "windows", [profile])
    assert sum(again.values()) == 0

    conn = connect_writer(cfg.db_path)
    idx = Indexer(conn, Archive(conn, cfg.archive_dir), all_sources())
    idx.run()
    idx.finalize()
    sess = {r["id"]: r for r in conn.execute("SELECT * FROM sessions WHERE n_messages>0")}
    assert {f"claude:{SID}", f"claude-history:{SID2}", f"codex:{TID}", "t3:th1", "gemini:3fe445bd-0000",
            "vscode:s1"} <= set(sess)
    assert all(json.loads(s["extra"]).get("host") == "windows" for s in sess.values())
    assert sess[f"codex:{TID}"]["title"] == "Windows thread"
    # The T3 thread is canonical; the Codex rollout it drove is a hidden mirror.
    assert conn.execute("SELECT hidden FROM sessions WHERE id=?", (f"codex:{TID}",)).fetchone()[0] == 1
    t3 = [(r["kind"], r["model"], r["text"]) for r in rows(conn, "t3:th1")]
    assert t3 == [("user", None, "Fix the build"), ("tool_call", "gpt-5.6-sol", "npm run build"),
                  ("tool_result", None, "ok"), ("output", "gpt-5.6-sol", "Fixed.")]
    assert sess["t3:th1"]["project"] == "C:\\dev\\proj" and sess["t3:th1"]["harness"] == "T3 Code (Codex)"
    vsr = [(r["kind"], r["text"]) for r in rows(conn, "vscode:s1")]
    assert vsr == [("user", "fix the tree"), ("thinking", "**Plan**"), ("output", "Done now.")]
    assert sess["vscode:s1"]["title"] == "Fix tree" and sess["vscode:s1"]["project"] == "C:\\Users\\me\\proj"
    assert sess["vscode:s1"]["model"] == "gpt-5-mini"
    assert [r["kind"] for r in rows(conn, "gemini:3fe445bd-0000")] == ["user", "thinking", "output"]
    assert conn.execute("SELECT count(*) FROM archive_files WHERE index_error IS NOT NULL").fetchone()[0] == 0


# -- small parsers ---------------------------------------------------------------------------
def test_vscode_mutation_log_splice():
    log = b"\n".join(orjson.dumps(x) for x in [
        {"kind": 0, "v": {"sessionId": "s", "requests": [{"response": [1, 2, 3]}]}},
        {"kind": 2, "k": ["requests", 0, "response"], "v": [9], "i": 1},
        {"kind": 3, "k": ["requests", 0, "gone"]},
    ])
    assert load_session(log, True)["requests"][0]["response"] == [1, 9]


def test_hermes_history_grouping(env):
    data = ("\n# 2026-05-21 20:05:43.285689\n+Welcome\n\n# 2026-05-21 20:07:40.97\n+line one\n+line two\n"
            "\n# 2026-05-22 09:00:00\n+next day\n")
    assert [p for _, p in parse_history(data)] == ["Welcome", "line one\nline two", "next day"]
    conn, archive, tmp = env
    from agent_replay.sessions.sources.hermes import HermesSource

    rel = "hermes/hosts/windows/hermes_history"
    archive.path(rel).parent.mkdir(parents=True)
    archive.path(rel).write_text(data)
    index_paths(conn, archive, [HermesSource()], [rel])
    counts = [r[0] for r in conn.execute("SELECT n_messages FROM sessions ORDER BY started_at")]
    assert counts == [2, 1]


def test_gemini_subagent_file(env):
    conn, archive, tmp = env
    d = "gemini/hosts/windows/tmp/me/chats"
    for name, msgs in (("session-2026-02-21T10-35-3fe445bd.json", [{"type": "user", "content": [{"text": "Hi"}]}]),
                       ("session-2026-02-21T10-37-3fe445bd.json", [
                           {"type": "user", "content": [{"text": "Your task is to answer"}]}])):
        archive.path(f"{d}/{name}").parent.mkdir(parents=True, exist_ok=True)
        archive.path(f"{d}/{name}").write_text(json.dumps({"sessionId": "3fe445bd-1", "messages": msgs}))
    index_paths(conn, archive, [GeminiSource()],
                [f"{d}/session-2026-02-21T10-35-3fe445bd.json", f"{d}/session-2026-02-21T10-37-3fe445bd.json"])
    sub = conn.execute("SELECT * FROM sessions WHERE parent_id='gemini:3fe445bd-1'").fetchone()
    assert sub["relation"] == "subagent"
    assert rows(conn, sub["id"])[0]["direction"] == "in"


def test_cursor_old_composer_headers_and_orphans(tmp_path):
    from agent_replay.sessions.sources.base import ExportContext
    from agent_replay.sessions.sources.cursor import CursorSource

    db = tmp_path / "state.vscdb"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE cursorDiskKV (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("CREATE TABLE composerHeaders (composerId TEXT, workspaceId TEXT, isSubagent INTEGER)")
    con.execute("INSERT INTO composerHeaders VALUES ('c1', 'ws1', 0)")
    con.execute("INSERT INTO cursorDiskKV VALUES ('composerData:c1', ?)", (json.dumps(
        {"composerId": "c1", "name": "Main", "fullConversationHeadersOnly": [{"bubbleId": "b1"}]}),))
    con.execute("INSERT INTO cursorDiskKV VALUES ('bubbleId:c1:b1', ?)", (json.dumps(
        {"bubbleId": "b1", "type": 2, "toolFormerData": {"name": "task", "toolCallId": "toolu_9"}}),))
    con.execute("INSERT INTO cursorDiskKV VALUES ('bubbleId:task-toolu_9:x1', ?)", (json.dumps(
        {"bubbleId": "x1", "type": 2, "text": "sub-agent work", "createdAt": "2026-02-15T07:23:31Z"}),))
    con.commit()
    con.close()
    ws = tmp_path / "workspaceStorage" / "ws1"
    ws.mkdir(parents=True)
    ws.joinpath("workspace.json").write_text(json.dumps({"folder": "file:///c%3A/Atlas"}))
    conn = connect_writer(tmp_path / "index.db")
    archive = Archive(conn, tmp_path / "archive")
    changed = CursorSource()._export_ide(ExportContext(archive, conn), db, tmp_path / "workspaceStorage",
                                         "cursor/hosts/windows", lambda k: f"{k}@windows")
    assert sorted(changed) == ["cursor/hosts/windows/ide/c1.jsonl", "cursor/hosts/windows/ide/task-toolu_9.jsonl"]
    head = orjson.loads(archive.path("cursor/hosts/windows/ide/c1.jsonl").read_bytes().split(b"\n")[0])
    assert head["workspace"] == "C:\\Atlas"
    orphan = orjson.loads(archive.path("cursor/hosts/windows/ide/task-toolu_9.jsonl").read_bytes().split(b"\n")[0])
    assert orphan["parent"] == "c1" and orphan["isSubagent"]


def test_imported_file_without_final_newline(env):
    from agent_replay.sessions.sources.cursor import CursorSource

    conn, archive, tmp = env
    rel = "cursor/hosts/windows/projects/c-x/agent-transcripts/t1/t1.jsonl"
    p = archive.path(rel)
    p.parent.mkdir(parents=True)
    lines = [{"role": "user", "message": {"content": [{"type": "text", "text": "<user_query>hi</user_query>"}]}},
             {"role": "assistant", "message": {"content": [{"type": "text", "text": "last answer"}]}}]
    p.write_bytes(b"\n".join(orjson.dumps(x) for x in lines))  # no newline at the end
    index_paths(conn, archive, [CursorSource()], [rel])
    assert [r["text"] for r in rows(conn, "cursor:c-x:t1")] == ["hi", "last answer"]
    row = conn.execute("SELECT size, indexed_size FROM archive_files WHERE path=?", (rel,)).fetchone()
    assert row[0] == row[1]


def test_hermes_export_version_reexports_every_message(env, tmp_path):
    """An export from before the full column set is appended again in full, once."""
    import sqlite3

    import orjson

    from agent_replay.sessions.sources import hermes
    from agent_replay.sessions.sources.base import ExportContext

    conn, archive, _ = env
    db = tmp_path / "state.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE sessions(id TEXT, model TEXT, started_at REAL, system_prompt TEXT)")
    con.execute("CREATE TABLE messages(id INTEGER, session_id TEXT, role TEXT, content TEXT, "
                "codex_reasoning_items TEXT)")
    con.execute("INSERT INTO sessions VALUES ('s1', 'gpt-6.1-sol', 1.0, 'sys')")
    con.execute("INSERT INTO messages VALUES (1, 's1', 'assistant', 'hi', '[{\"r\":1}]')")
    con.commit()
    ctx = ExportContext(archive, conn)
    # State left by the previous export format: message 1 already written, no version.
    ctx.set_cursor("hermes", "state", orjson.dumps({"s1": {"h": "old", "m": 1}}).decode())
    assert hermes.export_state_db(con, ctx, "hermes", str(db), "state")
    rel = "hermes/sessions/s1.jsonl"
    recs = [orjson.loads(x) for x in archive.path(rel).read_bytes().splitlines()]
    assert [r for r in recs if r["rec"] == "message"][-1]["codex_reasoning_items"] == '[{"r":1}]'
    size = archive.path(rel).stat().st_size
    hermes.export_state_db(con, ctx, "hermes", str(db), "state")
    assert archive.path(rel).stat().st_size == size  # nothing new the second time


def test_hermes_history_hidden_only_when_one_session_holds_it(env):
    """Prompts scattered over several transcripts don't hide a history session."""
    from agent_replay.sessions.indexer import Indexer
    from agent_replay.sessions.sources.hermes import HermesSource

    conn, archive, _ = env
    for sid in ("hermes-history:w:1", "hermes-history:w:2", "hermes:a", "hermes:b"):
        conn.execute("INSERT INTO sessions(id, source, n_messages, hidden) VALUES (?, 'hermes', 2, 0)", (sid,))
    rows = [("hermes-history:w:1", "first question here"), ("hermes-history:w:1", "second question here"),
            ("hermes:a", "first question here"), ("hermes:b", "second question here"),
            ("hermes-history:w:2", "third question here"), ("hermes-history:w:2", "fourth question here, long"),
            ("hermes:a", "third question here"), ("hermes:a", "fourth question here")]
    for i, (sid, text) in enumerate(rows):
        conn.execute("INSERT INTO messages(uid, session_id, seq, kind, author_kind, text) "
                     "VALUES (?,?,?,'user','human',?)", (f"m{i}", sid, i, text))
    HermesSource().finalize(Indexer(conn, archive, []))
    hidden = dict(conn.execute("SELECT id, hidden FROM sessions WHERE id LIKE 'hermes-history:%'").fetchall())
    assert hidden == {"hermes-history:w:1": 0, "hermes-history:w:2": 1}
    inherited = dict(conn.execute("SELECT uid, inherited FROM messages WHERE uid IN ('m0','m1')").fetchall())
    assert inherited == {"m0": 1, "m1": 1}  # visible, but each prompt is a copy of a stored one
    assert conn.execute("SELECT src FROM links WHERE dst='hermes-history:w:2' AND kind='mirror'").fetchone()[0] == "hermes:a"
