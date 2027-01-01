from conftest import index_paths, write_jsonl

from agent_replay.sessions.sources.claude import ClaudeSource
from agent_replay.sessions.sources.codex import CodexSource

SID = "11111111-2222-3333-4444-555555555555"


def _claude_main():
    return [
        {"type": "user", "uuid": "u1", "timestamp": "2026-10-01T10:00:00Z", "cwd": "/home/x/proj",
         "entrypoint": "cli", "sessionId": SID, "origin": {"kind": "human"},
         "message": {"role": "user", "content": "Research Hebrew TTS models"}},
        {"type": "assistant", "uuid": "a1", "timestamp": "2026-10-01T10:00:01Z",
         "message": {"id": "msg_1", "model": "claude-opus-5-5",
                     "content": [{"type": "thinking", "thinking": "Plan: delegate.", "signature": "s"}]}},
        {"type": "assistant", "uuid": "a2", "timestamp": "2026-10-01T10:00:02Z",
         "message": {"id": "msg_1", "model": "claude-opus-5-5",
                     "content": [{"type": "tool_use", "id": "toolu_A", "name": "Agent",
                                  "input": {"description": "Survey TTS", "prompt": "List Hebrew TTS models",
                                            "subagent_type": "Explore"}}]}},
        {"type": "user", "uuid": "u2", "timestamp": "2026-10-01T10:01:00Z",
         "toolUseResult": {"status": "completed", "agentId": "agentX", "resolvedModel": "claude-opus-5-5"},
         "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_A",
                                                  "content": "[Subagent hand-back] Found 3 models"}]}},
        {"type": "assistant", "uuid": "a3", "timestamp": "2026-10-01T10:01:05Z",
         "message": {"id": "msg_2", "model": "claude-opus-5-5",
                     "content": [{"type": "text", "text": "Interim note"}]}},
        {"type": "assistant", "uuid": "a4", "timestamp": "2026-10-01T10:01:06Z",
         "message": {"id": "msg_2", "model": "claude-opus-5-5",
                     "content": [{"type": "text", "text": "Here are the 3 models."}]}},
        {"type": "ai-title", "aiTitle": "Hebrew TTS research", "sessionId": SID},
        {"type": "attachment", "uuid": "at1", "timestamp": "2026-10-01T10:01:07Z",
         "attachment": {"type": "total_tokens_reminder"}, "rendered": [{"content": "noise"}]},
    ]


def test_claude_kinds_directions_and_subagent_link(env):
    conn, archive, tmp = env
    main_rel = f"claude-code/projects/-home-x-proj/{SID}.jsonl"
    write_jsonl(archive.path(main_rel), _claude_main())
    sub_rel = f"claude-code/projects/-home-x-proj/{SID}/subagents/agent-agentX.jsonl"
    write_jsonl(archive.path(sub_rel), [
        {"type": "user", "uuid": "s1", "parentUuid": None, "isSidechain": True, "agentId": "agentX",
         "timestamp": "2026-10-01T10:00:03Z", "entrypoint": "cli", "cwd": "/home/x/proj",
         "message": {"role": "user", "content": "List Hebrew TTS models"}},
        {"type": "assistant", "uuid": "s2", "isSidechain": True, "timestamp": "2026-10-01T10:00:50Z",
         "message": {"id": "msg_s", "model": "claude-opus-5-5",
                     "content": [{"type": "text", "text": "Found 3 models"}]}},
    ])
    archive.path(sub_rel).with_name("agent-agentX.meta.json").write_text(
        '{"agentType":"Explore","description":"Survey TTS","toolUseId":"toolu_A"}')
    index_paths(conn, archive, [ClaudeSource()], [main_rel, sub_rel])

    main = conn.execute("SELECT * FROM sessions WHERE id=?", (f"claude:{SID}",)).fetchone()
    assert main["title"] == "Hebrew TTS research"
    assert main["harness"] == "Claude Code CLI" and main["origin"] == "human"
    rows = conn.execute("SELECT kind, direction, final, text, link_session FROM messages WHERE session_id=? "
                        "ORDER BY seq", (f"claude:{SID}",)).fetchall()
    kinds = [(r["kind"], r["direction"]) for r in rows]
    assert kinds == [("user", None), ("thinking", None), ("agent", "out"), ("agent", "reply"),
                     ("output", None), ("output", None)]
    finals = [r["text"] for r in rows if r["final"]]
    assert finals == ["Here are the 3 models."]  # only the last output of the turn
    out = rows[2]
    assert out["link_session"] == f"claude:{SID}:agentX"  # linked once the child is known

    sub = conn.execute("SELECT * FROM sessions WHERE id=?", (f"claude:{SID}:agentX",)).fetchone()
    assert sub["parent_id"] == f"claude:{SID}" and sub["relation"] == "subagent"
    first = conn.execute("SELECT kind, direction FROM messages WHERE session_id=? ORDER BY seq LIMIT 1",
                         (sub["id"],)).fetchone()
    assert tuple(first) == ("agent", "in")


def test_claude_incremental_append_has_no_duplicates(env):
    conn, archive, tmp = env
    rel = f"claude-code/projects/-home-x-proj/{SID}.jsonl"
    rows = _claude_main()
    write_jsonl(archive.path(rel), rows[:2])
    index_paths(conn, archive, [ClaudeSource()], [rel])
    write_jsonl(archive.path(rel), rows[2:], mode="ab")
    index_paths(conn, archive, [ClaudeSource()], [rel])
    index_paths(conn, archive, [ClaudeSource()], [rel])  # no-op
    n = conn.execute("SELECT count(*) FROM messages").fetchone()[0]
    assert n == 6
    seqs = [r[0] for r in conn.execute("SELECT seq FROM messages ORDER BY seq")]
    assert seqs == list(range(6))


def test_codex_rollout(env):
    conn, archive, tmp = env
    tid = "01a00000-0000-7000-8000-000000000001"
    rel = f"codex/sessions/2026/10/01/rollout-2026-10-01T10-00-00-{tid}.jsonl"
    write_jsonl(archive.path(rel), [
        {"timestamp": "2026-10-01T10:00:00Z", "ordinal": 0, "type": "session_meta",
         "payload": {"id": tid, "cwd": "/home/x/proj", "originator": "codex-tui", "source": "cli",
                     "model_provider": "openai"}},
        {"timestamp": "2026-10-01T10:00:01Z", "ordinal": 1, "type": "turn_context",
         "payload": {"model": "gpt-6.1-sol", "effort": "high"}},
        {"timestamp": "2026-10-01T10:00:01Z", "ordinal": 2, "type": "response_item",
         "payload": {"type": "message", "role": "user", "id": "m1",
                     "content": [{"type": "input_text", "text": "# AGENTS.md instructions\nrules"},
                                 {"type": "input_text", "text": "Fix the flaky test"}],
                     "internal_chat_message_metadata_passthrough": {
                         "content_item_kinds": ["agents_md.instructions", "user.text"]}}},
        {"timestamp": "2026-10-01T10:00:02Z", "ordinal": 3, "type": "response_item",
         "payload": {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Look at CI"}],
                     "encrypted_content": "gAAAA"}},
        {"timestamp": "2026-10-01T10:00:03Z", "ordinal": 4, "type": "response_item",
         "payload": {"type": "function_call", "id": "fc1", "name": "spawn_agent", "namespace": "collaboration",
                     "call_id": "c1", "arguments": '{"task_name":"ci","message":"gAAAAxyz"}'}},
        {"timestamp": "2026-10-01T10:00:09Z", "ordinal": 5, "type": "response_item",
         "payload": {"type": "agent_message", "id": "am1", "author": "/root/ci", "recipient": "/root",
                     "content": [{"type": "input_text", "text": "Message Type: FINAL_ANSWER\nPayload:\nCI fixed"}]}},
        {"timestamp": "2026-10-01T10:00:10Z", "ordinal": 6, "type": "response_item",
         "payload": {"type": "message", "role": "assistant", "id": "m2", "phase": "final_answer",
                     "content": [{"type": "output_text", "text": "Fixed it."}]}},
    ])
    index_paths(conn, archive, [CodexSource()], [rel])
    s = conn.execute("SELECT * FROM sessions WHERE id=?", (f"codex:{tid}",)).fetchone()
    assert s["harness"] == "Codex CLI" and s["model"] == "gpt-6.1-sol" and s["provider"] == "openai"
    rows = conn.execute("SELECT kind, direction, final, text FROM messages ORDER BY seq").fetchall()
    assert [(r["kind"], r["direction"]) for r in rows] == [
        ("context", None), ("user", None), ("thinking", None), ("agent", "out"), ("agent", "reply"), ("output", None)]
    assert rows[1]["text"] == "Fix the flaky test"
    assert "encrypted" in rows[3]["text"]
    assert rows[5]["final"] == 1


class _WholeFileSource:
    """Minimal non-incremental source: every line {"id","kind","text"} is one message."""

    name = "wf"
    parser_version = 1
    incremental = False

    def handles(self, rel):
        return rel.startswith("wf/")

    def parse(self, job):
        from agent_replay.sessions.model import Msg

        job.session("wf:1", "wf", title="whole file")
        for off, ln, d in job.json_lines():
            job.message("wf:1", Msg(d["kind"], d["text"], d["id"], ts=float(off), raw_ref=job.ref(off, ln)))

    def finalize(self, indexer):
        pass


def test_whole_file_reparse_keeps_ids_and_drops_removed(env):
    conn, archive, tmp = env
    rel = "wf/thread.jsonl"
    write_jsonl(archive.path(rel), [{"id": "a", "kind": "user", "text": "hello"},
                                    {"id": "b", "kind": "output", "text": "draft"}])
    index_paths(conn, archive, [_WholeFileSource()], [rel])
    ids = dict(conn.execute("SELECT uid, id FROM messages").fetchall())
    write_jsonl(archive.path(rel), [{"id": "a", "kind": "user", "text": "hello"},
                                    {"id": "b", "kind": "output", "text": "final text"},
                                    {"id": "c", "kind": "output", "text": "more"}])
    index_paths(conn, archive, [_WholeFileSource()], [rel])
    after = dict(conn.execute("SELECT uid, id FROM messages").fetchall())
    assert after["wf:1#a"] == ids["wf:1#a"] and after["wf:1#b"] == ids["wf:1#b"]
    assert conn.execute("SELECT text FROM messages WHERE uid='wf:1#b'").fetchone()[0] == "final text"
    assert [r[0] for r in conn.execute("SELECT uid FROM messages WHERE final=1")] == ["wf:1#c"]
    # Full-text index follows the edit.
    hits = conn.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'draft'").fetchall()
    assert hits == []
    write_jsonl(archive.path(rel), [{"id": "a", "kind": "user", "text": "hello"}])
    index_paths(conn, archive, [_WholeFileSource()], [rel])
    assert [r[0] for r in conn.execute("SELECT uid FROM messages")] == ["wf:1#a"]


def test_whole_file_throttle_survives_run(env):
    from agent_replay.sessions.indexer import Indexer

    conn, archive, tmp = env
    idx = Indexer(conn, archive, [])
    idx.whole_file_min_interval = 60.0
    idx.run()
    assert idx.whole_file_min_interval == 60.0


def test_claude_subagent_followups_and_workflow_tasks_are_not_human(env):
    conn, archive, tmp = env
    sub_rel = f"claude-code/projects/-home-x-proj/{SID}/subagents/agent-wf1.jsonl"
    write_jsonl(archive.path(sub_rel), [
        {"type": "user", "uuid": "w1", "parentUuid": None, "isSidechain": True, "timestamp": "2026-10-01T10:00:00Z",
         "entrypoint": "cli", "message": {"role": "user", "content": "Initial task"}},
        {"type": "assistant", "uuid": "w2", "isSidechain": True, "timestamp": "2026-10-01T10:00:01Z",
         "message": {"id": "m", "model": "claude-opus-5-5", "content": [{"type": "text", "text": "ok"}]}},
        {"type": "user", "uuid": "w3", "parentUuid": "w2", "isSidechain": True, "timestamp": "2026-10-01T10:00:02Z",
         "message": {"role": "user", "content": "[Workflow harness — computed task] The task text below was computed"}},
        {"type": "user", "uuid": "w4", "parentUuid": "w3", "isSidechain": True, "timestamp": "2026-10-01T10:00:03Z",
         "message": {"role": "user", "content": "Also check the tests"}},
    ])
    index_paths(conn, archive, [ClaudeSource()], [sub_rel])
    rows = conn.execute("SELECT kind, author_kind, direction FROM messages ORDER BY seq").fetchall()
    assert [tuple(r) for r in rows] == [("agent", "model", "in"), ("output", "model", None),
                                         ("agent", "program", "in"), ("agent", "model", "in")]


def test_continued_session_keeps_its_own_history(env):
    """The continuation is parsed first; the original must not end up empty."""
    conn, archive, tmp = env
    a = "aaaaaaaa-0000-0000-0000-000000000001"
    b = "bbbbbbbb-0000-0000-0000-000000000002"
    shared = [
        {"type": "user", "uuid": "c1", "timestamp": "2026-10-01T10:00:00Z", "entrypoint": "cli",
         "origin": {"kind": "human"}, "message": {"role": "user", "content": "Original question"}},
        {"type": "assistant", "uuid": "c2", "timestamp": "2026-10-01T10:00:01Z",
         "message": {"id": "m1", "model": "claude-opus-5-5", "content": [{"type": "text", "text": "Original answer"}]}},
    ]
    later = [{"type": "user", "uuid": "c3", "timestamp": "2026-10-02T10:00:00Z", "entrypoint": "cli",
              "origin": {"kind": "human"}, "message": {"role": "user", "content": "Follow-up next day"}}]
    rel_b = f"claude-code/projects/-p/{b}.jsonl"
    rel_a = f"claude-code/projects/-p/{a}.jsonl"
    write_jsonl(archive.path(rel_b), shared + later)
    index_paths(conn, archive, [ClaudeSource()], [rel_b])
    write_jsonl(archive.path(rel_a), shared)
    index_paths(conn, archive, [ClaudeSource()], [rel_a])
    counts = dict(conn.execute("SELECT id, n_messages FROM sessions").fetchall())
    assert counts[f"claude:{a}"] == 2 and counts[f"claude:{b}"] == 1


def test_prompts_only_session_is_reconciled_by_content(env):
    """A recovered session hidden behind a transcript that lacks its prompts becomes visible."""
    from agent_replay.sessions.indexer import Indexer
    from agent_replay.sessions.sources.claude import hide_prompt_only_sessions

    conn, archive, tmp = env
    conn.execute("INSERT INTO sessions(id, source, n_messages, hidden) VALUES ('codex:x','codex',1,0)")
    conn.execute("INSERT INTO messages(uid, session_id, seq, kind, text) VALUES ('codex:x#c','codex:x',0,'context','env')")
    conn.execute("INSERT INTO sessions(id, source, n_messages, hidden) VALUES ('codex-history:x','codex',2,1)")
    for i, t in enumerate(["Fix the flaky login test", "Then deploy it to staging"]):
        conn.execute("INSERT INTO messages(uid, session_id, seq, kind, text) VALUES (?,?,?,?,?)",
                     (f"codex-history:x#{i}", "codex-history:x", i, "user", t))
    conn.execute("INSERT INTO links(src, dst, kind) VALUES ('codex:x','codex-history:x','mirror')")
    idx = Indexer(conn, archive, [])
    hide_prompt_only_sessions(conn, "codex-history:", "codex:", idx)
    assert conn.execute("SELECT hidden FROM sessions WHERE id='codex-history:x'").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM links WHERE dst='codex-history:x'").fetchone()[0] == 0
    # Once the transcript holds one of the two prompts, only that one is marked as a copy.
    conn.execute("INSERT INTO messages(uid, session_id, seq, kind, text) VALUES "
                 "('codex:x#u','codex:x',1,'user','fix the flaky   login test')")
    hide_prompt_only_sessions(conn, "codex-history:", "codex:", idx)
    flags = dict(conn.execute("SELECT text, inherited FROM messages WHERE session_id='codex-history:x'").fetchall())
    assert flags == {"Fix the flaky login test": 1, "Then deploy it to staging": 0}
    assert conn.execute("SELECT hidden FROM sessions WHERE id='codex-history:x'").fetchone()[0] == 0


def test_t3_mirror_choice_follows_richness_both_ways(env):
    """A T3 stub hides behind a richer native copy, and the choice flips back cleanly."""
    import orjson

    from agent_replay.sessions.indexer import Indexer
    from agent_replay.sessions.sources.t3 import T3Source

    conn, archive, tmp = env

    def put(sid, source, counts, extra=None):
        conn.execute(
            "INSERT INTO sessions(id, source, n_messages, counts, extra, hidden) VALUES (?,?,?,?,?,0) "
            "ON CONFLICT(id) DO UPDATE SET counts=excluded.counts, n_messages=excluded.n_messages",
            (sid, source, sum(counts.values()), orjson.dumps(counts).decode(),
             orjson.dumps(extra or {}).decode()))

    put("t3:a", "t3", {"user": 1}, {"native_sessions": ["codex:a"]})
    put("codex:a", "codex", {"user": 10, "output": 10})
    T3Source().finalize(Indexer(conn, archive, []))
    hidden = dict(conn.execute("SELECT id, hidden FROM sessions").fetchall())
    assert hidden == {"t3:a": 1, "codex:a": 0}
    put("t3:a", "t3", {"user": 10, "output": 10, "agent": 3}, {"native_sessions": ["codex:a"]})
    T3Source().finalize(Indexer(conn, archive, []))
    hidden = dict(conn.execute("SELECT id, hidden FROM sessions").fetchall())
    assert hidden == {"t3:a": 0, "codex:a": 1}
    links = conn.execute("SELECT src, dst FROM links WHERE kind='mirror'").fetchall()
    assert [tuple(r) for r in links] == [("t3:a", "codex:a")]


def test_codex_agent_paths_resolve_to_sender_model(env):
    import orjson

    from agent_replay.sessions.indexer import Indexer
    from agent_replay.sessions.sources.codex import CodexSource

    conn, archive, tmp = env
    for sid, parent, model, path in [("codex:root", None, "gpt-6.1-sol", None),
                                     ("codex:kid", "codex:root", "gpt-5.6-luna", "/root/worker")]:
        conn.execute("INSERT INTO sessions(id, source, parent_id, model, extra, n_messages) VALUES (?,?,?,?,?,1)",
                     (sid, "codex", parent, model, orjson.dumps({"agent_path": path} if path else {}).decode()))
    rows = [("codex:kid", "/root", "in", None, "do the work"),
            ("codex:root", "/root/worker", "in", None, "status update"),
            ("codex:root", "Codex", "reply", "subagent_notification",
             '<subagent_notification> {"agent_path":"kid0000-0000-0000-0000-000000000000"}')]
    for i, (sid, author, direction, tool, text) in enumerate(rows):
        conn.execute("INSERT INTO messages(uid, session_id, seq, kind, direction, author, author_kind, tool, text) "
                     "VALUES (?,?,?,?,?,?,?,?,?)",
                     (f"m{i}", sid, i, "agent", direction, author, "model", tool, text))
    CodexSource()._attribute_agent_messages(conn)
    got = dict(conn.execute("SELECT uid, model FROM messages").fetchall())
    assert got["m0"] == "gpt-6.1-sol"     # the root thread sent the task
    assert got["m1"] == "gpt-5.6-luna"    # the worker reported back
    links = dict(conn.execute("SELECT uid, link_session FROM messages").fetchall())
    assert links["m0"] == "codex:root" and links["m1"] == "codex:kid"


def test_codex_sender_uses_native_ancestry_after_t3_reparenting(env):
    """T3 re-hangs a hidden Codex root's sub-agents under the T3 thread; senders still
    resolve through Codex's own spawn links, and a wrong self-link is repaired."""
    import orjson

    from agent_replay.sessions.sources.codex import CodexSource

    conn, archive, tmp = env
    for sid, parent, model, path in [("codex:root", None, "gpt-6.1-sol", None),
                                     ("codex:a", "t3:thread", "gpt-5.6-sol", "/root/a"),
                                     ("codex:b", "t3:thread", "gpt-5.6-luna", "/root/b")]:
        conn.execute("INSERT INTO sessions(id, source, parent_id, model, extra, n_messages) VALUES (?,?,?,?,?,1)",
                     (sid, "codex", parent, model, orjson.dumps({"agent_path": path} if path else {}).decode()))
    conn.executemany("INSERT INTO links(src, dst, kind) VALUES (?,?,?)",
                     [("codex:root", "codex:a", "subagent"), ("codex:root", "codex:b", "subagent")])
    conn.execute("INSERT INTO messages(uid, session_id, seq, kind, direction, author, author_kind, text) "
                 "VALUES ('m0', 'codex:a', 0, 'agent', 'in', '/root/b', 'model', 'here is the evidence')")
    conn.execute("INSERT INTO messages(uid, session_id, seq, kind, direction, author, author_kind, text, model, "
                 "provider, link_session) VALUES ('m1', 'codex:a', 1, 'agent', 'in', '/root', 'model', 'go', "
                 "'gpt-5.6-sol', 'openai', 'codex:a')")
    CodexSource()._attribute_agent_messages(conn)
    got = {r[0]: (r[1], r[2]) for r in conn.execute("SELECT uid, model, link_session FROM messages")}
    assert got["m0"] == ("gpt-5.6-luna", "codex:b")
    assert got["m1"] == ("gpt-6.1-sol", "codex:root")


def test_codex_phase_decides_final_answer(env):
    conn, archive, tmp = env
    tid = "01a00000-0000-7000-8000-000000000002"
    rel = f"codex/sessions/2026/10/01/rollout-2026-10-01T11-00-00-{tid}.jsonl"

    def say(o, mid, phase, text):
        return {"timestamp": "2026-10-01T11:00:05Z", "ordinal": o, "type": "response_item",
                "payload": {"type": "message", "role": "assistant", "id": mid, "phase": phase,
                            "content": [{"type": "output_text", "text": text}]}}

    write_jsonl(archive.path(rel), [
        {"timestamp": "2026-10-01T11:00:00Z", "ordinal": 0, "type": "session_meta",
         "payload": {"id": tid, "cwd": "/home/x/proj", "originator": "codex-tui", "source": "cli"}},
        {"timestamp": "2026-10-01T11:00:01Z", "ordinal": 1, "type": "response_item",
         "payload": {"type": "message", "role": "user", "id": "u1",
                     "content": [{"type": "input_text", "text": "Run the smoke test"}]}},
        say(2, "c1", "commentary", "Running the smoke test now."),
        # A sub-agent reports in mid-turn; the commentary before it is still not an answer.
        {"timestamp": "2026-10-01T11:00:06Z", "ordinal": 3, "type": "response_item",
         "payload": {"type": "agent_message", "id": "am1", "author": "/root/w", "recipient": "/root",
                     "content": [{"type": "input_text", "text": "Message Type: UPDATE\nPayload:\nhalfway"}]}},
        say(4, "c2", "commentary", "Halfway there."),
        say(5, "f1", "final_answer", "All three kinds pass."),
    ])
    index_paths(conn, archive, [CodexSource()], [rel])
    rows = conn.execute("SELECT text, final, tool FROM messages WHERE kind='output' ORDER BY seq").fetchall()
    assert [(r["final"], r["tool"]) for r in rows] == [(0, "commentary"), (0, "commentary"), (1, None)]


def test_t3_threads_sharing_a_native_session_show_once(env):
    """Repeated T3 copies of one provider session collapse to one; a thread that
    continued with prompts of its own stays visible."""
    import orjson

    from agent_replay.sessions.indexer import Indexer
    from agent_replay.sessions.sources.t3 import T3Source

    conn, archive, tmp = env
    prompts = {"t3:a1": ["make a plan", "go on"], "t3:a2": ["make a plan", "go on"],
               "t3:b": ["something else entirely"], "codex:x": ["make a plan"]}
    for i, (sid, ps) in enumerate(prompts.items()):
        src = sid.split(":")[0]
        counts = {"user": len(ps), "output": len(ps)}
        extra = {"native_sessions": ["codex:x"]} if src == "t3" else {}
        conn.execute("INSERT INTO sessions(id, source, n_messages, counts, extra, hidden, started_at) "
                     "VALUES (?,?,?,?,?,0,?)", (sid, src, 2 * len(ps), orjson.dumps(counts).decode(),
                                                orjson.dumps(extra).decode(), float(i)))
        for j, p in enumerate(ps):
            conn.execute("INSERT INTO messages(uid, session_id, seq, kind, author_kind, text) "
                         "VALUES (?,?,?,'user','human',?)", (f"{sid}#{j}", sid, j, p))
    # A link left by an earlier choice of shown copy is cleared.
    conn.execute("INSERT INTO links(src, dst, kind) VALUES ('t3:a2', 'codex:x', 'mirror')")
    T3Source().finalize(Indexer(conn, archive, []))
    hidden = dict(conn.execute("SELECT id, hidden FROM sessions").fetchall())
    assert hidden == {"t3:a1": 0, "t3:a2": 1, "t3:b": 0, "codex:x": 1}
    links = {tuple(r) for r in conn.execute("SELECT src, dst FROM links WHERE kind='mirror'")}
    assert links == {("t3:a1", "t3:a2"), ("t3:a1", "codex:x")}


def test_t3_never_links_to_a_provider_transcript_that_is_not_indexed(env):
    import orjson

    from agent_replay.sessions.indexer import Indexer
    from agent_replay.sessions.sources.t3 import T3Source

    conn, archive, tmp = env
    conn.execute("INSERT INTO sessions(id, source, n_messages, counts, extra, hidden) VALUES "
                 "('t3:a', 't3', 4, ?, ?, 0)", (orjson.dumps({"user": 2, "output": 2}).decode(),
                                                 orjson.dumps({"native_sessions": ["claude:gone"]}).decode()))
    conn.execute("INSERT INTO links(src, dst, kind) VALUES ('t3:a', 'claude:gone', 'mirror')")
    T3Source().finalize(Indexer(conn, archive, []))
    assert conn.execute("SELECT count(*) FROM links WHERE kind='mirror'").fetchone()[0] == 0
    assert conn.execute("SELECT hidden FROM sessions WHERE id='t3:a'").fetchone()[0] == 0
