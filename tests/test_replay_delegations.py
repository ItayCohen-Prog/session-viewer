"""Synthetic archive ingestion, signal attribution and eval extraction."""

import json
from contextlib import closing

import pytest
from conftest import index_paths, write_jsonl

from agent_replay.evals import extract_task
from agent_replay.index import Index
from agent_replay.mining import mine_index
from agent_replay.sessions.sources.t3 import T3Source


def test_incoming_delegation_starts_a_new_turn_but_reply_does_not(env):
    conn, archive, tmp = env
    rel = "t3/threads/fixture-inbound.jsonl"
    items = [
        ("user_message", {"text": "Rename footer"}),
        ("assistant_message", {"text": "Done"}),
        ("user_message", {"text": "Debug billing", "createdBy": "agent", "senderThreadId": "other"}),
        ("user_message", {"text": "Child replied", "createdBy": "agent", "delegatedCompletion": True}),
        ("command_execution", {"input": "lint", "output": "1 failed", "exitCode": 1}),
        ("assistant_message", {"text": "Billing broken"}),
    ]
    write_jsonl(
        archive.path(rel),
        [
            {"rec": "thread", "thread_id": "fixture-inbound"},
            *[
                {"rec": "item", "id": f"item-{i}", "ordinal": i, "type": typ, "p": p}
                for i, (typ, p) in enumerate(items)
            ],
        ],
    )
    index_paths(conn, archive, [T3Source()], [rel])
    with closing(Index.open(tmp / "index.db")) as index:
        report = mine_index(index)
        assert report.by_category == {"test_failure": 1, "tool_error": 1}
        (session,) = report.sessions
        assert {h.prompt_seq for h in session.hits} == {2}
        assert extract_task(index, session.session_id, seq=0).categories == []
        for seq in (2, session.hits[0].seq, None):
            task = extract_task(index, session.session_id, seq=seq)
            assert task.prompt == "Debug billing"
            assert set(task.categories) == set(report.by_category)


def test_cursor_ide_export_preserves_tool_and_delegation_status(env):
    from agent_replay.sessions.sources.cursor import CursorSource, _compact_bubble

    conn, archive, tmp = env
    paths = []
    for status in ("failed", "error", "cancelled", "completed"):
        path = f"cursor/ide/fixture-{status}.jsonl"
        paths.append(path)
        rows = [
            {"type": 1, "text": f"Run {status} example"},
            {
                "type": 2,
                "toolFormerData": {"name": "read", "status": status, "result": {"stdout": "diagnostic"}},
            },
            {"type": 2, "toolFormerData": {"name": "lint", "status": status}},
            {
                "type": 2,
                "toolFormerData": {"name": "Task", "status": status, "result": "child response"},
            },
            {"type": 2, "text": "Done."},
        ]
        write_jsonl(
            archive.path(path),
            [
                {"rec": "composer", "id": f"fixture-{status}"},
                *[_compact_bubble({**row, "bubbleId": f"b{i}"}) for i, row in enumerate(rows)],
            ],
        )
    index_paths(conn, archive, [CursorSource()], paths)
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.sessions_scanned == 4 and report.by_category == {"tool_error": 3}
        for session in report.sessions:
            assert len(session.hits) == 3 and not session.session_id.endswith("completed")
            assert "diagnostic" in session.hits[0].evidence
            assert "child response" in session.hits[-1].evidence


@pytest.mark.parametrize("failed", [True, False])
def test_delegation_outcomes_reach_replay_without_mining_successful_replies(env, failed):
    from test_parsers import SID, _claude_main

    from agent_replay.sessions.sources.claude import ClaudeSource
    from agent_replay.sessions.sources.gemini import GeminiSource

    conn, archive, tmp = env
    # A successful agent can quote the same diagnostic in its report.
    result = "Permission denied"
    status = "failed" if failed else "completed"
    claude = f"claude-code/projects/-home-x-proj/{SID}.jsonl"
    rows = _claude_main()
    rows[3]["toolUseResult"]["status"] = status
    rows[3]["message"]["content"][0].update(is_error=failed, content=result)
    write_jsonl(archive.path(claude), rows)
    gemini = "gemini/tmp/fixture/chats/session-test-00000003.json"
    call = {
        "name": "cli_help",
        "status": "error" if failed else "success",
        "resultDisplay": f"Subagent 'cli_help': {result}",
    }
    write_jsonl(
        archive.path(gemini),
        [
            {
                "sessionId": "fixture",
                "messages": [
                    {"type": "user", "content": "Check the CLI"},
                    {"type": "gemini", "toolCalls": [call]},
                    {"type": "gemini", "content": "Done."},
                ],
            }
        ],
    )
    t3 = "t3/threads/fixture-delegate.jsonl"
    write_jsonl(
        archive.path(t3),
        [
            {"rec": "thread", "thread_id": "fixture-delegate"},
            {
                "rec": "item",
                "id": "u",
                "ordinal": 0,
                "type": "user_message",
                "p": {"text": "Check the CLI"},
            },
            {
                "rec": "item",
                "id": "d",
                "ordinal": 1,
                "type": "subagent",
                "status": status,
                "p": {"prompt": "Investigate", "result": result},
            },
            {
                "rec": "item",
                "id": "a",
                "ordinal": 2,
                "type": "assistant_message",
                "p": {"text": "Done."},
            },
        ],
    )
    index_paths(conn, archive, [ClaudeSource(), GeminiSource(), T3Source()], [claude, gemini, t3])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.sessions_scanned == 3
        assert report.by_category == ({"permission_denied": 3, "tool_error": 3} if failed else {})
        for session in report.sessions:
            assert len(session.hits) == 2
            assert all(h.prompt_seq == 0 and result in h.evidence for h in session.hits)
        assert idx.conn.execute("SELECT count(*) FROM messages WHERE direction='reply'").fetchone()[
            0
        ] == (0 if failed else 3)


def test_legacy_t3_status_survives_a_successful_final_answer(env):
    conn, archive, tmp = env
    rel = "t3/threads/fixture-v1.jsonl"
    tools = [
        {
            "toolName": "Agent",
            "input": {"prompt": "Inspect"},
            "result": {"status": "failed", "content": "diagnostic"},
        },
        {"item": {"tool": "spawn", "prompt": "Inspect", "status": "declined"}},
        {"item": {"tool": "spawn", "prompt": "Inspect", "status": "completed"}},
        {"item": {"status": "failed", "command": "lint", "aggregatedOutput": ""}},
        {
            "toolName": "Agent",
            "input": {"prompt": "Inspect"},
            "result": {"status": "completed", "content": "diagnostic"},
        },
    ]
    kinds = ["tool", "collab_agent_tool_call", "collab_agent_tool_call", "command_execution", "tool"]
    write_jsonl(
        archive.path(rel),
        [
            {"rec": "thread", "thread_id": "fixture-v1"},
            {
                "rec": "legacy_message",
                "message_id": "u",
                "role": "user",
                "text": "Investigate",
                "sequence": 0,
            },
            *[
                {
                    "rec": "legacy_activity",
                    "kind": "tool.completed",
                    "sequence": i,
                    "activity_id": str(i),
                    "payload": {"itemType": kind, "data": data},
                }
                for i, (kind, data) in enumerate(zip(kinds, tools, strict=True), 1)
            ],
            {
                "rec": "legacy_message",
                "message_id": "a",
                "role": "assistant",
                "text": "All done.",
                "sequence": 10,
            },
        ],
    )
    index_paths(conn, archive, [T3Source()], [rel])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.by_category == {"tool_error": 1}
        assert [hit.evidence for hit in report.sessions[0].hits] == [
            "[failed] diagnostic",
            "[error] declined",
            "[failed]",
        ]


@pytest.mark.parametrize("serialized", [True, False])
def test_encoded_tool_failures_and_successful_delegations_have_the_same_outcomes(env, serialized):
    from agent_replay.sessions.sources.cursor import CursorSource, _compact_bubble

    conn, archive, tmp = env
    path = "cursor/ide/encoded.jsonl"
    rows = [{"type": 1, "text": "Check the workspace"}]
    for result in [
        {"status": "failed", "value": {"stdout": "diagnostic"}},
        {"isError": True, "content": "diagnostic"},
        {"is_error": True, "content": "diagnostic"},
        {"exitCode": 1, "value": {"stdout": "diagnostic"}},
        {"status": "completed", "value": {"stdout": "diagnostic"}},
        {"content": "diagnostic", "logs": [{"isError": True}]},
    ]:
        for name in ("Read", "Task"):
            tool = {"name": name, "result": json.dumps(result) if serialized else result}
            rows.append({"type": 2, "toolFormerData": tool})
    rows.append({"type": 2, "text": "Done."})
    write_jsonl(
        archive.path(path),
        [
            {"rec": "composer", "id": "encoded"},
            *[_compact_bubble({**row, "bubbleId": f"b{i}"}) for i, row in enumerate(rows)],
        ],
    )
    index_paths(conn, archive, [CursorSource()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"tool_error": 8}
        assert all("diagnostic" in hit.evidence for hit in report.sessions[0].hits)
        assert (
            idx.conn.execute("SELECT count(*) FROM messages WHERE direction='reply'").fetchone()[0] == 2
        )


@pytest.mark.parametrize("serialized", [True, False])
def test_completed_t3_delegations_still_respect_the_child_exit(env, serialized):
    conn, archive, tmp = env
    path = "t3/threads/children.jsonl"
    rows = [
        {"rec": "thread", "thread_id": "children"},
        {"rec": "item", "id": "u", "type": "user_message", "ordinal": 0, "p": {"text": "Investigate"}},
    ]
    for i, code in enumerate((0, 1, -9), 1):
        result = {"exitCode": code, "content": "No conclusion"}
        rows.append(
            {
                "rec": "item",
                "type": "subagent",
                "id": f"a{i}",
                "ordinal": i,
                "status": "completed",
                "p": {
                    "prompt": "Inspect",
                    "childThreadId": f"c{i}",
                    "result": json.dumps(result) if serialized else result,
                },
            }
        )
    rows.append(
        {"rec": "item", "id": "out", "type": "assistant_message", "ordinal": 4, "p": {"text": "Done"}}
    )
    write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [T3Source()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"tool_error": 2}
        assert [h.evidence.split("]")[0] for h in report.sessions[0].hits] == ["[exit 1", "[exit -9"]
        assert [
            r[0] for r in idx.conn.execute("SELECT link_session FROM messages WHERE direction='reply'")
        ] == ["t3:c1"]


@pytest.mark.parametrize("tool", ["Read", "Task"])
@pytest.mark.parametrize("status", ["completed", "failed"])
def test_cursor_answer_in_same_bubble_as_tool_has_a_separate_identity(env, tool, status):
    from agent_replay.sessions.sources.cursor import CursorSource, _compact_bubble

    conn, archive, tmp = env
    rel = "cursor/ide/combined.jsonl"
    write_jsonl(
        archive.path(rel),
        [
            {"rec": "composer", "id": "combined"},
            _compact_bubble({"type": 1, "bubbleId": "u", "text": "Inspect the file"}),
            _compact_bubble(
                {
                    "type": 2,
                    "bubbleId": "b",
                    "thinking": {"text": "Checking"},
                    "text": "Done!",
                    "toolFormerData": {"name": tool, "status": status, "result": "diagnostic"},
                }
            ),
        ],
    )
    for _ in range(2):
        index_paths(conn, archive, [CursorSource()], [rel])
    with closing(Index.open(tmp / "index.db")) as idx:
        rows = idx.conn.execute("SELECT uid,kind,text,final FROM messages ORDER BY seq").fetchall()
        assert len({r["uid"] for r in rows}) == len(rows) == 5
        assert tuple(rows[-1])[1:] == ("output", "Done!", 1)
        assert mine_index(idx).hit_counts == ({"tool_error": 1} if status == "failed" else {})


@pytest.mark.parametrize("prior", [True, False])
def test_encrypted_codex_delegation_is_a_boundary_without_a_replayable_prompt(env, prior):
    from agent_replay.sessions.segmenter import build_segments
    from agent_replay.sessions.sources.codex import CodexSource

    conn, archive, tmp = env
    tid = "aaaa0000-0000-7000-8000-000000000014"
    path = f"codex/sessions/2026/10/01/rollout-2026-10-01T10-00-00-{tid}.jsonl"
    sid = f"codex:{tid}"
    items = []
    if prior:
        items.extend(
            [
                {
                    "type": "message",
                    "role": "user",
                    "id": "u",
                    "content": [{"type": "input_text", "text": "Fix the math"}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "id": "a",
                    "content": [{"type": "output_text", "text": "The math is fixed."}],
                },
            ]
        )
    raw = "Message Type: NEW_TASK\nTask name: /root/a\nSender: /root\nPayload:\n\n[encrypted]"
    items.extend(
        [
            {
                "type": "agent_message",
                "id": "encrypted",
                "author": "/root",
                "content": [{"type": "input_text", "text": raw}],
            },
            {"type": "function_call_output", "call_id": "run", "output": "[exit 1]\n1 failed"},
            {
                "type": "message",
                "role": "assistant",
                "id": "b",
                "content": [{"type": "output_text", "text": "Independent work."}],
            },
        ]
    )
    write_jsonl(
        archive.path(path),
        [
            {"type": "session_meta", "payload": {"id": tid}},
            *[{"type": "response_item", "payload": row} for row in items],
        ],
    )
    index_paths(conn, archive, [CodexSource()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"test_failure": 1, "tool_error": 1}
        assert all(h.prompt_seq is None for h in report.sessions[0].hits)
        for seq in (None, 2 * int(prior), 2 * int(prior) + 1):
            with pytest.raises(ValueError, match="prompt|recorded request"):
                extract_task(idx, sid, seq=seq)
        if prior:
            assert extract_task(idx, sid, seq=0).prompt == "Fix the math"
    build_segments(conn)
    units = [
        r[0]
        for r in conn.execute(
            "select text from segments where session_id=? and idx>=0 order by idx", (sid,)
        )
    ]
    assert units == (["Fix the math\n\nThe math is fixed."] if prior else []) + ["Independent work."]
