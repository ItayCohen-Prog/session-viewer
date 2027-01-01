"""Synthetic archive ingestion, signal attribution and eval extraction."""

import json
from contextlib import closing

import pytest
from conftest import index_paths, write_jsonl

from agent_replay.evals import extract_task
from agent_replay.index import Index
from agent_replay.mining import mine_index, mine_session
from agent_replay.sessions.sources.codex import CodexSource
from agent_replay.sessions.sources.grok_cli import GrokCliSource
from agent_replay.sessions.sources.hermes import HermesSource
from agent_replay.sessions.sources.opencode import OpenCodeSource
from agent_replay.sessions.sources.t3 import T3Source
from agent_replay.sessions.sources.vscode import VSCodeSource


def test_silent_nonzero_exits_survive_t3_import(env):
    conn, archive, tmp = env
    rel = "t3/threads/fixture-silent.jsonl"
    items = [
        ("user_message", {"text": "Verify readiness."}),
        ("command_execution", {"input": "test -f build/ready", "output": "", "exitCode": 1}),
        ("command_execution", {"input": "retry", "exitCode": 2}),
        ("command_execution", {"input": "true", "output": "", "exitCode": 0}),
        ("assistant_message", {"text": "Done."}),
    ]
    write_jsonl(
        archive.path(rel),
        [
            {"rec": "thread", "thread_id": "fixture-silent"},
            *[
                {"rec": "item", "id": f"item-{i}", "ordinal": i, "type": typ, "p": p}
                for i, (typ, p) in enumerate(items)
            ],
        ],
    )
    index_paths(conn, archive, [T3Source()], [rel])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"tool_error": 2}
        assert [h.evidence for h in report.sessions[0].hits] == ["[exit 1]", "[exit 2]"]


def test_error_flags_survive_parsers_even_with_empty_output(env):
    from agent_replay.sessions.sources.cursor import CursorSource
    from agent_replay.sessions.sources.gemini import GeminiSource

    conn, archive, tmp = env
    paths = []

    def write(path, rows):
        write_jsonl(archive.path(path), rows)
        paths.append(path)

    for failed in (True, False):
        name = "fixture-bad" if failed else "fixture-good"
        status = "error" if failed else "success"
        prompt = f"Check {name}"
        write(
            f"gemini/tmp/fixture/chats/{name}.json",
            [
                {
                    "sessionId": name,
                    "messages": [
                        {"type": "user", "content": prompt},
                        {"type": "gemini", "toolCalls": [{"name": "lint", "status": status}]},
                        {"type": "gemini", "content": "Done."},
                    ],
                }
            ],
        )
        write(
            f"cursor/sdk/{name}.jsonl",
            [
                {"rec": "agent", "name": name},
                {"rec": "run", "run_id": "r", "prompt": f"<user_query>{prompt}</user_query>"},
                {
                    "rec": "item",
                    "run_id": "r",
                    "seq": 1,
                    "type": "tool",
                    "name": "lint",
                    "result": {
                        "status": status,
                        "value": {"stdout": ""},
                        "error": "command failed" if failed else None,
                    },
                },
                {"rec": "item", "run_id": "r", "seq": 2, "type": "text", "text": "Done."},
            ],
        )
        items = [
            ("user_message", {"text": prompt}),
            (
                "dynamic_tool",
                {
                    "toolName": "lint",
                    "output": {"isError": failed, "content": [{"type": "text", "text": "diagnostic"}]},
                },
            ),
            ("assistant_message", {"text": "Done."}),
        ]
        write(
            f"t3/threads/{name}.jsonl",
            [
                {"rec": "thread", "thread_id": name},
                *[
                    {"rec": "item", "id": f"item-{i}", "ordinal": i, "type": typ, "p": p}
                    for i, (typ, p) in enumerate(items)
                ],
            ],
        )
    index_paths(conn, archive, [T3Source(), CursorSource(), GeminiSource()], paths)
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.sessions_scanned == 6 and report.by_category == {"tool_error": 3}
        assert {s.source for s in report.sessions} == {"cursor", "t3", "gemini"}
        for session in report.sessions:
            (hit,) = session.hits
            assert hit.evidence.startswith("[error]") and hit.prompt_seq == 0
            assert extract_task(idx, session.session_id, seq=hit.seq).prompt == "Check fixture-bad"


def test_cursor_error_markers_preserve_nonempty_result_diagnostics(env):
    from agent_replay.sessions.sources.cursor import CursorSource

    conn, archive, tmp = env
    path = "cursor/sdk/fixture-diagnostics.jsonl"
    payloads = [
        {"content": [{"type": "text", "text": "Permission denied"}]},
        "1 failed",
        {"stderr": "No such file"},
    ]
    write_jsonl(
        archive.path(path),
        [
            {"rec": "agent", "name": "fixture"},
            {"rec": "run", "run_id": "r", "prompt": "<user_query>Test import</user_query>"},
            *[
                {
                    "rec": "item",
                    "run_id": "r",
                    "seq": i,
                    "type": "tool",
                    "name": "lint",
                    "result": {"status": "failed", "value": payload},
                }
                for i, payload in enumerate(payloads)
            ],
            {"rec": "item", "run_id": "r", "seq": 3, "type": "text", "text": "Done."},
        ],
    )
    index_paths(conn, archive, [CursorSource()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {
            "tool_error": 3,
            "permission_denied": 1,
            "test_failure": 1,
            "missing_path": 1,
        }
        logs = [
            row["text"]
            for row in idx.messages("cursor-sdk:fixture-diagnostics")
            if row["kind"] == "tool_result"
        ]
        assert len(logs) == 3
        for raw, diagnostic in zip(logs, ("Permission denied", "1 failed", "No such file"), strict=True):
            assert raw.startswith("[failed]") and diagnostic in raw


def test_exported_item_status_reaches_replay_without_a_nested_error(env):
    import sqlite3

    from agent_replay.sessions.sources.cursor import CursorSource

    conn, archive, tmp = env
    paths = []
    with closing(sqlite3.connect(":memory:")) as events:
        events.execute("CREATE TABLE run_events(run_id,seq,created_at,payload_json)")
        for status in ("failed", "completed"):
            prompt = f"Verify {status} case"
            rows = [
                {"type": "tool_call", "call_id": "c", "name": "read", "status": "running"},
                {
                    "type": "tool_call",
                    "call_id": "c",
                    "name": "read",
                    "status": status,
                    "result": {"stdout": "diagnostic"},
                },
                {"type": "tool_call", "call_id": "d", "name": "lint", "status": status},
                {"type": "assistant", "message": {"content": "Done."}},
            ]
            for seq, message in enumerate(rows):
                events.execute(
                    "INSERT INTO run_events VALUES (?,?,?,?)",
                    (status, seq, None, json.dumps({"message": message})),
                )
            records = CursorSource._sdk_run_records(
                events, {"run_id": status, "status": "FINISHED"}, f"<user_query>{prompt}</user_query>"
            )
            rel = f"cursor/sdk/fixture-{status}.jsonl"
            paths.append(rel)
            write_jsonl(
                archive.path(rel),
                [{"rec": "agent", "name": "fixture"}, *(json.loads(r) for r in records)],
            )
            rel = f"t3/threads/fixture-{status}.jsonl"
            paths.append(rel)
            items = [
                ("user_message", {"text": prompt}),
                ("dynamic_tool", {"toolName": "lint", "output": "diagnostic"}),
                ("command_execution", {"input": "verify"}),
                ("assistant_message", {"text": "Done."}),
            ]
            write_jsonl(
                archive.path(rel),
                [
                    {"rec": "thread", "thread_id": f"fixture-{status}"},
                    *[
                        {
                            "rec": "item",
                            "id": f"item-{i}",
                            "ordinal": i,
                            "type": typ,
                            "p": p,
                            "status": status if i in (1, 2) else "completed",
                        }
                        for i, (typ, p) in enumerate(items)
                    ],
                ],
            )
    index_paths(conn, archive, [CursorSource(), T3Source()], paths)
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.sessions_scanned == 4 and report.by_category == {"tool_error": 2}
        for session in report.sessions:
            assert session.session_id.endswith("fixture-failed")
            assert [h.evidence for h in session.hits] == ["[failed] diagnostic", "[failed]"]


def test_gemini_notice_severity_is_not_inferred_from_its_title(env):
    from agent_replay.sessions.sources.gemini import GeminiSource

    conn, archive, tmp = env
    rel = "gemini/tmp/fixture/chats/session-test-00000002.json"
    messages = [
        {"type": "user", "content": "Run analysis"},
        {"type": "info", "content": "Provider unavailable"},
        {"type": "warning", "content": "Provider unavailable"},
        {"type": "error", "content": "Provider unavailable"},
        {"type": "gemini", "content": "Done."},
    ]
    write_jsonl(archive.path(rel), [{"sessionId": "fixture", "messages": messages}])
    index_paths(conn, archive, [GeminiSource()], [rel])
    with closing(Index.open(tmp / "index.db")) as idx:
        (hit,) = mine_index(idx).sessions[0].hits
        assert (hit.category, hit.seq, hit.evidence) == ("api_error", 3, "Provider unavailable")


def test_recovered_errors_keep_their_provider_or_tool_attribution(env):
    from test_parsers import SID, _claude_main

    from agent_replay.sessions.sources.claude import ClaudeSource
    from agent_replay.sessions.sources.gemini import GeminiSource

    conn, archive, tmp = env
    message = "Service unavailable"
    claude = f"claude-code/projects/-home-x-proj/{SID}.jsonl"
    rows = _claude_main()
    rows[4]["isApiErrorMessage"] = True
    rows[4]["message"]["content"][0]["text"] = message
    write_jsonl(archive.path(claude), rows)
    gemini = "gemini/tmp/fixture/chats/session-test-00000004.json"
    call = {"name": "search", "result": [{"functionResponse": {"response": {"error": message}}}]}
    write_jsonl(
        archive.path(gemini),
        [
            {
                "sessionId": "fixture",
                "messages": [
                    {"type": "user", "content": "Search"},
                    {"type": "gemini", "toolCalls": [call]},
                    {"type": "gemini", "content": "Done."},
                ],
            }
        ],
    )
    tid = "aaaa0000-0000-7000-8000-000000000005"
    codex = f"codex/sessions/2026/10/01/rollout-2026-10-01T10-00-00-{tid}.jsonl"
    write_jsonl(
        archive.path(codex),
        [
            {"type": "session_meta", "payload": {"id": tid}},
            {"type": "event_msg", "payload": {"type": "user_message", "message": "Check"}},
            {"type": "event_msg", "payload": {"type": "error", "message": message}},
            {"type": "event_msg", "payload": {"type": "agent_message", "message": "Done."}},
        ],
    )
    index_paths(conn, archive, [ClaudeSource(), GeminiSource(), CodexSource()], [claude, gemini, codex])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.by_category == {"api_error": 2, "tool_error": 1}
        assert {s.source for s in report.sessions} == {"gemini", "codex", "claude-code"}
        for session in report.sessions:
            (hit,) = session.hits
            assert message in hit.evidence and hit.prompt_seq == 0
            assert hit.category == ("tool_error" if session.source == "gemini" else "api_error")


def test_codex_failures_survive_structured_and_serialized_outputs(env):
    conn, archive, tmp = env
    tid = "aaaa0000-0000-7000-8000-000000000007"
    rel = f"codex/sessions/2026/10/01/rollout-2026-10-01T10-00-00-{tid}.jsonl"
    results = [
        {"output": "lint diagnostics", "metadata": {"exit_code": 1, "duration_seconds": 0.01}},
        {"output": "lint diagnostics", "exit_code": 2},
        {"stdout": "", "stderr": "lint diagnostics", "exitCode": -9},
        {"content": "lint diagnostics", "isError": True},
        {"content": "lint diagnostics", "is_error": True},
        {"content": "lint diagnostics", "status": "failed"},
        {"content": "lint diagnostics", "isError": False},
        {"content": "lint diagnostics", "status": "completed"},
        {"output": "lint diagnostics", "logs": [{"isError": True, "status": "failed"}]},
        {"output": "lint diagnostics", "metadata": {"exit_code": 0}},
        {"output": "lint diagnostics", "exitCode": "0"},
    ]
    rows = [
        {"type": "session_meta", "payload": {"id": tid}},
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Check lint"}],
            },
        },
    ]
    for i, out in enumerate(results + [json.dumps(r) for r in results]):
        rows.append(
            {
                "type": "response_item",
                "payload": {"type": "function_call_output", "call_id": f"c{i}", "output": out},
            }
        )
    rows.append(
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Done"}],
            },
        }
    )
    write_jsonl(archive.path(rel), rows)
    index_paths(conn, archive, [CodexSource()], [rel])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"tool_error": 12}
        hits = report.sessions[0].hits
        assert [h.seq for h in hits] == [base + i for base in (0, len(results)) for i in range(1, 7)]
        assert all("lint diagnostics" in h.evidence for h in hits)
        assert all(
            h.evidence.startswith(f"[exit {code}]") for h, code in zip(hits[:3], [1, 2, -9], strict=True)
        )


def test_cursor_sdk_expired_run_keeps_partial_text_without_completing_the_turn(env):
    from agent_replay.sessions.sources.cursor import CursorSource

    conn, archive, tmp = env
    rel = "cursor/sdk/expired.jsonl"
    write_jsonl(
        archive.path(rel),
        [
            {"rec": "agent", "name": "expired"},
            {
                "rec": "run",
                "run_id": "r",
                "prompt": "<user_query>Explain the failure</user_query>",
                "status": "EXPIRED",
                "model": "original",
            },
            {"rec": "item", "seq": 1, "run_id": "r", "type": "text", "text": "I will inspect"},
            {"rec": "item", "seq": 2, "run_id": "r", "type": "status", "status": "EXPIRED"},
        ],
    )
    index_paths(conn, archive, [CursorSource()], [rel])
    with closing(Index.open(tmp / "index.db")) as idx:
        assert mine_index(idx).hit_counts == {"turn_aborted": 1, "incomplete": 1}
        assert (
            idx.conn.execute("SELECT text FROM messages WHERE kind='output' AND final=0").fetchone()[0]
            == "I will inspect"
        )


@pytest.mark.parametrize("status_fields", [{"status": "failed"}, {"isError": True, "content": "result"}])
def test_successful_claude_command_preserves_json_file_contents(env, status_fields):
    from test_parsers import SID, _claude_main

    from agent_replay.sessions.sources.claude import ClaudeSource

    conn, archive, tmp = env
    path = f"claude-code/projects/-home-x-proj/{SID}.jsonl"
    raw = json.dumps(
        {
            **status_fields,
            "text": "Old build failed",
            "buildNumber": "52",
            "branch": "fixture",
            "log": "Important diagnostic evidence",
        }
    )
    rows = _claude_main()
    rows[2]["message"]["content"][0].update(name="Bash", input={"command": "cat build.json"})
    rows[3]["message"]["content"][0].update(content=raw, is_error=False)
    rows[3]["toolUseResult"] = {"exitCode": 0, "stdout": raw}
    write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [ClaudeSource()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        (result,) = idx.conn.execute("SELECT text,text_len,tool FROM messages WHERE kind='tool_result'")
        assert tuple(result) == (raw, len(raw), None)
        assert not mine_index(idx).hit_counts


@pytest.mark.parametrize("legacy", [True, False])
def test_successful_t3_commands_keep_json_stdout_as_display_text(env, legacy):
    conn, archive, tmp = env
    rel = "t3/threads/report-file.jsonl"
    command = {"command": "cat report.json"}
    raw = json.dumps({"status": "failed", "content": "file contents", "log": "extra evidence", "id": 77})
    rows = [{"rec": "thread", "thread_id": "report-file"}]
    if legacy:
        rows.extend(
            [
                {
                    "rec": "legacy_message",
                    "message_id": "u",
                    "role": "user",
                    "text": "Read a file",
                    "sequence": 0,
                },
                {
                    "rec": "legacy_activity",
                    "kind": "tool.completed",
                    "activity_id": "t",
                    "sequence": 1,
                    "payload": {
                        "itemType": "tool",
                        "status": "completed",
                        "data": {"toolName": "Bash", "input": command, "result": raw},
                    },
                },
                {
                    "rec": "legacy_message",
                    "message_id": "a",
                    "role": "assistant",
                    "text": "Done",
                    "sequence": 2,
                },
            ]
        )
    else:
        rows.extend(
            [
                {
                    "rec": "item",
                    "id": "u",
                    "type": "user_message",
                    "ordinal": 0,
                    "p": {"text": "Read a file"},
                },
                {
                    "rec": "item",
                    "id": "t",
                    "type": "dynamic_tool",
                    "ordinal": 1,
                    "status": "completed",
                    "p": {"toolName": "Bash", "input": command, "output": raw},
                },
                {
                    "rec": "item",
                    "id": "a",
                    "type": "assistant_message",
                    "ordinal": 2,
                    "p": {"text": "Done"},
                },
            ]
        )
    write_jsonl(archive.path(rel), rows)
    index_paths(conn, archive, [T3Source()], [rel])
    with closing(Index.open(tmp / "index.db")) as idx:
        (result,) = idx.conn.execute("SELECT text,text_len FROM messages WHERE kind='tool_result'")
        assert tuple(result) == (raw, len(raw))
        assert not mine_index(idx).hit_counts


@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("shape", ["native", "text", "error", "stderr"])
def test_multiline_diagnostics_survive_encoding_before_mining_and_masking(env, serialized, shape):
    from agent_replay.sessions.sources.cursor import CursorSource, _compact_bubble

    conn, archive, tmp = env
    tid = "aaaa0000-0000-7000-8000-000000000009"
    codex = f"codex/sessions/2026/10/01/rollout-2026-10-01T10-00-00-{tid}.jsonl"
    cursor = "cursor/ide/diagnostic.jsonl"
    t3 = "t3/threads/diagnostic.jsonl"
    diagnostic = "go test ./...\n--- FAIL: TestFloor (0.00s)\n    floor_test.go:42: got -5, want 0\nFAIL\nexit status 1\nAPI_KEY=fixture-private"

    def encode(value):
        value = {
            "native": value,
            "text": {"is_error": True, "text": diagnostic},
            "error": {"status": "failed", "error": diagnostic},
            "stderr": {"exitCode": 1, "text": diagnostic, "stderr": "coverage report omitted"},
        }[shape]
        return json.dumps(value) if serialized else value

    output = encode({"output": diagnostic, "metadata": {"exit_code": 1, "duration_seconds": 0.3}})
    write_jsonl(
        archive.path(codex),
        [
            {"type": "session_meta", "payload": {"id": tid}},
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Fix floor"}],
                },
            },
            {
                "type": "response_item",
                "payload": {"type": "function_call_output", "call_id": "c", "output": output},
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Done"}],
                },
            },
        ],
    )
    write_jsonl(
        archive.path(cursor),
        [
            {"rec": "composer", "id": "diagnostic"},
            _compact_bubble({"type": 1, "bubbleId": "u", "text": "Fix floor"}),
            _compact_bubble(
                {
                    "type": 2,
                    "bubbleId": "t",
                    "toolFormerData": {
                        "name": "Task",
                        "result": encode({"status": "failed", "value": {"stdout": diagnostic}}),
                    },
                }
            ),
            _compact_bubble({"type": 2, "bubbleId": "a", "text": "Done"}),
        ],
    )
    write_jsonl(
        archive.path(t3),
        [
            {"rec": "thread", "thread_id": "diagnostic"},
            {"rec": "item", "id": "u", "ordinal": 1, "type": "user_message", "p": {"text": "Fix floor"}},
            {
                "rec": "item",
                "id": "t",
                "ordinal": 2,
                "type": "dynamic_tool",
                "p": {
                    "toolName": "mcp__tests",
                    "output": encode({"isError": True, "content": diagnostic}),
                },
            },
            {"rec": "item", "id": "a", "ordinal": 3, "type": "assistant_message", "p": {"text": "Done"}},
        ],
    )
    index_paths(conn, archive, [CodexSource(), CursorSource(), T3Source()], [codex, cursor, t3])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"test_failure": 3, "tool_error": 3}
        for session in report.sessions:
            task = extract_task(idx, session.session_id, seq=session.hits[0].seq)
            assert "test_failure" in task.categories
            for hit in session.hits:
                assert "TestFloor" in hit.evidence and "fixture-private" not in hit.evidence
                if shape == "stderr":
                    assert "coverage report omitted" in hit.evidence
        if serialized:
            assert (
                output
                in idx.conn.execute(
                    "SELECT text FROM messages WHERE kind='tool_result' AND session_id=?",
                    ("codex:" + tid,),
                ).fetchone()[0]
            )


@pytest.mark.parametrize("serialized", [True, False])
def test_separate_error_stream_keeps_main_output_and_test_failure(env, serialized):
    from test_parsers import SID, _claude_main

    from agent_replay.sessions.sources.claude import ClaudeSource
    from agent_replay.sessions.sources.gemini import GeminiSource

    conn, archive, tmp = env
    paths = []

    def write(rel, rows):
        paths.append(rel)
        write_jsonl(archive.path(rel), rows)

    output = "checking coupon"
    stderr = "go test ./...\n--- FAIL: TestCoupon (0.00s)\nFAIL\nexit status 1"

    def result(key):
        data = {"status": "failed", key: output, "stderr": stderr}
        return json.dumps(data) if serialized else data

    rows = _claude_main()
    rows[2]["message"]["content"][0].update(name="Bash", input={"command": "go test ./..."})
    rows[3]["message"]["content"][0].update(content=output, is_error=True)
    rows[3]["toolUseResult"] = {"exitCode": 1, "stdout": output, "stderr": stderr}
    write(f"claude-code/projects/-home-x-proj/{SID}.jsonl", rows)
    call = {
        "name": "run_shell_command",
        "result": [{"functionResponse": {"response": result("output")}}],
    }
    write(
        "gemini/tmp/fixture/chats/session-test-00000010.json",
        [
            {
                "sessionId": "fixture",
                "messages": [
                    {"type": "user", "content": "Check coupons"},
                    {"type": "gemini", "toolCalls": [call]},
                    {"type": "gemini", "content": "Done."},
                ],
            }
        ],
    )
    for name in ("Agent", "mcp"):
        write(
            f"t3/threads/{name}.jsonl",
            [
                {"rec": "thread", "thread_id": name},
                {
                    "rec": "legacy_message",
                    "message_id": "u",
                    "role": "user",
                    "text": "Check coupons",
                    "sequence": 0,
                },
                {
                    "rec": "legacy_activity",
                    "kind": "tool.completed",
                    "activity_id": "t",
                    "sequence": 1,
                    "payload": {
                        "itemType": "tool" if name == "Agent" else "mcp_tool_call",
                        "data": {
                            "toolName": name,
                            "input": {"prompt": "Run tests"},
                            "result": result("content"),
                        },
                    },
                },
                {
                    "rec": "legacy_message",
                    "message_id": "a",
                    "role": "assistant",
                    "text": "Done",
                    "sequence": 2,
                },
            ],
        )
    index_paths(conn, archive, [ClaudeSource(), GeminiSource(), T3Source()], paths)
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"tool_error": 4, "test_failure": 4}
        for session in report.sessions:
            assert "test_failure" in extract_task(idx, session.session_id).categories
            for hit in session.hits:
                assert output in hit.evidence and "TestCoupon" in hit.evidence


@pytest.mark.parametrize("kind", ["command_execution", "dynamic_tool"])
def test_t3_completed_wrapper_keeps_structured_failure_flags(env, kind):
    conn, archive, tmp = env
    path = "t3/threads/flags.jsonl"
    rows = [
        {"rec": "thread", "thread_id": "flags"},
        {"rec": "item", "id": "u", "type": "user_message", "ordinal": 0, "p": {"text": "Run checks"}},
    ]
    flags = [
        {"isError": True},
        {"is_error": True},
        {"exitCode": 1},
        {"status": "failed"},
        {"status": "completed", "isError": False, "exitCode": 0},
    ]
    for n, flag in enumerate(flags, 1):
        rows.append(
            {
                "rec": "item",
                "id": str(n),
                "type": kind,
                "status": "completed",
                "ordinal": n,
                "p": {
                    "input": "check",
                    "toolName": "check",
                    "output": {**flag, "content": "diagnostic"},
                },
            }
        )
    rows.append(
        {"rec": "item", "id": "a", "type": "assistant_message", "ordinal": 6, "p": {"text": "Done"}}
    )
    write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [T3Source()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"tool_error": 4}
        assert all("diagnostic" in hit.evidence for hit in report.sessions[0].hits)


@pytest.mark.parametrize("echo", [True, False])
def test_gemini_can_split_stdout_and_stderr_between_response_and_display(env, echo):
    from agent_replay.sessions.sources.gemini import GeminiSource

    conn, archive, tmp = env
    rel = "gemini/tmp/fixture/chats/session-test-00000011.json"
    output = "checking coupon"
    display = {"stderr": "go test ./...\n--- FAIL: TestCoupon (0.00s)\nFAIL\nexit status 1"}
    if echo:
        display["stdout"] = output
    call = {
        "name": "run_shell_command",
        "status": "error",
        "result": [{"functionResponse": {"response": {"output": output}}}],
        "resultDisplay": display,
    }
    write_jsonl(
        archive.path(rel),
        [
            {
                "sessionId": "fixture",
                "messages": [
                    {"type": "user", "content": "Check coupons"},
                    {"type": "gemini", "toolCalls": [call]},
                    {"type": "gemini", "content": "Done."},
                ],
            }
        ],
    )
    index_paths(conn, archive, [GeminiSource()], [rel])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"tool_error": 1, "test_failure": 1}
        assert "test_failure" in extract_task(idx, "gemini:fixture").categories
        for hit in report.sessions[0].hits:
            assert hit.evidence.count(output) == 1 and "TestCoupon" in hit.evidence


def test_cursor_streamed_tool_updates_retain_diagnostics_from_earlier_events(env):
    import sqlite3

    from agent_replay.sessions.sources.cursor import CursorSource, _compact_bubble

    conn, archive, tmp = env
    calls = [
        [{"status": "failed"}, {"result": {"stdout": "diagnostic"}}],
        [{"error": "Permission denied"}],
        [{"isError": True}, {"status": None, "result": "details"}],
        [{"metadata": {"exitCode": 2}}, {"result": {"stdout": "log"}}],
        [{"result": {"value": {"stderr": "1 failed"}}}, {"result": {"value": {"stdout": "latest"}}}],
        [{"stderr": "No such file"}, {"stdout": "details"}],
        [{"status": "running"}, {"status": "completed", "is_error": False, "exitCode": 0}],
    ]
    with closing(sqlite3.connect(":memory:")) as events:
        events.execute("CREATE TABLE run_events(run_id,seq,created_at,payload_json)")
        updates = [
            {"type": "tool_call", "name": "lint", "call_id": str(i), **event}
            for i, call in enumerate(calls)
            for event in call
        ]
        updates.append({"type": "assistant", "message": {"content": "Done."}})
        events.executemany(
            "INSERT INTO run_events VALUES ('r',?,NULL,?)",
            [(seq, json.dumps({"message": m})) for seq, m in enumerate(updates)],
        )
        records = CursorSource._sdk_run_records(
            events, {"run_id": "r", "status": "FINISHED"}, "<user_query>Check</user_query>"
        )
    rel = "cursor/sdk/streamed.jsonl"
    write_jsonl(
        archive.path(rel), [{"rec": "agent", "name": "fixture"}, *(json.loads(r) for r in records)]
    )
    index_paths(conn, archive, [CursorSource()], [rel])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {
            "tool_error": 4,
            "permission_denied": 1,
            "test_failure": 1,
            "missing_path": 1,
        }
        logs = [m["text"] for m in idx.messages("cursor-sdk:streamed") if m["kind"] == "tool_result"]
        assert len(logs) == 6
        assert logs[0] == "[failed] diagnostic"
        assert logs[1] == "[error] Permission denied"
        assert logs[3].startswith("[exit 2]")
        assert "latest" in logs[4] and "1 failed" in logs[4]

    flags = {"is_error": True, "exitCode": 1}
    tool = _compact_bubble({"toolFormerData": {"name": "lint", **flags}})["tool"]
    assert flags.items() <= tool.items()


@pytest.mark.parametrize("prompt", [None, "<user_query>Review the build</user_query>"])
@pytest.mark.parametrize("code", [None, "BAD_MODEL"])
def test_cursor_sdk_terminal_error_takes_precedence_over_finished(env, prompt, code):
    import sqlite3

    from agent_replay.sessions.sources.cursor import CursorSource

    conn, archive, tmp = env
    with closing(sqlite3.connect(":memory:")) as events:
        events.execute("CREATE TABLE run_events(run_id,seq,created_at,payload_json)")
        records = CursorSource._sdk_run_records(
            events, {"run_id": "r", "status": "FINISHED", "error_code": code}, prompt
        )
    path = "cursor/sdk/finished.jsonl"
    write_jsonl(
        archive.path(path),
        [
            {"rec": "agent", "name": "fixture"},
            {
                "rec": "run",
                "run_id": "prev",
                "prompt": "<user_query>Previous task</user_query>",
                "status": "FINISHED",
            },
            {"rec": "item", "run_id": "prev", "type": "text", "seq": 1, "text": "Done."},
            *(json.loads(r) for r in records),
        ],
    )
    index_paths(conn, archive, [CursorSource()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == ({"turn_aborted": 1} if code else {}) | (
            {"incomplete": 1} if prompt else {}
        )
        if code:
            (abort,) = [h for h in report.sessions[0].hits if h.category == "turn_aborted"]
            assert code in abort.evidence and abort.prompt_seq == (2 if prompt else None)
            if not prompt:
                with pytest.raises(ValueError, match="recorded request"):
                    extract_task(idx, abort.session_id)


@pytest.mark.parametrize("recover", [True, False])
def test_native_interruptions_end_an_unphased_progress_answer_across_collectors(env, recover):
    from test_parsers import SID, _claude_main

    from agent_replay.sessions.sources.claude import ClaudeSource
    from agent_replay.sessions.sources.cursor import CursorSource

    conn, archive, tmp = env
    tid = "aaaa0000-0000-7000-8000-000000000026"
    codex = f"codex/sessions/2026/10/01/rollout-2026-10-01T10-00-00-{tid}.jsonl"
    claude = f"claude-code/projects/-home-x-proj/{SID}.jsonl"
    cursor = "cursor/projects/proj/agent-transcripts/agent-xyz/agent-xyz.jsonl"
    request = "Please run the tests"
    progress = "I will check the build."
    answer = "The tests pass."

    def codex_event(kind, message=None):
        return {"type": "event_msg", "payload": {"type": kind, "message": message}}

    rows = _claude_main()
    rows[0]["message"]["content"] = request
    rows[1]["message"].update(
        stop_reason="tool_use",
        content=[
            {"type": "text", "text": progress},
            {"type": "tool_use", "name": "Bash", "id": "shell", "input": {"command": "pytest"}},
        ],
    )
    rows[3]["message"]["content"] = "[Request interrupted by user for tool use]"
    rows[3].pop("toolUseResult")
    rows[4]["message"]["content"] = [{"type": "text", "text": answer}]
    write_jsonl(archive.path(claude), [rows[0], rows[1]])
    write_jsonl(
        archive.path(codex),
        [
            {"type": "session_meta", "payload": {"id": tid}},
            codex_event("user_message", request),
            codex_event("agent_message", progress),
        ],
    )
    write_jsonl(
        archive.path(cursor),
        [
            {"role": "user", "message": {"content": f"<user_query>{request}</user_query>"}},
            {"role": "assistant", "message": {"content": progress}},
        ],
    )
    sources = [ClaudeSource(), CodexSource(), CursorSource()]
    paths = [claude, codex, cursor]
    index_paths(conn, archive, sources, paths)
    # The stop arrives in the next incremental collection.
    for path, stop, final in [
        (codex, codex_event("turn_aborted"), codex_event("agent_message", answer)),
        (claude, rows[3], rows[4]),
        (
            cursor,
            {"type": "turn_ended", "status": "error", "error": "User aborted request"},
            {"role": "assistant", "message": {"content": answer}},
        ),
    ]:
        write_jsonl(archive.path(path), [stop, final] if recover else [stop], mode="ab")
    index_paths(conn, archive, sources, paths)
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"turn_aborted": 3} | ({} if recover else {"incomplete": 3})
        for session in report.sessions:
            assert [m["final"] for m in idx.messages(session.session_id) if m["kind"] == "output"] == (
                [0, 1] if recover else [0]
            )
            assert extract_task(idx, session.session_id).prompt == request


def test_gemini_success_text_and_file_displays_are_not_failures(env):
    from agent_replay.sessions.sources.gemini import GeminiSource

    conn, archive, tmp = env
    rel = "gemini/tmp/fixture/chats/session-test-00000009.json"
    source = "raise PermissionError('Permission denied')\nraise AssertionError('No such file')\n"
    # Gemini CLI before 0.30 always printed an error line, even when a command succeeded.
    shell = "Command: ls\nDirectory: (root)\nOutput: a.py\nError: {}\nExit Code: {}\nSignal: (none)"
    edit = {
        "fileName": "load.py",
        "fileDiff": "@@ -1 +1 @@\n-" + source,
        "originalContent": source,
        "newContent": source,
    }

    def call(name, output, **extra):
        response = {"functionResponse": {"response": {"output": output}}}
        return {"name": name, "status": "success", "result": [response], **extra}

    calls = [
        call("run_shell_command", shell.format("(none)", 0)),
        call("replace", "Successfully modified file: /p/load.py", resultDisplay=edit),
        call("read_file", "ok", resultDisplay={"summary": "Listed 1 item", "files": ["ENOENT.md"]}),
        call("run_shell_command", shell.format("boom", 2)),
    ]
    write_jsonl(
        archive.path(rel),
        [
            {
                "sessionId": "fixture",
                "messages": [
                    {"type": "user", "content": "Edit"},
                    {"type": "gemini", "toolCalls": calls},
                    {"type": "gemini", "content": "Done."},
                ],
            }
        ],
    )
    index_paths(conn, archive, [GeminiSource()], [rel])
    results = [
        r[0] for r in conn.execute("SELECT text FROM messages WHERE kind='tool_result' ORDER BY seq")
    ]
    assert results[1:3] == ["Successfully modified file: /p/load.py", "ok"]
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"tool_error": 1}
        assert "Error: boom" in report.sessions[0].hits[0].evidence


def _opencode(outcomes):
    rows = [
        {"rec": "session", "id": "s"},
        {"rec": "message", "id": "m", "data": {"role": "assistant", "modelID": "x"}},
    ]
    for i, (kind, text) in enumerate(outcomes):
        state = {"input": {}, "status": "error" if kind == "error" else "completed"}
        state |= {"error": text} if kind == "error" else {"output": text, "metadata": {"exit": kind}}
        part = {"type": "tool", "tool": "bash", "state": state}
        rows.append({"rec": "part", "id": f"p{i}", "message_id": "m", "data": part})
    return "opencode/main/s.jsonl", rows


def _hermes(outcomes):
    rows = [{"rec": "session", "id": "s"}]
    for i, (kind, text) in enumerate(outcomes):
        body = {"error": text} if kind == "error" else {"output": text, "exit_code": kind, "error": None}
        rows.append({"rec": "message", "id": i, "role": "tool", "content": json.dumps(body)})
    return "hermes/local/sessions/s.jsonl", rows


def _grok(outcomes):
    rows = []
    for i, (kind, text) in enumerate(outcomes):
        outcome = {"is_error": True} if kind == "error" else {"exit_code": kind}
        rows.append({"type": "tool_result", "id": str(i), "content": text, **outcome})
    return "grok-cli/p/s/chat_history.jsonl", rows


def _vscode(outcomes):
    parts, results = [], {}
    for i, (kind, text) in enumerate(outcomes):
        part = {"kind": "toolInvocationSerialized", "toolId": "run", "toolCallId": str(i)}
        if kind == "error":
            part["resultDetails"] = {"output": text, "isError": True}
        else:
            part["toolSpecificData"] = {"kind": "terminal", "terminalCommandState": {"exitCode": kind}}
            results[str(i)] = {"content": [{"value": text}]}
        parts.append(part)
    request = {
        "requestId": "r",
        "message": {"text": "Build it."},
        "response": parts,
        "result": {"metadata": {"toolCallResults": results}},
    }
    return "vscode/w/chatSessions/s.json", [{"sessionId": "s", "requests": [request]}]


@pytest.mark.parametrize("archive_of", [_opencode, _hermes, _grok, _vscode])
def test_every_importer_keeps_failures_and_leaves_success_alone(env, archive_of):
    """A dropped status makes a broken session look clean."""
    conn, archive, tmp = env
    outcomes = [("error", "old text not found"), (2, ""), (0, "0 problems"), ("error", "rejected")]
    rel, rows = archive_of(outcomes)
    write_jsonl(archive.path(rel), rows)
    index_paths(
        conn, archive, [OpenCodeSource(), HermesSource(), GrokCliSource(), VSCodeSource()], [rel]
    )
    found = [
        r["text"] for r in conn.execute("SELECT text FROM messages WHERE kind='tool_result' ORDER BY id")
    ]
    assert len(found) == 4
    assert [t.startswith(("[error]", "[exit 2]")) for t in found] == [True, True, False, True]
    idx = Index.open(tmp / "index.db")
    session = conn.execute("SELECT id FROM sessions").fetchone()["id"]
    hits = [h for h in mine_session(idx, session) if h.category.value == "tool_error"]
    assert len(hits) == 3


def test_message_level_errors_and_interruptions_reach_the_report(env):
    """OpenCode and VS Code store these on the message or request, outside any tool call."""
    conn, archive, tmp = env
    rel, rows = _opencode([])
    rows[1]["data"]["error"] = {"name": "APIError", "data": {"message": "overloaded"}}
    stop = {"role": "assistant", "error": {"name": "MessageAbortedError", "data": {}}}
    rows += [{"rec": "part", "id": "p", "message_id": "m", "data": {"type": "text", "text": "So far"}}]
    rows += [{"rec": "message", "id": "m2", "data": stop}]
    write_jsonl(archive.path(rel), rows)
    chat, (state,) = _vscode([])
    asked = state["requests"][0]
    failed = {**asked, "requestId": "r2", "result": {"errorDetails": {"message": "quota"}}}
    state["requests"] = [{**asked, "isCanceled": True}, failed]
    write_jsonl(archive.path(chat), [state])
    index_paths(conn, archive, [OpenCodeSource(), VSCodeSource()], [rel, chat])
    idx = Index.open(tmp / "index.db")
    for session in ("opencode:s", "vscode:s"):
        found = {h.category.value for h in mine_session(idx, session)}
        assert {"api_error", "turn_aborted"} <= found, session
