"""Synthetic archive → real parser → task → isolated solver → independent verifier."""

import asyncio
import json
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from conftest import index_paths, write_jsonl
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent_replay.evals import extract_task
from agent_replay.index import Index
from agent_replay.mining import mine_index
from agent_replay.sessions.sources.codex import CodexSource
from agent_replay.sessions.sources.t3 import T3Source

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/replay"


def cli(tmp, *args, status=0):
    result = subprocess.run(
        [sys.executable, "-m", "agent_replay.cli", *map(str, args)],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            **os.environ,
            "AGENT_REPLAY_DB": str(tmp / "index.db"),
            "AGENT_REPLAY_HOME": str(tmp / "ledger"),
        },
    )
    assert result.returncode == status, result.stderr + result.stdout
    if "--endpoint" in args and "--allow-send" not in args:
        assert "--allow-send" in result.stderr
    return result.stdout


async def check_mcp_privacy(tmp, session_id, query, prompt):
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agent_replay.mcp_server"],
        env={**os.environ, "AGENT_REPLAY_DB": str(tmp / "index.db")},
    )
    async with stdio_client(server) as streams, ClientSession(*streams) as client:
        await client.initialize()
        for name, args in [
            ("search_sessions", {"query": query}),
            ("list_failures", {}),
            ("failure_stats", {}),
        ]:
            result = await client.call_tool(name, args)
            assert not result.isError
            assert name == "failure_stats" or session_id in str(result)
            assert prompt not in str(result)
            records = result.structuredContent.get("items", result.structuredContent.get("sessions", []))
            assert all("title" not in record for record in records)


def test_ingest_to_score(env):
    conn, archive, tmp = env
    tid = "aaaa0000-0000-7000-8000-000000000001"
    rel = f"codex/sessions/2026/10/01/rollout-2026-10-01T10-00-00-{tid}.jsonl"
    events = [
        ("session_meta", {"id": tid, "cwd": "/fixture", "source": "cli", "originator": "codex-tui"}),
        (
            "response_item",
            {
                "type": "message",
                "role": "user",
                "id": "m1",
                "content": [{"type": "input_text", "text": "Name the missing CLI command."}],
            },
        ),
        (
            "response_item",
            {"type": "function_call_output", "call_id": "c1", "output": "exit code 1\n1 failed"},
        ),
        *[
            (
                "response_item",
                {
                    "type": "function_call_output",
                    "call_id": f"flag-{flag}",
                    "output": {"isError": flag, "content": "diagnostic"},
                },
            )
            for flag in (True, False)
        ],
    ]
    write_jsonl(
        archive.path(rel),
        [
            {"type": kind, "ordinal": i, "timestamp": f"2026-10-01T10:00:0{i}Z", "payload": payload}
            for i, (kind, payload) in enumerate(events)
        ],
    )
    index_paths(conn, archive, [CodexSource()], [rel])
    with closing(Index.open(tmp / "index.db")) as idx:
        flagged = [hit for hit in mine_index(idx).sessions[0].hits if hit.evidence == "diagnostic"]
        assert [(hit.seq, hit.category) for hit in flagged] == [(2, "tool_error")]
    report = json.loads(cli(tmp, "report", "--category", "test_failure", "--json"))
    assert report["by_category"] == {"test_failure": 1}
    session = report["sessions"][0]
    assert session["title"] == "Name the missing CLI command."
    asyncio.run(check_mcp_privacy(tmp, session["session_id"], "missing", session["title"]))
    task = tmp / "task.json"
    cli(
        tmp,
        "extract",
        session["session_id"],
        "--seq",
        session["hits"][0]["seq"],
        "--expect",
        "lint",
        "-o",
        task,
    )
    candidate = tmp / "answer.json"
    candidate.write_text('{"output":"Use LINT","latency_ms":320,"cost_usd":0.05}')
    result = json.loads(cli(tmp, "run", task, "--submission", candidate, "--json"))
    assert result["summary"]["baseline"]["success_rate"] == 1
    assert result["summary"]["baseline"]["median_latency_ms"] == 320
    assert json.loads(cli(tmp, "runs", result["id"], "--json")) == [result]
    assert "Use LINT" not in str(result)
    cli(tmp, "run", task, "--endpoint", "https://example.invalid", status=1)


@pytest.mark.skipif(not os.getenv("REPLAY_TEST_ENGINE"), reason="requires pre-pulled sandbox image")
def test_real_controls_and_config_comparison(tmp_path):
    args = ["run", EXAMPLES / "tasks", "--engine", os.environ["REPLAY_TEST_ENGINE"], "--json"]
    bad = json.loads(cli(tmp_path, *args, "--submission", EXAMPLES / "unchanged.json", status=1))
    assert bad["trials"][0]["status"] == "fail"
    good = json.loads(cli(tmp_path, *args, "--agent", EXAMPLES / "solver.py"))
    assert good["summary"]["baseline"]["pass"] == 1 and good["comparison"] is None
    assert good["image"] and good["tasks"] == bad["tasks"]


def test_chat_http_contract_and_provider_error(tmp_path, monkeypatch):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    # Use a real loopback socket, with no user credentials and no paid request.
    monkeypatch.setenv("AGENT_REPLAY_API_KEY", "fixture-key")
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((body, self.headers["Authorization"]))
            if len(received) == 2:
                self.send_error(429, "never persist this string")
                return
            content = {
                1: json.dumps({"output": "sample answer", "cost_usd": 999}),
                3: json.dumps({"files": {"../forbidden": "never persist"}}),
                4: "malformed JSON never persist",
                5: json.dumps({"files": {"a/nested": "never persist"}}),
            }[len(received)]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "model": "fixture-served-snapshot",
                        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                        "choices": [{"message": {"content": content}}],
                    }
                ).encode()
            )

    path = tmp_path / "case.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "id": "chat",
                "source_session_id": "private-origin",
                "prompt": "Solve this",
                "files": {"a": "hello"},
                "checks": [{"kind": "contains", "needles": ["sample"]}],
            }
        )
    )
    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            run = json.loads(
                cli(
                    tmp_path,
                    "run",
                    path,
                    "--model",
                    "fixture-alias",
                    "--allow-send",
                    "--endpoint",
                    f"http://127.0.0.1:{http.server_port}/v1/chat/completions",
                    "--rates",
                    "1",
                    "2",
                    "--repeat",
                    "5",
                    "--json",
                    status=2,
                )
            )
        finally:
            http.shutdown()
            thread.join()
    assert len(received) == 5
    payload, key = received[0]
    assert key == "Bearer fixture-key"
    assert json.loads(payload["messages"][1]["content"]) == {
        "prompt": "Solve this",
        "files": {"a": "hello"},
    }
    assert "private-origin" not in str(payload) and "sample" not in str(payload)
    assert run["adapter"] == "fixture-alias"
    assert run["trials"][0]["served_model"] == "fixture-served-snapshot"
    assert run["trials"][0]["cost_usd"] == 0.00002
    assert run["trials"][1]["detail"] == "provider returned HTTP 429"
    summary = run["summary"]["baseline"]
    assert summary["cost_samples"] == summary["latency_samples"] == summary["graded"] == 4
    assert summary["success_rate"] == 0.25 and summary["known_cost_usd"] == 0.00008
    assert summary["error"] == 1
    for trial in run["trials"][2:]:
        assert trial["status"] == "fail" and trial["input_tokens"] == 12 and trial["output_tokens"] == 4
        assert trial["served_model"] == "fixture-served-snapshot" and trial["latency_ms"] is not None
    assert json.loads(cli(tmp_path, "runs", run["id"], "--json")) == [run]
    assert "fixture-key" not in str(run) and "never persist" not in str(run)


def test_indexed_t3_signals_preserve_provenance(env, monkeypatch):
    conn, archive, tmp = env
    rel = "t3/threads/fixture.jsonl"
    prompt = "Only the local reader should see the canary-melody request."
    items = [
        ("user_message", {"text": prompt}),
        ("command_execution", {"input": "lint", "output": "Oops.", "exitCode": 2}),
        ("compaction", {"title": "History shortened"}),
        ("run_interrupt_result", {"title": "Stopped"}),
        ("error", {"title": "Provider unavailable"}),
        ("assistant_message", {"text": "All done."}),
    ]
    write_jsonl(
        archive.path(rel),
        [
            {"rec": "thread", "thread_id": "fixture"},
            *[
                {"rec": "item", "id": f"item-{i}", "ordinal": i, "type": typ, "p": p}
                for i, (typ, p) in enumerate(items)
            ],
        ],
    )
    index_paths(conn, archive, [T3Source()], [rel])
    monkeypatch.setenv("AGENT_REPLAY_DB", str(tmp / "index.db"))
    with closing(Index.open()) as index:
        report = mine_index(index)
        assert report.by_category == {
            "turn_aborted": 1,
            "context_pressure": 1,
            "tool_error": 1,
            "api_error": 1,
        }
        assert [h.evidence for h in report.sessions[0].hits[1:]] == [
            "History shortened",
            "Stopped",
            "Provider unavailable",
        ]
        hit = report.sessions[0].hits[0]
        assert hit.evidence.startswith("[exit 2]")
        task = extract_task(index, hit.session_id, seq=hit.seq)
        assert task.prompt == prompt
        assert set(task.categories) == set(report.by_category)
        assert report.sessions[0].title == prompt
    asyncio.run(check_mcp_privacy(tmp, hit.session_id, "canary", prompt))


@pytest.mark.skipif(not os.getenv("REPLAY_TEST_ENGINE"), reason="requires pre-pulled sandbox image")
def test_from_archived_failures_to_a_verified_fix(tmp_path):
    """The whole loop over real transports: mine, diagnose, extract, replay both arms, report."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    from replay_corpus import GATE, PROJECT_FILE, ScriptedAnalyst, build

    build(tmp_path)
    analyst = ScriptedAnalyst()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = analyst.ask(body["messages"][1]["content"])
            data = json.dumps(
                {
                    "model": "analyst-1",
                    "choices": [{"message": {"content": reply.text}}],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 100},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        args = [
            "suggest",
            "--analyst",
            url,
            "--analyst-model",
            "analyst-1",
            "--rates",
            "1",
            "2",
            "--json",
        ]
        found = json.loads(cli(tmp_path, *args))
    finally:
        server.shutdown()
        server.server_close()
    usage = found["model"]["usage"]
    assert usage["total_tokens"] == 1000 * usage["calls"] and usage["cost_usd"] == 0.0011
    fix = next(f for f in found["fixes"] if f["edits"][0]["old"] == GATE)

    session = fix["evidence"][0]
    task = tmp_path / "case.json"
    cli(
        tmp_path, "extract", session["session_id"], "--seq", session["seq"],
        "--expect", "python -m unittest: OK", "-o", task,
    )  # fmt: skip
    draft = json.loads(task.read_text())
    draft["files"] = {
        "AGENTS.md": PROJECT_FILE,
        "test_canary.py": "import unittest\nclass TestMath(unittest.TestCase):\n    def test_sum(self): self.assertEqual(2+2,4)\n",
    }
    task.write_text(json.dumps(draft))
    # The control reads actual instructions, not a variant name or file presence.
    agent = tmp_path / "obeys.py"
    agent.write_text("""
import json, subprocess, sys
from pathlib import Path
answer = "May I run the tests?"
if "Ask the user before every test run" not in Path("AGENTS.md").read_text():
    result = subprocess.run([sys.executable, "-m", "unittest"],capture_output=True,text=True,check=True)
    answer = "python -m unittest: " + result.stderr.strip().splitlines()[-1]
print(json.dumps({"output":answer}))
""")
    result = json.loads(
        cli(
            tmp_path, "run", task, "--engine", os.environ["REPLAY_TEST_ENGINE"], "--agent", agent,
            "--fix", fix["id"], "--repeat", "2", "--json",
        )
    )  # fmt: skip
    assert result["comparison"]["improved"] == 2 and result["fix"]["id"] == fix["id"]
    assert json.loads(task.read_text()) == draft
    assert (tmp_path / "shop/AGENTS.md").read_text() == PROJECT_FILE
    shown = cli(tmp_path, "fixes", fix["id"])
    assert "0/2 passed before, 2/2 after" in shown and f"-{GATE}" in shown

    # A fix can be exported, edited by hand and replayed from the file.
    exported = json.loads(cli(tmp_path, "fixes", fix["id"], "--json"))
    exported["edits"][0]["new"] = "- Ask only before a test run that writes to a shared service."
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(exported))
    again = json.loads(
        cli(
            tmp_path, "run", task, "--engine", os.environ["REPLAY_TEST_ENGINE"], "--agent", agent,
            "--fix", edited, "--json",
        )
    )  # fmt: skip
    assert again["comparison"]["improved"] == 1 and again["fix"]["id"] != fix["id"]
    assert "1/1 after" in cli(tmp_path, "fixes", again["fix"]["id"])


def test_prompt_only_imports_are_searchable_without_inventing_unanswered_turns(env):
    from agent_replay.mining import mine_session
    from agent_replay.sessions.sources.claude import ClaudeSource

    conn, archive, tmp = env
    codex = "codex/hosts/windows/history.jsonl"
    claude = "claude-code/hosts/windows/history.jsonl"
    write_jsonl(
        archive.path(codex),
        [
            {"session_id": f"fixture-{i}", "ts": 1776518127 + i, "text": f"Research archive topic {i}"}
            for i in range(5)
        ],
    )
    write_jsonl(
        archive.path(claude),
        [
            {
                "sessionId": "fixture-claude",
                "timestamp": 1783066870050,
                "display": "Research archive history",
                "project": "/synthetic",
            }
        ],
    )
    index_paths(conn, archive, [CodexSource(), ClaudeSource()], [claude, codex])
    with closing(Index.open(tmp / "index.db")) as index:
        report = mine_index(index)
        assert report.sessions_scanned == 6 and not report.sessions
        rows = index.search_sessions("Research")
        assert len(rows) == 6
        for item in rows:
            assert not mine_session(index, item["session_id"])
            assert extract_task(index, item["session_id"]).categories == []
    assert "0 worth asking a model about" in cli(tmp, "suggest")


def test_report_extracts_the_original_request_for_a_correction(tmp_path):
    from replay_index import FIXTURE_SESSIONS, write_index

    write_index(tmp_path / "index.db", FIXTURE_SESSIONS)
    text = cli(tmp_path, "report", "--category", "user_correction")
    assert "#4 user_correction (extract --seq 0)" in text
    task = json.loads(cli(tmp_path, "extract", "claude:fixture-tool-error", "--seq", "0"))
    assert task["prompt"] == "Fix the JSON parser in parse.py."
    assert "user_correction" in task["categories"]


def test_turn_provenance_does_not_follow_later_model_switches(env):
    from agent_replay.sessions.sources.gemini import GeminiSource

    conn, archive, tmp = env
    rel = "gemini/tmp/fixture/chats/session-test-00000001.json"
    messages = [
        {"type": "user", "content": "Fix unit tests"},
        {"type": "gemini", "model": "model-A", "content": "Done"},
        {"type": "user", "content": "That's wrong. Try again."},
        {"type": "gemini", "model": "model-B", "content": "Checking again"},
        {"type": "gemini", "model": "model-B", "content": "Fixed"},
    ]
    write_jsonl(archive.path(rel), [{"sessionId": "fixture", "messages": messages}])
    index_paths(conn, archive, [GeminiSource()], [rel])
    sid = "gemini:fixture"
    with closing(Index.open(tmp / "index.db")) as idx:
        assert idx.session(sid)["model"] == "model-B"
        (hit,) = mine_index(idx).sessions[0].hits
        assert hit.prompt_seq == 0 and hit.model == "model-A"
        assert extract_task(idx, sid, seq=0).model == "model-A"
        assert extract_task(idx, sid, seq=2).model == "model-B"
