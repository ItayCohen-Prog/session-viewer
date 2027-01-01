"""Playwright drives the production build using real API routes and a synthetic index."""

import os
import socket
import subprocess
from threading import Thread

import pytest
import uvicorn
from replay_index import FIXTURE_SESSIONS, write_index

from agent_replay.adapters import Imported
from agent_replay.evals import Submission, load_suite, load_task
from agent_replay.fixes import Edit, Evidence, Fix
from agent_replay.history import record, save_fixes
from agent_replay.runner import run_suite
from agent_replay.sessions.config import Config
from agent_replay.sessions.server import create_app

RULES = {"shop/AGENTS.md": "- Ask before every test run.\n"}


class FollowsRules:
    name = "scripted agent"
    fingerprint = "scripted"

    def solve(self, prompt, files, **kwargs):
        said = "ok" if "unless" in files["shop/AGENTS.md"] else "May I?"
        return Submission(output=said, input_tokens=1200, cached_tokens=900, output_tokens=34)


@pytest.mark.skipif(not os.getenv("REPLAY_CHROMIUM"), reason="requires built web assets and Chromium")
def test_browser(tmp_path, monkeypatch):
    cfg = Config(data_dir=tmp_path, archive_dir=tmp_path / "archive")
    monkeypatch.setenv("AGENT_REPLAY_HOME", str(tmp_path / "ledger"))
    sessions = [
        {
            "id": "fixture-price",
            "source": "cursor",
            "title": "Apply the coupon floor",
            "model": "local-fixture",
            "messages": [
                ("user", "Floor discounted prices at zero."),
                ("tool_result", "FAILED test_price.py::test_floor — expected 0, got -150"),
                {"kind": "output", "text": "Updated the function.", "final": True},
            ],
        },
        {
            "id": "fixture-long",
            "source": "gemini",
            "title": "Investigate a long build",
            "messages": [
                item
                for i in range(1, 15)
                for item in [
                    ("user", "long prompt.  " * 10000 if i == 13 else f"Investigate job {i}."),
                    ("tool_result", "test successful\n" * 30 + f"FAILED test_build.py::job_{i}"),
                    {"kind": "output", "text": "Checked.", "final": True},
                ]
            ],
        },
        {
            "id": "fixture-dates",
            "source": "t3",
            "title": "Keep the timezone on exported dates",
            "model": "local-fixture",
            "messages": [
                ("user", "Preserve the timezone on export."),
                ("tool_result", "AssertionError: expected UTC offset in exported CSV"),
                ("tool_result", "exit code 1"),
                {"kind": "output", "text": "Export ready", "final": True},
            ],
        },
        *[
            {
                "id": f"fixture-good-{n}",
                "source": "gemini",
                "messages": [
                    ("user", "Check formatting."),
                    {"kind": "output", "text": "Looks good", "final": True},
                ],
            }
            for n in range(6)
        ],
    ]
    write_index(cfg.db_path, [*FIXTURE_SESSIONS, *sessions])
    task = tmp_path / "sample.json"
    task.write_text(
        '{"version":1,"id":"status","prompt":"Reply with ok","checks":[{"kind":"contains","needles":["ok"]}]}'
    )
    candidate = tmp_path / "example.json"
    candidate.write_text('{"output":"ok","latency_ms":750,"cost_usd":0.002}')
    record(run_suite(load_suite(task), Imported(candidate)))
    ask, pick = "Ask before every test run.", "Compare five sources before any answer."
    rules = tmp_path / "AGENTS.md"
    rules.write_text(f"{ask}\n\n{pick}\n\nStore prices in whole cents.\n")
    fix = Fix(
        title="Run requested tests without asking",
        cause="instruction",
        root_cause="The rule has no exception for a run the user already asked for.",
        expected="The agent runs the requested tests.",
        guard="Other test runs still need a question.",
        edits=[
            Edit(
                path=str(rules),
                old=ask,
                new="Ask before a test run, unless the user already asked for one.",
            )
        ],
        incidents=6,
        sessions=4,
        evidence=[Evidence(session_id="codex:fixture-tests", seq=2)],
    )
    untested = fix.model_copy(
        update={
            "title": "Research outside facts, not page layout",
            "root_cause": '"Any answer" also covers choices that no source can settle.',
            "expected": "The agent picks a layout without a web search.",
            "guard": "Library and price comparisons still need sources.",
            "edits": [
                Edit(
                    path=str(rules),
                    old=pick,
                    new="Compare five sources before an answer that depends on prices or versions.",
                )
            ],
            "incidents": 3,
            "sessions": 3,
        }
    )
    applied = untested.model_copy(
        update={
            "title": "Keep prices in cents",
            "edits": [Edit(path=str(rules), old="Store prices.", new="Store prices in whole cents.")],
        }
    )
    save_fixes([{**f.model_dump(), "id": f.id} for f in (fix, untested, applied)])
    record(
        run_suite(
            [load_task(task).model_copy(update={"files": RULES})], FollowsRules(), fix=fix, repeat=5
        )
    )
    config = uvicorn.Config(create_app(cfg), log_level="error", ws="none")
    server = uvicorn.Server(config)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        server_thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        server_thread.start()
        download = tmp_path / "download.json"
        try:
            subprocess.run(
                [
                    "node",
                    "web/tests/replay.mjs",
                    f"http://127.0.0.1:{listener.getsockname()[1]}",
                    str(download),
                ],
                check=True,
                timeout=60,
            )
        finally:
            server.should_exit = True
            server_thread.join(timeout=10)
    assert load_task(download.with_name(download.name + ".shortened")).prompt == "Investigate job 13."
    saved = load_task(download)
    assert saved.checks[0].needles == [" Verified "]
    assert saved.source_session_id == "codex:fixture-tests"
