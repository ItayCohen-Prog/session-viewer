"""Build a synthetic session index for Agent Replay tests.

These rows are invented. They never copy a real transcript.
"""

from __future__ import annotations

import json
from pathlib import Path

from agent_replay.sessions.db import connect_writer


def write_index(path: Path, sessions: list[dict]) -> Path:
    """Write ``sessions`` into a new index at ``path``.

    Each session dict has ``id``, ``source``, and ``messages``. Optional keys:
    ``title``, ``harness``, ``provider``, ``model``, ``models``, ``project``, ``hidden``, ``extra``.
    Each message is ``(kind, text)`` or a dict with those keys plus ``tool``,
    ``final``, ``author_kind``, ``model``.
    """
    conn = connect_writer(path)
    try:
        for sess in sessions:
            messages = sess["messages"]
            counts: dict[str, int] = {}
            for raw in messages:
                kind = raw[0] if isinstance(raw, tuple) else raw["kind"]
                counts[kind] = counts.get(kind, 0) + 1
            conn.execute(
                "INSERT INTO sessions(id, source, harness, provider, model, title, project, "
                "n_messages, counts, hidden, started_at, updated_at, models, extra) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    sess["id"],
                    sess["source"],
                    sess.get("harness"),
                    sess.get("provider"),
                    sess.get("model"),
                    sess.get("title") or sess["id"],
                    sess.get("project") or "/tmp/fixture-proj",
                    len(messages),
                    json.dumps(counts),
                    1 if sess.get("hidden") else 0,
                    sess.get("started_at", 1_700_000_000.0),
                    sess.get("updated_at", 1_700_000_100.0),
                    json.dumps(sess["models"]) if "models" in sess else None,
                    json.dumps(sess["extra"]) if "extra" in sess else None,
                ),
            )
            for seq, raw in enumerate(messages):
                if isinstance(raw, tuple):
                    kind, text = raw
                    extra = {}
                else:
                    kind, text = raw["kind"], raw["text"]
                    extra = raw
                conn.execute(
                    "INSERT INTO messages(uid, session_id, seq, ts, kind, final, author_kind, "
                    "tool, text, text_len, model, inherited) VALUES (?,?,?,?,?,?,?,?,?,?,?,0)",
                    (
                        f"{sess['id']}:{seq}",
                        sess["id"],
                        seq,
                        sess.get("ts", 1_700_000_000.0) + seq,
                        kind,
                        1 if extra.get("final") else 0,
                        extra.get("author_kind") or _author(kind),
                        extra.get("tool"),
                        text,
                        len(text),
                        extra.get("model"),
                    ),
                )
    finally:
        conn.close()
    return path


def _author(kind: str) -> str:
    if kind == "user":
        return "human"
    if kind in ("output", "thinking"):
        return "model"
    if kind in ("tool_call", "tool_result"):
        return "tool"
    return "system"


# Canonical synthetic sessions reused across tests.
FIXTURE_SESSIONS = [
    {
        "id": "claude:fixture-ok",
        "source": "claude-code",
        "harness": "Claude Code CLI",
        "provider": "anthropic",
        "model": "claude-fixture",
        "title": "Add a health check",
        "messages": [
            ("user", "Add a /health endpoint that returns ok."),
            ("tool_call", '{"name":"Read","path":"app.py"}'),
            ("tool_result", "def main():\n    pass\n"),
            {"kind": "output", "text": "Added GET /health.", "final": True},
        ],
    },
    {
        "id": "claude:fixture-tool-error",
        "source": "claude-code",
        "harness": "Claude Code CLI",
        "provider": "anthropic",
        "model": "claude-fixture",
        "title": "Fix the parser",
        "messages": [
            ("user", "Fix the JSON parser in parse.py."),
            ("tool_call", '{"name":"Read","path":"parse.py"}'),
            {"kind": "tool_result", "text": "File does not exist: parse.py", "tool": "error"},
            {"kind": "output", "text": "I updated parse.py.", "final": True},
            ("user", "That's wrong, parse.py was never there. Try again."),
        ],
    },
    {
        "id": "codex:fixture-tests",
        "source": "codex",
        "harness": "codex exec",
        "provider": "openai",
        "model": "gpt-fixture",
        "title": "Make tests pass",
        "messages": [
            ("user", "Make the unit tests pass."),
            ("tool_call", "pytest -q"),
            ("tool_result", "FAILED tests/test_app.py::test_health - AssertionError\n=== 1 failed ==="),
            ("event", "Turn aborted (interrupted)"),
        ],
    },
    {
        "id": "gemini:fixture-api",
        "source": "gemini",
        "harness": "Gemini CLI",
        "provider": "google",
        "model": "gemini-fixture",
        "title": "Refactor config",
        "messages": [
            ("user", "Refactor the config loader."),
            ("event", "API error: 429 rate limited"),
            ("event", "Conversation compacted (auto, 120000 tokens before)"),
        ],
    },
    {
        "id": "claude:fixture-hidden",
        "source": "claude-code",
        "title": "Hidden mirror",
        "hidden": True,
        "messages": [
            ("user", "This hidden session must not appear in reports."),
            ("event", "API error: should be ignored"),
        ],
    },
]
