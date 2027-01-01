import os

from agent_replay.sessions.projects import HOME, project_group
from agent_replay.sessions.segmenter import session_units, short_label


def _row(seq, kind, text, final=0, direction=None, author=None):
    return {"seq": seq, "ts": 1000.0 + seq, "kind": kind, "final": final, "direction": direction,
            "author": author, "text": text}


def test_turns_merge_trivial_followups_and_skip_replies():
    sess = {"title": "TTS research", "project": os.path.expanduser("~/Work/projects/a/repo"), "started_at": 1000.0}
    rows = [
        _row(0, "user", "Research Hebrew TTS models for the voice agent"),
        _row(1, "agent", "Survey TTS", direction="out"),
        _row(2, "agent", "Found 3 models", direction="reply", author="claude-opus-5-5"),
        _row(3, "output", "Here are the models.", final=1),
        _row(4, "user", "ok"),
        _row(5, "output", "Done.", final=1),
        _row(6, "user", "Now compare their latency on a GPU"),
        _row(7, "output", "Latency table.", final=1),
    ]
    units = session_units(sess, rows)
    turns = [u for u in units if u["idx"] >= 0]
    assert len(turns) == 2  # "ok" folds into turn 1; the sub-agent reply does not start a turn
    assert turns[0]["label"].startswith("Research Hebrew TTS")
    assert "Done." in turns[0]["text"] or "Here are the models." in turns[0]["text"]
    digest = [u for u in units if u["idx"] == -1][0]
    assert digest["text"].startswith("TTS research")
    assert "Project: repo" in digest["text"]


def test_short_label():
    assert (short_label("<user_query>Fix the login bug on the settings page. Then deploy.</user_query>")
            == "Fix the login bug on the settings page.")
    assert len(short_label("word " * 100)) <= 80


def test_project_grouping():
    assert project_group(f"{HOME}/.t3/worktrees/wakeword/t3code-123")[1] == "wakeword"
    assert project_group(f"{HOME}/.codex/worktrees/ab12/carivize/sub")[1] == "carivize"
    assert project_group(None)[0] == "(none)"


def test_redaction_of_common_secret_shapes():
    from agent_replay.sessions.labeler import redact

    assert "hunter2xyz" not in redact("my password is hunter2xyz ok")
    assert "sk-proj" not in redact("export OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuv")
    assert "abc123def456" not in redact('token="abc123def456"')
    assert redact("Fix the login bug in session handling") == "Fix the login bug in session handling"


def test_more_token_shapes_are_redacted():
    from agent_replay.sessions.labeler import redact

    out = redact("password=hunter2xyz api_key=glpat-abcdefghijklmnopqrstu AIzaSyA1234567890abcdefghijklmnopqrstu")
    assert "hunter2xyz" not in out and "glpat-" not in out and "AIza" not in out
