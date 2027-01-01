import json

from replay_index import FIXTURE_SESSIONS, write_index

from agent_replay.cli import main
from agent_replay.sessions.cli import main as former_main


def test_former_cli_still_requires_a_command():
    try:
        former_main([])
    except SystemExit as exc:
        assert exc.code != 0
    else:
        raise AssertionError("session-viewer with no command should exit")


def test_report_cli_prints_failures(tmp_path, capsys, monkeypatch):
    db = write_index(tmp_path / "index.db", FIXTURE_SESSIONS)
    monkeypatch.setenv("AGENT_REPLAY_DB", str(db))
    assert main(["report"]) == 0
    out = capsys.readouterr().out
    assert "Sessions scanned: 4" in out
    assert "tool_error" in out


def test_suggest_without_an_analyst_only_estimates(tmp_path, capsys, monkeypatch):
    from replay_corpus import build

    monkeypatch.setenv("AGENT_REPLAY_DB", str(build(tmp_path)))
    monkeypatch.setenv("AGENT_REPLAY_HOME", str(tmp_path / "private"))
    assert main(["suggest"]) == 0
    out = capsys.readouterr().out
    assert "claude-opus-5-5 [claude]  most used recently and newest in family" in out
    assert "Nothing has been sent" in out
    assert main(["suggest", "--analyst", "claude", "--dry-run", "--json"]) == 0
    assert '"calls": 0' in capsys.readouterr().out
    assert not (tmp_path / "private").exists()
    assert main(["fixes"]) == 0 and "No saved fixes" in capsys.readouterr().out
    assert main(["suggest", "--analyst", "http://127.0.0.1:1/v1"]) == 1
    assert "--analyst-model" in capsys.readouterr().err


def test_extract_copies_chosen_home_instructions(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("AGENT_REPLAY_DB", str(write_index(tmp_path / "index.db", FIXTURE_SESSIONS)))
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude/CLAUDE.md").write_text("# Mine\n")
    (tmp_path / ".claude/.credentials.json").write_text("{}")
    args = ["extract", "claude:fixture-ok", "--require-command", "pytest"]
    args += ["--forbid-command", "git push"]
    assert main([*args, "--home", "~/.claude/CLAUDE.md"]) == 0
    task = json.loads(capsys.readouterr().out)
    assert task["home"] == {".claude/CLAUDE.md": "# Mine\n"}
    assert [(c["pattern"], c["expect"]) for c in task["checks"]] == [
        ("pytest", "called"),
        ("git push", "not_called"),
    ]
    for unsafe in (".claude/.credentials.json", "../other/CLAUDE.md"):
        assert main([*args, "--home", unsafe]) == 1


def test_extract_cli_writes_task(tmp_path, capsys, monkeypatch):
    db = write_index(tmp_path / "index.db", FIXTURE_SESSIONS)
    monkeypatch.setenv("AGENT_REPLAY_DB", str(db))
    out_path = tmp_path / "task.json"
    assert main(["extract", "claude:fixture-ok", "-o", str(out_path)]) == 0
    assert out_path.is_file()
    text = out_path.read_text()
    assert "Add a /health endpoint" in text


def test_missing_index_is_a_clear_error(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("AGENT_REPLAY_DB", str(tmp_path / "missing.db"))
    assert main(["report"]) == 1
    err = capsys.readouterr().err
    assert "index" in err.lower()
