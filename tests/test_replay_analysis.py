import json
from contextlib import closing
from stat import S_IMODE

import pytest
from replay_index import write_index

from agent_replay.analysis import STEPS, step_02_measure
from agent_replay.cli import main
from agent_replay.diagnose import current_leads, suggest
from agent_replay.incidents import triage
from agent_replay.index import Index
from agent_replay.models import Selection


def call(tool, text):
    return {"kind": "tool_call", "tool": tool, "text": text}


def turn(args, result, tool="shell"):
    return [call(tool, args), ("tool_result", result)]


def test_measured_failure_reaches_review_without_pushback(tmp_path):
    rule = "Run the inventory check again after any error before moving on."
    instructions = tmp_path / "AGENTS.md"
    instructions.write_text(rule)
    messages = [
        ("context", f"Contents of {instructions}\n{rule}"),
        ("user", "Run the inventory check and finish the export."),
        *turn("inventory", "[exit 1]\nError: offline"),
        ("thinking", "Run the inventory check again after an error. " * 100),
        *turn("inventory", "[exit 1]\nError: offline"),
        *turn("inventory", "[exit 1]\nError: offline"),
        *turn("export --offline", "Completed."),
        {"kind": "output", "final": True, "text": "Ran the inventory check again after each error."},
    ]
    wait = [
        ("user", "Wait until the job finishes."),
        *turn("sleep 10", ""),
        *turn("sleep 10", ""),
        *turn("sleep 10", ""),
        {"kind": "output", "final": True, "text": "The wait is over."},
    ]
    path = write_index(
        tmp_path / "index.db",
        [
            {"id": "failed", "source": "claude-code", "project": str(tmp_path), "messages": messages},
            {"id": "waiting", "source": "claude-code", "messages": wait},
        ],
    )
    with closing(Index.open(path)) as index:
        found = triage(index, Selection())
        leads, _, _ = current_leads(found, index)
    assert found.repeated_calls["by_impact"] == {"harmful": 1, "benign": 1}
    assert len(found.incidents) == 1
    incident = found.incidents[0]
    assert not incident.noticed
    assert incident.repeats[0].ending == "different_approach"
    assert incident.repeats[0].errors == 3
    assert incident.repeats[0].estimated_output_tokens > 1000
    assert leads[0].cluster.incidents == [incident]
    names = {rule.key: f"R{i}" for i, (rule, _) in enumerate(leads[0].rules, 1)}
    assert "different_approach" in leads[0].packet("C1", names)


def test_distinct_arguments_and_unrelated_errors_do_not_turn_a_wait_into_failure(tmp_path):
    messages = [
        ("user", "Check a queued build and update three records."),
        *turn("sleep 10", ""),
        *turn("sleep 10", ""),
        *turn("sleep 10", ""),
        *turn("python " + "x" * 410 + " one", "[exit 1]"),
        *turn("python " + "x" * 410 + " two", "[exit 1]"),
        *turn("python " + "x" * 410 + " three", "[exit 1]"),
        {"kind": "output", "final": True, "text": "Finished checking."},
    ]
    db = write_index(tmp_path / "index.db", [{"id": "synthetic", "source": "t3", "messages": messages}])
    with closing(Index.open(db)) as index:
        found = suggest(index, Selection(), None, save=False)
    repeat = found["local"]["repeated_calls"]
    assert repeat["runs"] == 1
    assert repeat["by_cause"] == {"polling": 1}
    assert repeat["runs_with_errors"] == 0


def test_walk_and_write_zero_repeat_findings(tmp_path, capsys, monkeypatch):
    db = write_index(tmp_path / "index.db", [])
    monkeypatch.setenv("AGENT_REPLAY_DB", str(db))
    assert main(["workflow"]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == [f"  {step}/" for step in STEPS]
    for step in STEPS:
        assert main(["workflow", step]) == 0
        assert capsys.readouterr().out.startswith("# ")

    path = tmp_path / "findings.md"
    assert main(["suggest", "--dry-run", "--no-save", "--findings", str(path), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["local"]["repeated_calls"]["runs"] == 0
    assert result["model"]["usage"]["calls"] == 0
    assert S_IMODE(path.stat().st_mode) == 0o600
    assert "Measured 0 repeat runs." in path.read_text()


def test_missing_measurement_blocks_analyst_and_findings(tmp_path, monkeypatch):
    path = write_index(tmp_path / "index.db", [])
    monkeypatch.setenv("AGENT_REPLAY_DB", str(path))
    out = tmp_path / "findings.md"

    def skip(index, selection, sessions):
        found = triage(index, selection)
        found.repeated_calls = {}
        return found

    class Analyst:
        name = "scripted"

        def ask(self, *_):
            pytest.fail("the analyst ran before repeat measurement")

    monkeypatch.setattr(step_02_measure, "run", skip)
    with (
        closing(Index.open(path)) as index,
        pytest.raises(ValueError, match="repeated calls were not measured"),
    ):
        suggest(index, Selection(), Analyst(), save=False)
    assert main(["suggest", "--findings", str(out), "--no-save"]) == 1
    assert not out.exists()
