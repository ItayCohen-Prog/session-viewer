import json
import shlex
from contextlib import closing
from stat import S_IMODE

import pytest
from conftest import index_paths, write_jsonl
from replay_index import write_index

from agent_replay import cli
from agent_replay.analysis import STEPS, step_02_measure
from agent_replay.cli import main
from agent_replay.diagnose import current_leads, suggest
from agent_replay.incidents import triage
from agent_replay.index import Index
from agent_replay.models import Selection
from agent_replay.sessions.sources.codex import CodexSource
from agent_replay.sessions.sources.cursor import CursorSource
from agent_replay.sessions.sources.t3 import T3Source


def call(tool, text):
    return {"kind": "tool_call", "tool": tool, "text": text}


def turn(args, result, tool="shell"):
    return [call(tool, args), ("tool_result", result)]


def test_measured_failure_reaches_review_without_pushback(tmp_path):
    rule = "Repeat the warehouse inventory validation after any offline production export error."
    other = "Update the print dimensions before packaging monthly invoices.\n\nClear drafts from the sandbox after use."
    rules = f"{rule}\n\n{other}"
    instructions = tmp_path / "AGENTS.md"
    instructions.write_text(rules)
    messages = [
        ("context", f"Contents of {instructions} (project instructions):\n\n{rules}"),
        ("user", "Run the inventory check and finish the export."),
        *turn("inventory", "[exit 1]\nError: offline"),
        ("thinking", "Run the inventory check again after an error. " * 100),
        *turn("inventory", "[exit 1]\nError: offline"),
        *turn("inventory", "[exit 1]\nError: offline"),
        *turn("export --offline", "Completed."),
        {"kind": "output", "final": True, "text": rule},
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


@pytest.mark.parametrize(
    ("command", "pending", "success"),
    [
        ("gh pr checks 2", "[exit 8] build pending", "passed"),
        ("gh -R synthetic/project pr checks 2", "[exit 8] build pending", "passed"),
        ("gh pr --repo=synthetic/project checks 2", "[exit 8] build pending", "passed"),
        ("GH_PAGER=cat gh pr checks 2", "[exit 8] build pending", "passed"),
        ("sleep 1; gh pr checks 2", "[exit 8] build pending", "passed"),
        ("systemctl is-active web", "[exit 3] activating", "active"),
        ("systemctl --user is-active web", "[exit 3] activating", "active"),
        ("sudo systemctl is-active web", "[exit 3] activating", "active"),
        ("timeout 15 systemctl is-active web", "[exit 3] activating", "active"),
    ],
)
def test_pending_status_exit_is_benign(tmp_path, command, pending, success):
    rows = [("user", "Wait for work to finish."), *turn(command, pending) * 8, *turn(command, success)]
    with closing(
        Index.open(
            write_index(
                tmp_path / "index.db",
                [
                    {"id": "wait", "source": "claude-code", "messages": rows},
                ],
            )
        )
    ) as index:
        found = suggest(index, Selection(), None, save=False)
    repeat = found["local"]["repeated_calls"]
    assert repeat["by_impact"] == {"benign": 1}
    assert repeat["by_ending"] == {"tool_success": 1}
    assert repeat["runs_with_errors"] == 1
    assert found["local"]["cases"] == 0


def test_tests_after_different_edits_that_improve_are_benign(tmp_path):
    rows = [
        ("user", "Keep fixing tests."),
        *(
            row
            for number in (9, 5, 2, 1)
            for row in [
                *turn(f"Patch {number}", "Edited.", "apply_patch"),
                *turn("pytest -q", f"[exit 1]\n{number} failed"),
            ]
        ),
    ]
    with closing(
        Index.open(
            write_index(
                tmp_path / "index.db",
                [
                    {"id": "tests", "source": "t3", "messages": rows},
                ],
            )
        )
    ) as index:
        found = suggest(index, Selection(), None, save=False)
    assert found["local"]["repeated_calls"]["by_impact"] == {"benign": 1}
    assert found["local"]["cases"] == 0


def test_failing_retries_across_log_checks_remain_visible(tmp_path):
    rows = [
        ("user", "Build the package."),
        *([*turn("make build", "[exit 1]\nbuild failed"), *turn("cat build.log", "compile failed")] * 8),
        *turn("make fallback", "packaged"),
    ]
    with closing(
        Index.open(
            write_index(
                tmp_path / "index.db",
                [
                    {"id": "build", "source": "t3", "messages": rows},
                ],
            )
        )
    ) as index:
        found = suggest(index, Selection(), None, save=False)
    examples = found["local"]["repeated_calls"]["review_locations"]
    failure = next(r for r in examples if r["errors"])
    assert failure["impact"] == "harmful" and failure["errors"] == 8
    assert failure["seconds"] > 20 and failure["first"] == 1
    assert failure["session_id"] == "build" and failure["prompt_seq"] == 0
    assert found["local"]["cases"] == 0
    assert found["local"]["dropped_before_model"]["measured_without_instruction_target"] >= 1


def test_interrupted_wait_and_alternating_identical_reads(tmp_path):
    waits = [
        ("user", "Watch this build."),
        *turn("sleep 30", "") * 5,
        {"kind": "event", "tool": "run_interrupt_request", "text": "Stopped"},
        ("user", "Stop doing that."),
    ]
    reads = [("user", "Inspect both inputs."), *([*turn("cat a", "one"), *turn("cat b", "two")] * 16)]
    with closing(
        Index.open(
            write_index(
                tmp_path / "index.db",
                [
                    {"id": "wait", "source": "t3", "messages": waits},
                    {"id": "read", "source": "t3", "messages": reads},
                ],
            )
        )
    ) as index:
        found = suggest(index, Selection(), None, save=False)
    repeats = found["local"]["repeated_calls"]
    assert repeats["by_impact"] == {"harmful": 3}
    assert repeats["runs_with_intervention"] == 1
    assert repeats["by_ending"]["interrupted"] == 1


def test_cursor_cli_parallel_calls_use_archived_ids(env):
    conn, archive, folder = env
    rel = "cursor/cli/abc/chat.jsonl"
    msgs = [
        {"rec": "meta", "cwd": "/synthetic"},
        {
            "rec": "msg",
            "i": 0,
            "role": "user",
            "content": "<user_query>Check both tools.</user_query>",
        },
    ]
    for i in range(3):
        ids = (f"check{i}", f"ls{i}")
        calls = [
            {"type": "tool-call", "toolCallId": ident, "toolName": "shell", "args": {"command": command}}
            for ident, command in zip(ids, ("make check", "ls src"), strict=True)
        ]
        results = [
            {
                "type": "tool-result",
                "toolCallId": ident,
                "toolName": "shell",
                "result": result,
                "exitCode": code,
            }
            for ident, result, code in zip(ids, ("check failed", f"file{i}"), (1, 0), strict=True)
        ]
        msgs.extend(
            (
                {"rec": "msg", "i": 1 + i * 2, "role": "assistant", "content": calls},
                {"rec": "msg", "i": 2 + i * 2, "role": "tool", "content": results},
            )
        )
    write_jsonl(archive.path(rel), msgs)
    index_paths(conn, archive, [CursorSource()], [rel])
    with closing(Index.open(folder / "index.db")) as index:
        repeat = suggest(index, Selection(), None, save=False)["local"]["repeated_calls"]
    assert repeat["runs_with_errors"] == 1
    assert repeat["calls_without_matched_result"] == 0
    assert repeat["runs_with_timestamps"] == 0
    failed = next(r for r in repeat["review_locations"] if r["errors"])
    assert failed["first"] == 1 and failed["errors"] == 3 and failed["seconds"] is None


def test_missing_inputs_and_unlabelled_parallel_results_are_reported(tmp_path):
    clipped = "x" * 19950 + "\n… [500 more characters]"
    rows = [
        ("user", "Verify the package."),
        *(
            [
                call("shell", "make check"),
                call("shell", "ls src"),
                ("tool_result", "[exit 1] failed"),
                ("tool_result", "path"),
            ]
            * 3
        ),
        *([call("shell", clipped), ("tool_result", "output")] * 3),
        call("shell", ""),
    ]
    with closing(
        Index.open(
            write_index(
                tmp_path / "index.db",
                [
                    {"id": "build", "source": "t3", "messages": rows},
                ],
            )
        )
    ) as index:
        repeat = suggest(index, Selection(), None, save=False)["local"]["repeated_calls"]
    assert repeat["skipped_inputs"] == {"capped_inputs": 3, "missing_inputs": 1}
    assert repeat["runs_with_errors"] == 0
    assert repeat["calls_without_matched_result"] == 6
    assert repeat["by_impact"] == {"unknown": 2}


def test_findings_destination_is_checked_before_analyst_setup(tmp_path, monkeypatch, capsys):
    def analyst(*args, **kwargs):
        pytest.fail("invalid findings destination reached the analyst")

    db = write_index(tmp_path / "index.db", [])
    monkeypatch.setenv("AGENT_REPLAY_DB", str(db))
    monkeypatch.setattr(cli, "make_analyst", analyst)
    for path in (tmp_path, tmp_path / "missing" / "findings.md"):
        assert main(["suggest", "--analyst", "claude", "--no-save", "--findings", str(path)]) == 1
        assert "agent-replay:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "result"),
    [
        ("systemctl status widget", "[exit 3]\nActive: failed\nStarting widget: bad config line 3"),
        (
            "systemctl restart widget; systemctl status widget",
            "[exit 3] Active: failed; Starting widget",
        ),
        (
            "npm start & sleep 3; curl -f localhost:3000",
            "[exit 7] Starting server\nError: Cannot parse config",
        ),
        ("make clean; sleep 1; make build", "[exit 2] Starting build\nmain.c:3: error: expected token"),
        ("sleep 1; pytest -q", "[exit 1] 3 failed, 2 pending"),
        ("gh pr checks 2", "[exit 1] 1 failing, 0 pending checks"),
        ("gh run watch 3", "[exit 1] Run completed with 'failure'; queued 3s ago"),
        ("publish widget", "[exit 1] Error: approval denied by policy"),
    ],
)
def test_terminal_failures_are_visible_even_with_wait_words(tmp_path, command, result):
    messages = [("user", "Work through the build."), *turn(command, result) * 8]
    db = write_index(tmp_path / "index.db", [{"id": "failed", "source": "t3", "messages": messages}])
    with closing(Index.open(db)) as index:
        local = suggest(index, Selection(), None, save=False)["local"]
    repeat = local["repeated_calls"]
    assert repeat["by_impact"] == {"harmful": 1}
    assert local["turns_flagged"] == 1
    assert repeat["review_locations"][0]["ending"] == "failed"


@pytest.mark.parametrize(
    ("intervening", "impact"),
    [
        ("cat build.log | tail -20", "harmful"),
        ("sed -n '1,40p' build.log", "harmful"),
        ("cat build.log | tee snapshot.log", "unknown"),
        ("cat build.log > snapshot.log", "unknown"),
    ],
)
def test_only_observational_commands_preserve_retry_chain(tmp_path, intervening, impact):
    messages = [
        ("user", "Build the widget."),
        *([*turn("make build", "[exit 1] compile failed"), *turn(intervening, "Old compile log.")] * 8),
        *turn("make fallback", "Done"),
    ]
    db = write_index(tmp_path / "index.db", [{"id": "build", "source": "t3", "messages": messages}])
    with closing(Index.open(db)) as index:
        repeat = suggest(index, Selection(), None, save=False)["local"]["repeated_calls"]
    failure = next(r for r in repeat["review_locations"] if r["errors"] == 8)
    assert failure["impact"] == impact
    if impact == "harmful":
        assert failure["seconds"] > 20


@pytest.mark.parametrize(
    ("tool", "args"), [("shell", "tail -n 50 server.log"), ("Read", '{"file_path":"server.log"}')]
)
def test_old_error_text_does_not_make_successful_reads_fail(tmp_path, tool, args):
    messages = [
        ("user", "Check the server log."),
        *[row for i in range(6) for row in turn(args, f"error: old startup warning\nReading {i}", tool)],
    ]
    db = write_index(tmp_path / "index.db", [{"id": "log", "source": "t3", "messages": messages}])
    with closing(Index.open(db)) as index:
        repeat = suggest(index, Selection(), None, save=False)["local"]["repeated_calls"]
    assert repeat["by_impact"] == {"benign": 1}
    assert repeat["runs_with_errors"] == 0


@pytest.mark.parametrize(
    ("result", "outcome"),
    [
        ("[exit 8] status omitted", "failed"),
        ("[exit 8] 0 pending checks", "failed"),
        ("[exit 8] 0 failing, 2 pending checks", "unrecovered"),
        ("2 pending checks", "unrecovered"),
    ],
)
def test_unresolved_status_stays_visible(tmp_path, result, outcome):
    messages = [("user", "Check CI."), *turn("gh pr checks 2", result) * 5]
    db = write_index(tmp_path / "index.db", [{"id": "checks", "source": "t3", "messages": messages}])
    with closing(Index.open(db)) as index:
        repeat = suggest(index, Selection(), None, save=False)["local"]["repeated_calls"]
    assert repeat["by_impact"] == {"unknown": 1}
    assert repeat["by_ending"] == {outcome: 1}
    assert repeat["review_locations"][0]["session_id"] == "checks"


@pytest.mark.parametrize(
    ("command", "result", "expected"),
    [
        (
            "gh pr checks 2",
            "[exit 1]\nbuild\tfail\t1m\thttps://example.test/1\nlint\tpending\t0\thttps://example.test/2",
            "harmful",
        ),
        ("gh pr checks 2 --json bucket", '[{"bucket":"fail"},{"bucket":"pending"}]', "harmful"),
        ("gh pr checks 2 --json state", '[{"state":"CANCELLED"},{"state":"IN_PROGRESS"}]', "harmful"),
        (
            "gh pr checks 2",
            "[exit 8]\nSome checks are still pending\n"
            "0 cancelled, 0 failing, 3 successful, 0 skipped, and 2 pending checks",
            "benign",
        ),
        ("gh pr checks 2 2>&1", "[exit 8]\nbuild\tpending\t0\thttps://example.test/1", "benign"),
        (
            "cd /synthetic && gh pr checks 2",
            "[exit 8]\nbuild\tpending\t0\thttps://example.test/1",
            "benign",
        ),
        (
            "gh pr checks 2 >check-output.log",
            "[exit 8]\nbuild\tpending\t0\thttps://example.test/1",
            "harmful",
        ),
        ("gh pr checks 2", "[exit 8]\nwill-fail-if-late\tpending\t0\thttps://example.test/1", "benign"),
    ],
)
def test_checks_use_status_fields_and_shell_side_effects(tmp_path, command, result, expected):
    messages = [
        ("user", "Verify the checks."),
        *turn(command, result) * 6,
        *turn(command, "build\tpass\t1m\thttps://example.test/1"),
    ]
    db = write_index(tmp_path / "index.db", [{"id": "checks", "source": "t3", "messages": messages}])
    with closing(Index.open(db)) as index:
        repeat = suggest(index, Selection(), None, save=False)["local"]["repeated_calls"]
    assert repeat["by_impact"] == {expected: 1}
    assert repeat["by_ending"] == {"tool_success": 1}


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("shell", "sleep 30; tail -n 50 server.log"),
        ("t3_thread_read", '{"threadId":"synthetic"}'),
    ],
)
def test_successful_wait_or_thread_read_with_historical_errors(tmp_path, tool, args):
    messages = [
        ("user", "Watch the output."),
        *(
            row
            for i in range(6)
            for row in turn(args, f"error: archived startup warning\nReading {i}", tool)
        ),
    ]
    db = write_index(tmp_path / "index.db", [{"id": "log", "source": "t3", "messages": messages}])
    with closing(Index.open(db)) as index:
        repeat = suggest(index, Selection(), None, save=False)["local"]["repeated_calls"]
    assert repeat["by_impact"] == {"benign": 1}
    assert repeat["runs_with_errors"] == 0


@pytest.mark.parametrize(
    ("log_check", "expected"),
    [
        ("tail -20 build.log 2>&1", "harmful"),
        ("cat build.log 2>/dev/null", "harmful"),
        ("cat build.log &>/dev/null", "harmful"),
        ("cd /repo && cat build.log", "harmful"),
        ("git -C /repo status", "harmful"),
        ("cat build.log | wc -l", "harmful"),
        ("grep error build.log | sort | uniq -c", "harmful"),
        ("sort -o sorted.log build.log", "unknown"),
        ("sort -ro sorted.log build.log", "unknown"),
        ("sort --outp=sorted.log build.log", "unknown"),
        ("uniq build.log filtered.log", "unknown"),
        ("cat build.log 2>error.log", "unknown"),
        ("cat build.log | xargs touch", "unknown"),
    ],
)
def test_safe_read_forms_keep_repeated_build_failures_visible(tmp_path, log_check, expected):
    messages = [
        ("user", "Build the widget."),
        *([*turn("make build", "[exit 1] compile failed"), *turn(log_check, "Old compile log.")] * 8),
        *turn("make fallback", "Done"),
    ]
    db = write_index(tmp_path / "index.db", [{"id": "build", "source": "t3", "messages": messages}])
    with closing(Index.open(db)) as index:
        repeat = suggest(index, Selection(), None, save=False)["local"]["repeated_calls"]
    failure = next(r for r in repeat["review_locations"] if r["errors"] == 8)
    assert failure["impact"] == expected


@pytest.mark.parametrize("header", ["unified", "legacy"])
@pytest.mark.parametrize(
    ("tool", "args", "exit_code", "body", "expected", "ending", "errors"),
    [
        (
            "exec_command",
            {"cmd": "systemctl status widget"},
            3,
            "Active: failed",
            "harmful",
            "failed",
            8,
        ),
        (
            "exec_command",
            {"cmd": "gh run watch 3 --exit-status"},
            1,
            "Run check ended with failure",
            "harmful",
            "failed",
            8,
        ),
        ("exec_command", {"cmd": "cat missing.txt"}, 1, "No such file", "harmful", "failed", 8),
        (
            "exec_command",
            {"cmd": "gh pr checks 2 --json bucket"},
            0,
            '[{"bucket":"fail"}]',
            "harmful",
            "failed",
            8,
        ),
        (
            "exec_command",
            {"cmd": "tail server.log"},
            0,
            "old log unchanged",
            "harmful",
            "tool_success",
            0,
        ),
        (
            "exec_command",
            {"cmd": "cat log.txt"},
            0,
            "Exit code: 2\nWall time: 5.0 seconds\nOutput:\nold failure {i}",
            "benign",
            "tool_success",
            0,
        ),
        (
            "exec_command",
            {"cmd": "tail server.log"},
            0,
            "Warning: truncated output (original token count: 123)\nvisible log",
            "unknown",
            "tool_success",
            0,
        ),
        (
            "write_stdin",
            {"chars": "", "session_id": 123},
            1,
            "Connection refused",
            "harmful",
            "failed",
            8,
        ),
    ],
)
def test_codex_import_separates_exec_headers_from_stdout(
    env, header, tool, args, exit_code, body, expected, ending, errors
):
    conn, archive, folder = env
    tid = "aaaa0000-0000-7000-8000-000000000007"
    rel = f"codex/sessions/2026/10/01/rollout-2026-10-01T10-00-00-{tid}.jsonl"
    prompt = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Check the widget."}],
    }
    items = [prompt]
    for i in range(8):
        native = f"call{i}"
        if header == "unified":
            prefix = (
                f"Chunk ID: {i:06x}\nWall time: 0.0{i} seconds\n"
                f"Process exited with code {exit_code}\nOriginal token count: 5\nOutput:\n"
            )
        else:
            prefix = f"Exit code: {exit_code}\nWall time: 0.{i} seconds\nOutput:\n"
        items.extend(
            (
                {
                    "type": "function_call",
                    "call_id": native,
                    "name": tool,
                    "arguments": json.dumps(args),
                },
                {
                    "type": "function_call_output",
                    "call_id": native,
                    "output": prefix + body.replace("{i}", str(i)),
                },
            )
        )
    rows = [{"type": "session_meta", "payload": {"id": tid}}]
    rows.extend({"type": "response_item", "payload": item} for item in items)
    write_jsonl(archive.path(rel), rows)
    index_paths(conn, archive, [CodexSource()], [rel])
    with closing(Index.open(folder / "index.db")) as index:
        repeat = suggest(index, Selection(), None, save=False)["local"]["repeated_calls"]
    assert repeat["by_impact"] == {expected: 1}
    assert repeat["by_ending"] == {ending: 1}
    assert repeat["runs_with_errors"] == bool(errors)
    if expected == "harmful":
        assert repeat["review_locations"][0]["errors"] == errors


@pytest.mark.parametrize("args", ['{"session_id":123,"chars":""}', '{"session_id":123}'])
def test_running_exec_poll_has_no_terminal_result(tmp_path, args):
    messages = [("user", "Wait for the command.")]
    for i in range(5):
        text = (
            f"Chunk ID: {i:06x}\nWall time: 0.1 seconds\nProcess running with session ID 123\nOutput:\n"
        )
        messages.extend(turn(args, text, "write_stdin"))
    db = write_index(tmp_path / "index.db", [{"id": "wait", "source": "codex", "messages": messages}])
    with closing(Index.open(db)) as index:
        repeat = suggest(index, Selection(), None, save=False)["local"]["repeated_calls"]
    assert repeat["by_impact"] == {"unknown": 1}
    assert repeat["by_ending"] == {"unrecovered": 1}
    assert repeat["runs_with_errors"] == 0


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("poll", "benign"),
        ("log", "benign"),
        ("log_between_retries", "harmful"),
        ("write_between_retries", "unknown"),
    ],
)
def test_wrapped_t3_commands_follow_inner_actions(env, kind, expected):
    conn, archive, folder = env
    rel = "t3/threads/fixture-wrapped.jsonl"
    items = [("user_message", {"text": "Verify the widget."})]
    if kind == "poll":
        steps = [("gh pr checks 2", 8, "build\tpending\t0\thttps://example.test/1")] * 8
        steps.append(("gh pr checks 2", 0, "build\tpass\t0\thttps://example.test/1"))
    elif kind == "log":
        steps = [("tail -50 server.log", 0, f"error: old warning\nReading {i}") for i in range(8)]
    else:
        observer = "cat build.log" if kind == "log_between_retries" else "cat build.log > saved.log"
        steps = [("make build", 2, "compile failed"), (observer, 0, "build output")] * 8
        steps.append(("make fallback", 0, "done"))
    items.extend(
        (
            "command_execution",
            {"input": shlex.join(["/bin/bash", "-lc", script]), "exitCode": code, "output": output},
        )
        for script, code, output in steps
    )
    items.append(("assistant_message", {"text": "The check finished."}))
    write_jsonl(
        archive.path(rel),
        [
            {"rec": "thread", "thread_id": "fixture-wrapped"},
            *[
                {"rec": "item", "id": f"item-{i}", "ordinal": i, "type": typ, "p": payload}
                for i, (typ, payload) in enumerate(items)
            ],
        ],
    )
    index_paths(conn, archive, [T3Source()], [rel])
    with closing(Index.open(folder / "index.db")) as index:
        local = suggest(index, Selection(), None, save=False)["local"]
    repeat = local["repeated_calls"]
    if kind in {"poll", "log"}:
        assert local["turns_flagged"] == 0
        assert repeat["by_impact"] == {"benign": 1}
        assert repeat["runs_with_errors"] == (kind == "poll")
    else:
        retry = next(row for row in repeat["review_locations"] if row["errors"] == 8)
        assert retry["impact"] == expected


@pytest.mark.parametrize("form", ["exec_string", "shell_array", "local_shell_array"])
def test_wrapped_codex_polls_through_archive(env, form):
    conn, archive, folder = env
    tid = "aaaa0000-0000-7000-8000-000000000008"
    rel = f"codex/sessions/2026/10/01/rollout-2026-10-01T10-00-00-{tid}.jsonl"
    prompt = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Wait for CI."}],
    }
    argv = ["/bin/bash", "-lc", "gh pr checks 2"]
    items = [prompt]
    for i in range(8):
        native = f"call{i}"
        if form == "local_shell_array":
            call = {"type": "local_shell_call", "call_id": native, "action": {"command": argv}}
        else:
            name, command = (
                ("exec_command", shlex.join(argv)) if form == "exec_string" else ("shell", argv)
            )
            call = {
                "type": "function_call",
                "call_id": native,
                "name": name,
                "arguments": json.dumps({"command": command}),
            }
        code = 8 if i < 7 else 0
        bucket = "pending" if code else "pass"
        text = f"Exit code: {code}\nWall time: 0.1 seconds\nOutput:\nbuild\t{bucket}\t0\thttps://example.test/1"
        items.extend((call, {"type": "function_call_output", "call_id": native, "output": text}))
    rows = [{"type": "session_meta", "payload": {"id": tid}}]
    rows.extend({"type": "response_item", "payload": item} for item in items)
    write_jsonl(archive.path(rel), rows)
    index_paths(conn, archive, [CodexSource()], [rel])
    with closing(Index.open(folder / "index.db")) as index:
        local = suggest(index, Selection(), None, save=False)["local"]
    assert local["turns_flagged"] == 0
    assert local["repeated_calls"]["by_impact"] == {"benign": 1}
    assert local["repeated_calls"]["by_cause"] == {"polling": 1}


def test_changing_truncation_metadata_does_not_prove_output_progress(tmp_path):
    messages = [
        ("user", "Inspect the log."),
        *(
            row
            for i in range(8)
            for row in turn(
                "tail server.log",
                f"Exit code: 0\nWall time: 0.1 seconds\nOutput:\n"
                f"Warning: truncated output (original token count: {1000 + i})\n"
                "same visible log",
                "exec_command",
            )
        ),
    ]
    db = write_index(tmp_path / "index.db", [{"id": "log", "source": "codex", "messages": messages}])
    with closing(Index.open(db)) as index:
        repeat = suggest(index, Selection(), None, save=False)["local"]["repeated_calls"]
    assert repeat["by_impact"] == {"unknown": 1}
    assert repeat["runs_with_errors"] == 0
