"""Synthetic archive ingestion, signal attribution and eval extraction."""

from contextlib import closing

import pytest
from conftest import index_paths, write_jsonl

from agent_replay.evals import extract_task
from agent_replay.index import Index
from agent_replay.mining import mine_index
from agent_replay.sessions.sources.t3 import T3Source


@pytest.mark.parametrize("clock", ["normal", "tie", "missing", "unlinked", "both"])
def test_t3_message_only_prompt_stays_with_its_run(env, clock):
    conn, archive, tmp = env
    rel = "t3/threads/fixture-mixed.jsonl"

    def record(i, role, text, *, fallback=False, linked=None):
        run = "r1" if i < 2 else "r2"
        ts = f"2026-12-10T12:0{i}:00Z"
        if clock == "tie" and i >= 2:
            ts = "2026-12-10T12:02:00Z"
        if clock == "missing":
            ts = None
        if fallback:
            return {
                "rec": "message",
                "id": f"m{i}",
                "role": role,
                "created_at": ts,
                "run_id": None if clock == "unlinked" else run,
                "p": {"text": text},
            }
        data = (
            {"text": text, "messageId": linked}
            if role != "command"
            else {"input": "pytest", "exitCode": 1, "output": "1 failed"}
        )
        return {
            "rec": "item",
            "id": f"i{i}",
            "ordinal": i,
            "type": role + "_message" if role != "command" else "command_execution",
            "run_id": run,
            "updated_at": ts,
            "p": data,
        }

    write_jsonl(
        archive.path(rel),
        [
            {"rec": "thread", "thread_id": "fixture-mixed"},
            {
                "rec": "runs",
                "runs": [{"run_id": "r1", "model": "first"}, {"run_id": "r2", "model": "second"}],
            },
            record(0, "user", "First task", linked="m0"),
            record(1, "assistant", "Done.", fallback=clock == "both"),
            record(3, "command", ""),
            record(4, "assistant", "Retried."),
            record(0, "user", "Duplicate", fallback=True),
            record(2, "user", "Run the failing test", fallback=True),
        ],
    )
    index_paths(conn, archive, [T3Source()], [rel])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.by_category == {"test_failure": 1, "tool_error": 1}
        assert {(h.seq, h.prompt_seq, h.model) for h in report.sessions[0].hits} == {(4, 2, "second")}
        task = extract_task(idx, "t3:fixture-mixed", seq=4)
        assert (task.prompt, task.model) == ("Run the failing test", "second")
        assert idx.turn_model("t3:fixture-mixed", 0) == "first"


@pytest.mark.parametrize("status", ["failed", "interrupted", "cancelled", "completed"])
@pytest.mark.parametrize("mode", ["run", "item", "message", "recovered", "explicit"])
def test_interrupted_runs_never_promote_partial_answers_or_move_to_the_next_turn(env, status, mode):
    conn, archive, tmp = env
    path = "t3/threads/fixture-status.jsonl"
    rows = [
        {"rec": "thread", "thread_id": "fixture-status"},
        {
            "rec": "runs",
            "runs": [
                {"run_id": "r1", "model": "original", "status": status if mode != "item" else None},
                {"run_id": "r2", "model": "later", "status": "completed"},
            ],
        },
        {
            "rec": "item",
            "run_id": "r1",
            "type": "user_message",
            "ordinal": 0,
            "id": "u",
            "p": {"text": "Run analysis"},
        },
    ]
    if mode == "message":
        rows.append(
            {"rec": "message", "run_id": "r1", "role": "assistant", "id": "a", "p": {"text": "Partial."}}
        )
    elif mode == "recovered":
        rows.extend(
            [
                {
                    "rec": "item",
                    "run_id": "r2",
                    "type": "user_message",
                    "id": "u2",
                    "ordinal": 2,
                    "p": {"text": "Generate a summary"},
                },
                {
                    "rec": "item",
                    "run_id": "r2",
                    "type": "assistant_message",
                    "id": "a2",
                    "ordinal": 3,
                    "p": {"text": "Done."},
                },
            ]
        )
    else:
        rows.append(
            {
                "rec": "item",
                "run_id": "r1",
                "type": "assistant_message",
                "ordinal": 1,
                "id": "a",
                "status": status if mode == "item" else "completed",
                "p": {"text": "Partial."},
            }
        )
        if mode == "explicit" and status != "completed":
            rows.append(
                {
                    "rec": "item",
                    "run_id": "r1",
                    "type": "run_interrupt_result",
                    "ordinal": 2,
                    "id": "i",
                    "p": {"title": "Stopped"},
                }
            )
    write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [T3Source()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        sid = "t3:fixture-status"
        outputs = [row["final"] for row in idx.messages(sid) if row["kind"] == "output"]
        assert outputs == [int(status == "completed" or mode == "recovered")]
        if status == "completed":
            assert not report.hit_counts
            return
        assert report.hit_counts == (
            {"turn_aborted": 1} if mode == "recovered" else {"turn_aborted": 1, "incomplete": 1}
        )
        (hit,) = [h for h in report.sessions[0].hits if h.category == "turn_aborted"]
        assert hit.prompt_seq == 0 and hit.model == "original"
        assert extract_task(idx, sid, seq=hit.seq).prompt == "Run analysis"


@pytest.mark.parametrize("updated", [2, 10, 1000])
def test_late_t3_updates_do_not_move_a_later_answer_before_its_prompt(env, updated):
    conn, archive, tmp = env
    path = "t3/threads/two-runs.jsonl"
    rows = [
        {"rec": "thread", "thread_id": "two-runs"},
        {"rec": "runs", "runs": [{"run_id": "r1", "model": "A"}, {"run_id": "r2", "model": "B"}]},
        {
            "rec": "item",
            "run_id": "r1",
            "ordinal": 0,
            "id": "u",
            "type": "user_message",
            "p": {"text": "First", "createdAt": 1},
        },
        {
            "rec": "item",
            "run_id": "r1",
            "ordinal": 1,
            "id": "a",
            "type": "assistant_message",
            "updated_at": updated,
            "p": {"text": "First answer"},
        },
        {
            "rec": "item",
            "run_id": "r2",
            "ordinal": 2,
            "id": "u2",
            "type": "user_message",
            "p": {"text": "Second", "createdAt": 3},
        },
        {
            "rec": "message",
            "run_id": "r2",
            "id": "a2",
            "role": "assistant",
            "created_at": 4,
            "p": {"text": "Second answer"},
        },
    ]
    write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [T3Source()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        sid = "t3:two-runs"
        assert [(m["kind"], m["final"]) for m in idx.messages(sid)] == [("user", 0), ("output", 1)] * 2
        assert [extract_task(idx, sid, seq=i).model for i in (0, 2)] == ["A", "B"]
        assert mine_index(idx).sessions_with_failures == 0


@pytest.mark.parametrize("last_status", ["failed", "completed"])
@pytest.mark.parametrize("previous_updated", [2, 10])
def test_message_only_run_is_ordered_by_run_ordinal(env, previous_updated, last_status):
    conn, archive, tmp = env
    path = "t3/threads/only.jsonl"
    rows = [
        {"rec": "thread", "thread_id": "only"},
        {
            "rec": "runs",
            "runs": [
                {
                    "run_id": "r1",
                    "ordinal": 1,
                    "model": "A",
                    "requested_at": 1,
                    "completed_at": 2,
                    "status": "completed",
                },
                {
                    "run_id": "r2",
                    "ordinal": 2,
                    "model": "B",
                    "requested_at": 3,
                    "completed_at": 4,
                    "status": last_status,
                },
            ],
        },
        {
            "rec": "item",
            "run_id": "r1",
            "ordinal": 0,
            "id": "u",
            "type": "user_message",
            "p": {"text": "First", "createdAt": 1},
        },
        {
            "rec": "item",
            "run_id": "r1",
            "ordinal": 1,
            "id": "a",
            "type": "assistant_message",
            "updated_at": previous_updated,
            "p": {"text": "First answer"},
        },
        {
            "rec": "message",
            "run_id": "r2",
            "role": "assistant",
            "id": "b",
            "created_at": 4,
            "p": {"text": "Second answer"},
        },
        {
            "rec": "message",
            "run_id": "r2",
            "role": "user",
            "id": "v",
            "created_at": 3,
            "p": {"text": "Second"},
        },
    ]
    write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [T3Source()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        sid = "t3:only"
        first, second = [extract_task(idx, sid, seq=i) for i in (0, 2)]
        assert (first.prompt, first.model, second.prompt, second.model) == ("First", "A", "Second", "B")
        assert mine_index(idx).hit_counts == (
            {"incomplete": 1, "turn_aborted": 1} if last_status == "failed" else {}
        )


@pytest.mark.parametrize("event", ["error", "run_interrupt_result"])
def test_t3_provider_failure_and_turn_outcome_are_separate_signals(env, event):
    conn, archive, tmp = env
    path = "t3/threads/stopped.jsonl"
    write_jsonl(
        archive.path(path),
        [
            {"rec": "thread", "thread_id": "stopped"},
            {"rec": "runs", "runs": [{"run_id": "r", "status": "failed", "model": "attempted"}]},
            {
                "rec": "item",
                "id": "u",
                "type": "user_message",
                "run_id": "r",
                "ordinal": 1,
                "p": {"text": "Investigate"},
            },
            {
                "rec": "item",
                "id": "e",
                "type": event,
                "run_id": "r",
                "ordinal": 2,
                "p": {"title": "Provider request failed"},
            },
        ],
    )
    index_paths(conn, archive, [T3Source()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        expected = {"incomplete": 1, "turn_aborted": 1}
        if event == "error":
            expected["api_error"] = 1
        assert report.hit_counts == expected
        assert all(h.model == "attempted" for h in report.sessions[0].hits)


@pytest.mark.parametrize("padding", [0, 0.25])
def test_t3_projection_combinations_keep_turns_and_status_together(env, padding):
    from itertools import product

    conn, archive, tmp = env
    paths = []
    # Every user/assistant row can be a turn item, a linked message, or
    # an unlinked message. Exercise every combination across a run boundary.
    for i, modes in enumerate(product(("item", "linked", "unlinked"), repeat=4)):
        path = f"t3/threads/combination-{i}.jsonl"
        paths.append(path)
        rows = [
            {"rec": "thread", "thread_id": f"combination-{i}"},
            {
                "rec": "runs",
                "runs": [
                    {
                        "run_id": "r1",
                        "requested_at": 1 - padding,
                        "completed_at": 2 + padding,
                        "model": "original",
                        "status": "interrupted",
                    },
                    {
                        "run_id": "r2",
                        "requested_at": 3 - padding,
                        "completed_at": 4 + padding,
                        "model": "new",
                        "status": "completed",
                    },
                ],
            },
        ]
        for n, mode in enumerate(modes, 1):
            role = "user" if n % 2 else "assistant"
            rid = "r1" if n <= 2 else "r2"
            row = {"id": str(n), "run_id": rid, "p": {"text": f"Text {n}"}}
            if mode == "item":
                row.update(rec="item", type=f"{role}_message", ordinal=n, updated_at=10 if n == 2 else n)
            else:
                row.update(
                    rec="message", role=role, created_at=n, run_id=rid if mode == "linked" else None
                )
            rows.append(row)
        write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [T3Source()], paths)
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.sessions_scanned == len(paths)
        assert report.hit_counts == {"turn_aborted": len(paths)}
        for session in report.sessions:
            (hit,) = session.hits
            task = extract_task(idx, session.session_id, seq=hit.seq)
            assert (task.prompt, task.model) == ("Text 1", "original")
            assert idx.turn_model(session.session_id, 3) == "new"


def test_unlinked_prompt_sorts_after_linked_message_even_without_run_times(env):
    conn, archive, tmp = env
    path = "t3/threads/no-boundaries.jsonl"
    write_jsonl(
        archive.path(path),
        [
            {"rec": "thread", "thread_id": "no-boundaries"},
            {
                "rec": "runs",
                "runs": [
                    {"run_id": "r1", "model": "first", "status": "failed"},
                    {"run_id": "r2", "model": "second"},
                ],
            },
            {
                "rec": "item",
                "id": "u",
                "type": "user_message",
                "run_id": "r1",
                "ordinal": 1,
                "updated_at": 1,
                "p": {"text": "First"},
            },
            {
                "rec": "item",
                "id": "b",
                "type": "assistant_message",
                "run_id": "r2",
                "ordinal": 2,
                "updated_at": 4,
                "p": {"text": "Answer"},
            },
            {"rec": "message", "id": "v", "role": "user", "created_at": 3, "p": {"text": "Second"}},
            {
                "rec": "message",
                "id": "a",
                "role": "assistant",
                "run_id": "r1",
                "created_at": 2,
                "p": {"text": "Partial"},
            },
        ],
    )
    index_paths(conn, archive, [T3Source()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        (hit,) = mine_index(idx).sessions[0].hits
        assert hit.prompt_seq == 0 and hit.model == "first"
        assert extract_task(idx, hit.session_id, seq=hit.seq).prompt == "First"


@pytest.mark.parametrize("projection", ["item", "message"])
def test_t3_recovers_unique_run_intervals_without_guessing_on_overlap(env, projection):
    conn, archive, tmp = env
    paths = []
    for overlap in (False, True):
        path = f"t3/threads/span-{overlap}.jsonl"
        paths.append(path)
        runs = [
            {"run_id": "r1", "model": "A", "status": "interrupted", "requested_at": 1, "completed_at": 6}
        ]
        if overlap:
            runs.append(
                {"run_id": "r2", "model": "B", "status": "failed", "requested_at": 1, "completed_at": 6}
            )
        rows = [{"rec": "thread", "thread_id": f"span-{overlap}"}, {"rec": "runs", "runs": runs}]
        for n, role in [(2, "user"), (5, "assistant")]:
            row = {"rec": projection, "id": str(n), "run_id": None, "p": {"text": role}}
            if projection == "item":
                row.update(type=f"{role}_message", ordinal=n, updated_at=n)
            else:
                row.update(role=role, created_at=n)
            rows.append(row)
        write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [T3Source()], paths)
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"turn_aborted": 3, "incomplete": 1}
        ambiguous = next(s for s in report.sessions if s.session_id == "t3:span-True")
        assert len(ambiguous.hits) == 2 and all(h.prompt_seq is None for h in ambiguous.hits)
        assert extract_task(idx, "t3:span-False", seq=0).model == "A"
        assert idx.turn_model("t3:span-True", 0) is None


@pytest.mark.parametrize("first_answer", ["after", "before", "absent"])
def test_overlapping_t3_runs_keep_explicit_ownership_for_every_interleaving(env, first_answer):
    from itertools import combinations

    conn, archive, tmp = env
    a = [
        ("user_message", {"text": "Fix price rounding"}),
        ("command_execution", {"input": "lint", "exitCode": 0}),
    ]
    failed = ("command_execution", {"input": "test", "output": "1 failed", "exitCode": 1})
    partial = ("assistant_message", {"text": "Working"})
    a.extend({"before": [partial, failed], "after": [failed, partial], "absent": [failed]}[first_answer])
    b = [("user_message", {"text": "Edit the README"}), ("assistant_message", {"text": "Done."})]
    paths = []
    for case, positions in enumerate(combinations(range(len(a) + len(b)), len(a))):
        path = f"t3/threads/overlap-{case}.jsonl"
        paths.append(path)
        rows = [
            {"rec": "thread", "thread_id": f"overlap-{case}"},
            {
                "rec": "runs",
                "runs": [
                    {
                        "run_id": "r1",
                        "ordinal": 1,
                        "status": "failed",
                        "model": "A",
                        "requested_at": 1,
                        "completed_at": 5,
                    },
                    {
                        "run_id": "r2",
                        "ordinal": 2,
                        "status": "completed",
                        "model": "B",
                        "requested_at": 4,
                        "completed_at": 6,
                    },
                ],
            },
        ]
        streams = {"r1": iter(a), "r2": iter(b)}
        for n in range(len(a) + len(b)):
            rid = "r1" if n in positions else "r2"
            kind, payload = next(streams[rid])
            rows.append(
                {"rec": "item", "id": str(n), "type": kind, "ordinal": n, "run_id": rid, "p": payload}
            )
        write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [T3Source()], paths)
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {
            tag: len(paths) for tag in ("tool_error", "test_failure", "turn_aborted")
        }
        for session in report.sessions:
            assert {(hit.prompt_seq, hit.model) for hit in session.hits} == {(0, "A")}
            for seq in (None, session.hits[0].seq):
                task = extract_task(idx, session.session_id, seq=seq)
                assert (task.prompt, task.model) == ("Fix price rounding", "A")
            second = [row["seq"] for row in idx.messages(session.session_id) if row["kind"] == "user"][1]
            assert idx.turn_model(session.session_id, second) == "B"


@pytest.mark.parametrize("linked", ["message", "item", "neither"])
@pytest.mark.parametrize("empty_item", [True, False])
def test_duplicate_projection_keeps_best_run_link_before_time_inference(env, linked, empty_item):
    conn, archive, tmp = env
    rel = "t3/threads/copies.jsonl"
    rows = [
        {"rec": "thread", "thread_id": "copies"},
        {
            "rec": "runs",
            "runs": [
                {
                    "run_id": "r1",
                    "ordinal": 1,
                    "model": "A",
                    "status": "completed",
                    "requested_at": 1,
                    "completed_at": 5,
                },
                {
                    "run_id": "r2",
                    "ordinal": 2,
                    "model": "B",
                    "status": "failed",
                    "requested_at": 4,
                    "completed_at": 6,
                },
            ],
        },
        {
            "rec": "item",
            "id": "t",
            "type": "command_execution",
            "ordinal": 2,
            "run_id": "r1",
            "p": {"input": "test", "output": "1 failed", "exitCode": 1},
        },
        {
            "rec": "item",
            "id": "v",
            "type": "user_message",
            "ordinal": 3,
            "run_id": "r2",
            "p": {"text": "Edit README"},
        },
    ]
    for i, role, text, ts in [(1, "user", "Fix price", 1), (4, "assistant", "Fixed", 5)]:
        rows.extend(
            [
                {
                    "rec": "item",
                    "id": f"i{i}",
                    "ordinal": i,
                    "type": role + "_message",
                    "run_id": "r1" if linked == "item" else None,
                    "updated_at": 5.7,
                    "p": {"messageId": f"m{i}", "text": "" if empty_item else text},
                },
                {
                    "rec": "message",
                    "id": f"m{i}",
                    "role": role,
                    "created_at": ts,
                    "run_id": "r1" if linked == "message" else None,
                    "p": {"text": text},
                },
            ]
        )
    write_jsonl(archive.path(rel), rows)
    index_paths(conn, archive, [T3Source()], [rel])
    with closing(Index.open(tmp / "index.db")) as idx:
        sid = "t3:copies"
        report = mine_index(idx)
        assert report.hit_counts == {
            "test_failure": 1,
            "tool_error": 1,
            "turn_aborted": 1,
            "incomplete": 1,
        }
        assert [(h.prompt_seq, h.model) for h in report.sessions[0].hits] == [
            (0, "A"),
            (0, "A"),
            (4, "B"),
            (4, "B"),
        ]
        assert extract_task(idx, sid, seq=2).prompt == "Fix price"
        assert extract_task(idx, sid, seq=5).prompt == "Edit README"
        assert len(list(idx.messages(sid))) == 5


@pytest.mark.parametrize("projection", ["item", "message"])
def test_resumed_v1_history_keeps_unlinked_new_turns_without_repeating_imports(env, projection):
    conn, archive, tmp = env
    path = "t3/threads/migrated.jsonl"
    rows = [
        {"rec": "thread", "thread_id": "migrated", "payload": {"historyOrigin": "v1_import"}},
        {
            "rec": "legacy_message",
            "message_id": "old",
            "role": "user",
            "text": "Update README",
            "created_at": 1,
            "model": "earlier",
        },
        {
            "rec": "legacy_message",
            "message_id": "oa",
            "role": "assistant",
            "text": "Done",
            "created_at": 2,
        },
        {"rec": "message", "id": "old", "role": "user", "created_at": 1, "p": {"text": "Update README"}},
        {
            "rec": "item",
            "id": "old-answer",
            "type": "assistant_message",
            "ordinal": 0,
            "updated_at": 2,
            "p": {"text": "Done"},
        },
        {
            "rec": "runs",
            "runs": [
                {
                    "run_id": "r",
                    "requested_at": 3,
                    "completed_at": 5,
                    "status": "completed",
                    "model": "later",
                }
            ],
        },
        {
            "rec": "item",
            "id": "test",
            "type": "command_execution",
            "ordinal": 2,
            "run_id": "r",
            "p": {"input": "pytest", "exitCode": 1, "output": "1 failed"},
        },
    ]
    for i, role, text in ((3, "user", "Fix price rounding"), (5, "assistant", "Retried")):
        row = {"rec": projection, "id": str(i), "run_id": None, "p": {"text": text}}
        if projection == "item":
            row.update(type=f"{role}_message", updated_at=i, ordinal=i - 2)
        else:
            row.update(role=role, created_at=i)
        rows.append(row)
    write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [T3Source()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        sid = "t3:migrated"
        assert [(row["kind"], row["final"]) for row in idx.messages(sid)] == [
            ("user", 0),
            ("output", 1),
            ("user", 0),
            ("tool_result", 0),
            ("output", 1),
        ]
        task = extract_task(idx, sid)
        assert (task.prompt, task.model) == ("Fix price rounding", "later")
        assert idx.turn_model(sid, 0) == "earlier"


@pytest.mark.parametrize("source", ["cursor", "t3"])
@pytest.mark.parametrize("completion", ["failed", "completed"])
def test_promptless_runs_do_not_inherit_a_request_or_override_the_prior_model(env, source, completion):
    from agent_replay.sessions.segmenter import build_segments
    from agent_replay.sessions.sources.cursor import CursorSource

    conn, archive, tmp = env
    if source == "cursor":
        path = "cursor/sdk/orphan.jsonl"
        rows = [
            {"rec": "agent", "name": "orphan"},
            {
                "rec": "run",
                "run_id": "a",
                "prompt": "<user_query>Update logo</user_query>",
                "model": "A",
                "status": "FINISHED",
            },
            {"rec": "item", "run_id": "a", "type": "text", "seq": 1, "text": "Logo updated"},
            {
                "rec": "run",
                "run_id": "b",
                "prompt": None,
                "model": "B",
                "status": "FAILED" if completion == "failed" else "FINISHED",
            },
            {
                "rec": "item",
                "run_id": "b",
                "type": "tool",
                "seq": 1,
                "name": "pytest",
                "status": "failed",
                "result": "2 failed",
            },
            {"rec": "item", "run_id": "b", "type": "text", "seq": 2, "text": "Checking"},
        ]
        if completion == "failed":
            rows.append({"rec": "item", "run_id": "b", "type": "status", "seq": 3, "status": "FAILED"})
    else:
        path = "t3/threads/orphan.jsonl"
        rows = [
            {"rec": "thread", "thread_id": "orphan"},
            {
                "rec": "runs",
                "runs": [
                    {"run_id": "a", "model": "A", "status": "completed"},
                    {"run_id": "b", "model": "B", "status": completion},
                ],
            },
            {
                "rec": "item",
                "run_id": "a",
                "type": "user_message",
                "ordinal": 1,
                "id": "u",
                "p": {"text": "Update logo"},
            },
            {
                "rec": "item",
                "run_id": "a",
                "type": "assistant_message",
                "ordinal": 2,
                "id": "a",
                "p": {"text": "Logo updated"},
            },
            {
                "rec": "item",
                "run_id": "b",
                "type": "command_execution",
                "ordinal": 3,
                "id": "c",
                "p": {"input": "pytest", "exitCode": 1, "output": "2 failed"},
            },
            {
                "rec": "item",
                "run_id": "b",
                "type": "assistant_message",
                "ordinal": 4,
                "id": "b",
                "p": {"text": "Checking"},
            },
        ]
    write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [CursorSource(), T3Source()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        (session,) = mine_index(idx).sessions
        sid = session.session_id
        assert len(session.hits) == 2 + int(completion == "failed")
        assert all(h.prompt_seq is None for h in session.hits)
        assert [row["final"] for row in idx.messages(sid) if row["kind"] == "output"] == [
            1,
            int(completion == "completed"),
        ]
        with pytest.raises(ValueError, match="recorded request"):
            extract_task(idx, sid)
        for hit in session.hits:
            with pytest.raises(ValueError, match="preceding prompt"):
                extract_task(idx, sid, seq=hit.seq)
        first = extract_task(idx, sid, seq=0)
        assert (first.prompt, first.model, first.categories) == ("Update logo", "A", [])
    build_segments(conn)
    (segment,) = conn.execute(
        "SELECT text FROM segments WHERE session_id=? AND idx=0", (sid,)
    ).fetchone()
    assert segment == "Update logo\n\nLogo updated"


@pytest.mark.parametrize("position", [0, 1, 2])
def test_empty_stopped_run_has_a_signal_but_cannot_borrow_a_neighboring_prompt(env, position):
    conn, archive, tmp = env
    path = "t3/threads/no-records.jsonl"
    runs = [
        {"run_id": "a", "status": "completed", "model": "A"},
        {"run_id": "b", "status": "completed", "model": "B"},
    ]
    runs.insert(position, {"run_id": "empty", "status": "failed", "model": "C"})
    rows = [{"rec": "thread", "thread_id": "no-records"}, {"rec": "runs", "runs": runs}]
    for n, rid in enumerate(("a", "b")):
        rows.extend(
            [
                {
                    "rec": "item",
                    "run_id": rid,
                    "id": rid + "-u",
                    "ordinal": 2 * n,
                    "type": "user_message",
                    "p": {"text": "Request " + rid},
                },
                {
                    "rec": "item",
                    "run_id": rid,
                    "id": rid + "-a",
                    "ordinal": 2 * n + 1,
                    "type": "assistant_message",
                    "p": {"text": "Done."},
                },
            ]
        )
    write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [T3Source()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"turn_aborted": 1}
        (hit,) = report.sessions[0].hits
        assert hit.prompt_seq is None and hit.seq == 2 * position
        with pytest.raises(ValueError, match="recorded request"):
            extract_task(idx, hit.session_id)
        outputs = [m["final"] for m in idx.messages(hit.session_id) if m["kind"] == "output"]
        assert outputs == [1, 1]
        assert [
            idx.turn_model(hit.session_id, m["seq"])
            for m in idx.messages(hit.session_id)
            if m["kind"] == "user"
        ] == ["A", "B"]


@pytest.mark.parametrize("event", ["assistant_message", "run_interrupt_result", "run_interrupt_request"])
@pytest.mark.parametrize("linked", [True, False])
def test_t3_stop_without_terminal_run_status_retracts_only_this_turns_progress(env, event, linked):
    conn, archive, tmp = env
    path = "t3/threads/progress.jsonl"
    rows = [{"rec": "thread", "thread_id": "progress"}]
    if linked:
        rows.append({"rec": "runs", "runs": [{"run_id": "a", "status": "completed"}, {"run_id": "b"}]})
    for i, (rid, kind, status, payload) in enumerate(
        [
            ("a", "user_message", "completed", {"text": "Check one"}),
            ("a", "assistant_message", "completed", {"text": "All done."}),
            ("b", "user_message", "completed", {"text": "Check two"}),
            ("b", "assistant_message", "completed", {"text": "I will run tests."}),
            (
                "b",
                event,
                "failed" if event == "assistant_message" else "completed",
                {"title": "Stopped", "text": "Partial output."},
            ),
        ]
    ):
        rows.append(
            {
                "rec": "item",
                "id": str(i),
                "ordinal": i,
                "run_id": rid if linked else None,
                "type": kind,
                "status": status,
                "p": payload,
            }
        )
    write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [T3Source()], [path])
    with closing(Index.open(tmp / "index.db")) as idx:
        report = mine_index(idx)
        assert report.hit_counts == {"turn_aborted": 1, "incomplete": 1}
        assert all(h.prompt_seq == 2 for h in report.sessions[0].hits)
        finals = [m["final"] for m in idx.messages("t3:progress") if m["kind"] == "output"]
        assert finals == ([1, 0, 0] if event == "assistant_message" else [1, 0])


@pytest.mark.parametrize("source", ["t3", "legacy", "cursor"])
def test_changing_thread_defaults_cannot_relabel_an_existing_task(env, source):
    from agent_replay.sessions.sources.cursor import CursorSource

    conn, archive, tmp = env
    path = "cursor/ide/selection.jsonl" if source == "cursor" else "t3/threads/selection.jsonl"

    def metadata(model):
        if source == "cursor":
            return {"rec": "composer", "id": "selection", "modelConfig": {"modelName": model}}
        return {
            "rec": "thread",
            "thread_id": "selection",
            "payload": {"modelSelection": {"model": model}},
        }

    pairs = [
        ("user", "First task"),
        ("assistant", "Done."),
        ("user", "Second task"),
        ("assistant", "Working on it."),
    ]
    if source == "cursor":
        rows = [
            {
                "rec": "bubble",
                "type": 1 if role == "user" else 2,
                "text": text,
                "bubbleId": str(i),
                "model": "A" if i == 0 else None,
            }
            for i, (role, text) in enumerate(pairs)
        ]
        rows.append(
            {"rec": "bubble", "type": 2, "bubbleId": "t", "tool": {"name": "lint", "status": "failed"}}
        )
    elif source == "legacy":
        rows = [
            {
                "rec": "legacy_message",
                "role": role,
                "text": text,
                "message_id": str(i),
                "sequence": i,
                "model": "A" if i == 0 else None,
            }
            for i, (role, text) in enumerate(pairs)
        ]
        rows.append(
            {
                "rec": "legacy_activity",
                "kind": "runtime.error",
                "sequence": 4,
                "activity_id": "e",
                "summary": "Offline",
            }
        )
    else:
        rows = [
            {"rec": "runs", "runs": [{"run_id": "r0", "model": "A"}, {"run_id": "r1", "model": None}]}
        ]
        rows.extend(
            {
                "rec": "item",
                "run_id": f"r{i // 2}",
                "type": role + "_message",
                "ordinal": i,
                "id": str(i),
                "p": {"text": text},
            }
            for i, (role, text) in enumerate(pairs)
        )
        rows.append(
            {
                "rec": "item",
                "run_id": "r1",
                "type": "command_execution",
                "id": "t",
                "ordinal": 4,
                "p": {"input": "pytest", "exitCode": 1, "output": "1 failed"},
            }
        )
    write_jsonl(archive.path(path), [metadata("A"), *rows])
    tasks = []
    for change in (False, True):
        if change:
            write_jsonl(archive.path(path), [metadata("B")], mode="ab")
        index_paths(conn, archive, [T3Source(), CursorSource()], [path])
        with closing(Index.open(tmp / "index.db")) as idx:
            (session,) = mine_index(idx).sessions
            assert all(h.model is None and h.prompt_seq == 2 for h in session.hits)
            assert idx.turn_model(session.session_id, 0) == "A"
            task = extract_task(idx, session.session_id)
            assert task.model is None and task.prompt == "Second task"
            tasks.append(task.fingerprint())
    assert tasks[0] == tasks[1]


@pytest.mark.parametrize("path", ["cursor/ide/unlabelled.jsonl", "t3/threads/unlabelled.jsonl"])
def test_unlabelled_sessions_keep_their_default_as_metadata_only(env, path):
    from agent_replay.sessions.sources.cursor import CursorSource

    conn, archive, tmp = env
    if path.startswith("cursor"):
        rows = [
            {"rec": "composer", "id": "unlabelled", "modelConfig": {"modelName": "A"}},
            {"rec": "bubble", "type": 1, "text": "Task", "bubbleId": "0"},
            {"rec": "bubble", "type": 2, "bubbleId": "1", "tool": {"name": "lint", "status": "failed"}},
        ]
    else:
        rows = [
            {
                "rec": "thread",
                "thread_id": "unlabelled",
                "payload": {"modelSelection": {"model": "A"}},
            },
            {"rec": "legacy_message", "role": "user", "text": "Task", "message_id": "0"},
            {
                "rec": "legacy_activity",
                "kind": "runtime.error",
                "activity_id": "1",
                "summary": "Offline",
            },
        ]
    write_jsonl(archive.path(path), rows)
    index_paths(conn, archive, [T3Source(), CursorSource()], [path])
    assert conn.execute("SELECT model, models FROM sessions").fetchone()[:] == ("A", "[]")
    with closing(Index.open(tmp / "index.db")) as idx:
        (session,) = mine_index(idx).sessions
        assert all(hit.model is None for hit in session.hits)
