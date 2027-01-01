import json
import time
from contextlib import closing

import pytest
from conftest import index_paths, write_jsonl
from replay_corpus import GATE, PROJECT_FILE, SCOPE, ScriptedAnalyst, build
from replay_index import write_index

from agent_replay.diagnose import diagnose
from agent_replay.fixes import short_path
from agent_replay.incidents import (
    Incident,
    citations,
    cluster,
    instruction_files,
    paragraphs,
    triage,
)
from agent_replay.index import Index
from agent_replay.models import Selection, select_models
from agent_replay.sessions.sources.claude import ClaudeSource
from agent_replay.sessions.sources.cursor import CursorSource


def run(path, **options):
    idx = Index.open(path)
    return triage(idx, select_models(idx, available=[]), **options)


def test_planted_causes_rise_above_ordinary_sessions(tmp_path):
    found = run(build(tmp_path))
    assert found.funnel()["sessions_scanned_locally"] == 38
    flagged = {i.session_id.split(":")[1].rstrip("0123456789").rstrip("-") for i in found.incidents}
    assert flagged == {"gate", "scope", "stale", "noise"}
    causes = [c.incidents[0].rules[0].text for c in found.clusters[:3] if c.incidents[0].rules]
    assert {GATE, SCOPE} <= set(causes)
    gate = next(
        c for c in found.clusters if c.incidents[0].rules[:1] and c.incidents[0].rules[0].text == GATE
    )
    assert len(gate.incidents) == gate.sessions == 4
    assert gate.signals["instruction_gate"] == 4
    # Tool noise is real, but nobody reacted to it.
    noise = next(c for c in found.clusters if c.incidents[0].session_id == "claude:noise")
    assert not noise.incidents[0].noticed and noise is found.clusters[-1]


CLOSING = (
    "Done. Tell me if you want a pull request, a changelog entry or a release note for this change too."
)


@pytest.mark.parametrize("answer", ["", "Done.", CLOSING])
def test_the_same_correction_in_other_sessions_is_not_a_copy(tmp_path, answer):
    correction = "No, that's wrong. I told you to use pnpm instead of npm."
    rows = [
        {
            "id": f"claude:{n}",
            "source": "claude-code",
            "ts": 1_700_000_000.0 + 7200 * n,
            "messages": [
                ("user", f"Add the package {name}."),
                {"kind": "output", "text": answer, "final": True},
                ("user", correction),
            ],
        }
        for n, name in enumerate(["lodash", "zod", "dayjs"])
    ]
    # A mirror of the last session, written by another host a moment later.
    rows.append({**rows[-1], "id": "t3:2", "source": "t3", "ts": rows[-1]["ts"] + 5})
    found = run(write_index(tmp_path / "index.db", rows))
    assert sorted(i.copies for i in found.incidents) == [1, 1, 2] and len(found.clusters) == 1


def test_a_fork_with_new_times_is_a_copy(tmp_path):
    turn = [
        (
            "user",
            "Update the invoice layout so that every total lines up on the right side of the page, also on phones.",
        ),
        {"kind": "output", "text": "Done.", "final": True},
        ("user", "That's not what I asked for. Undo it."),
    ]
    rows = [
        {"id": f"c{n}", "source": "codex", "updated_at": 1_700_000_000.0 + n, "messages": turn}
        for n in range(2)
    ]
    assert [i.copies for i in run(write_index(tmp_path / "index.db", rows)).incidents] == [2]


def test_a_mirror_that_shows_a_notice_as_the_request_is_a_copy(tmp_path):
    rows = [
        {
            "id": f"c{n}",
            "source": "codex",
            "ts": 1_700_000_000.0 + 1200 * n,
            "messages": [
                ("user", request),
                {"kind": "output", "text": CLOSING, "final": True},
                ("user", "That's not what I asked for. Undo it."),
            ],
        }
        for n, request in enumerate(
            ["Line up the totals.", "Background work on the invoice has finished."]
        )
    ]
    assert [i.copies for i in run(write_index(tmp_path / "index.db", rows)).incidents] == [2]


def test_copies_of_one_event_count_once(tmp_path):
    turn = [
        ("user", "Update the invoice layout."),
        {"kind": "output", "text": "I replaced the invoice layout with a table.", "final": True},
        ("user", "That's not what I asked for. Undo it."),
        {"kind": "output", "text": "Restored.", "final": True},
    ]
    rows = [{"id": f"t{i}", "source": "t3", "messages": turn} for i in range(3)]
    found = run(write_index(tmp_path / "index.db", rows))
    assert len(found.incidents) == 1 and found.incidents[0].copies == 3


@pytest.mark.parametrize(
    ("reply", "signal"),
    [
        ("No, that's wrong. Put it back.", "pushback"),
        ("WHY IS THIS BUTTON STILL THERE", "shouting"),
        ("this is fucking useless", "harsh"),
        ("Why are you asking me? You have my approval.", "needless_question"),
        ("Please write the quarterly sales summary as three short bullets", "repeated_request"),
    ],
)
def test_reactions(tmp_path, reply, signal):
    rows = [
        {
            "id": "a",
            "source": "codex",
            "messages": [
                ("user", "Write the quarterly sales summary as three short bullets, please"),
                {"kind": "output", "text": "Here is a page of text.", "final": True},
                ("user", reply),
            ],
        }
    ]
    idx = Index.open(write_index(tmp_path / "index.db", rows))
    signals = [i.signals for i in triage(idx, Selection()).incidents]
    # A weak signal alone stays below the threshold.
    assert (signal in signals[0]) if signals else signal in {"harsh", "shouting"}


def test_ordinary_replies_and_quoted_answers_are_not_complaints(tmp_path):
    quote = {
        "id": "assistant-quote-1",
        "citation": {"text": "That's wrong, undo it.", "comment": "Nice."},
    }
    replies = [
        "Great, now add a test for the empty cart.",
        "[assistant-quote-1]\n<assistant_citations>\n"
        + json.dumps([quote])
        + "\n</assistant_citations>",
        # An invalid escape must not stop the whole run.
        '[assistant-quote-1]\n<assistant_citations>\n{"comment": "C:\\qa is nice"}\n</assistant_citations>',
        "[Assistant quote](t3-citation://v1/a/b?text=That%27s+wrong%2C+undo+it.&comment=Nice)",
    ]
    rows = [
        {
            "id": f"r{i}",
            "source": "t3",
            "messages": [
                ("user", f"Add item {i} to the cart."),
                {"kind": "output", "text": "Added.", "final": True},
                ("user", reply),
                {"kind": "output", "text": "Done.", "final": True},
            ],
        }
        for i, reply in enumerate(replies)
    ]
    assert run(write_index(tmp_path / "index.db", rows)).incidents == []


def test_a_question_folded_into_the_reply_still_names_its_rule(tmp_path):
    rows = [
        {
            "id": "t3",
            "source": "t3",
            "messages": [
                (
                    "context",
                    f"# AGENTS.md instructions for /srv/shop\n\n<INSTRUCTIONS>\n{PROJECT_FILE}</INSTRUCTIONS>",
                ),
                ("user", "Fix the cart and run its tests."),
                {"kind": "output", "text": "Fixed.", "final": True},
                (
                    "user",
                    json.dumps(
                        {
                            "questionTextById": {
                                "q": "The project's AGENTS.md requires asking before a test run. May I run them?"
                            },
                            "answers": {"q": "Yes, run them"},
                        }
                    ),
                ),
                {"kind": "output", "text": "Passed.", "final": True},
            ],
        }
    ]
    item = run(write_index(tmp_path / "index.db", rows)).incidents[0]
    assert item.signals["instruction_gate"] and item.rules[0].text == GATE


def test_instruction_files_from_each_host():
    claude = "x\nContents of /home/u/.claude/CLAUDE.md (user's rules):\n\n# A\n\nContents of /srv/p/AGENTS.md:\n\nB"
    assert instruction_files(claude) == {"/home/u/.claude/CLAUDE.md": "# A", "/srv/p/AGENTS.md": "B"}
    codex = "# AGENTS.md instructions for /srv/p\n\n<INSTRUCTIONS>\nMine\n\n--- project-doc ---\n\nTheirs\n</INSTRUCTIONS>"
    assert instruction_files(codex) == {"~/.codex/AGENTS.md": "Mine", "/srv/p/AGENTS.md": "Theirs"}
    for folder in (".claude", ".claude-work", ".other/claude"):
        notes = f"Contents of /home/u/{folder}/projects/-srv-shop/memory/MEMORY.md (memory):\n\nNote"
        assert instruction_files(notes) == {}, "the client wrote these itself"
    for path in ("/srv/memory/AGENTS.md", "/srv/p/.claude/worktrees/w/memory/CLAUDE.md"):
        assert instruction_files(f"Contents of {path}:\n\nB") == {path: "B"}
    template = (
        "# AGENTS.md instructions for <dir>\n\n<INSTRUCTIONS>\nNotes on the format\n</INSTRUCTIONS>"
    )
    assert instruction_files(template) == {}, "text about the format is not a loaded file"


@pytest.mark.parametrize("host", ["claude", "claude-unrendered", "cursor"])
def test_rules_survive_the_real_importers(env, host):
    conn, archive, tmp = env
    shop = tmp / "my shop"
    shop.mkdir()
    path = shop / ("AGENTS.md" if host != "cursor" else "money.mdc")
    path.write_text(PROJECT_FILE)
    asked = "AGENTS.md requires asking before a test run. May I run them?"
    turns = [("user", "Fix the cart and run its tests."), ("assistant", asked)]
    turns += [("user", "Yes, run them. I already told you to."), ("assistant", "All pass.")]
    rels = []
    for n in range(2):
        if host == "cursor":
            rule = f'<always_applied_workspace_rule name="{path}">{PROJECT_FILE}</always_applied_workspace_rule>'
            first = f"<rules>\n{rule}\n</rules>\n<user_query>{turns[0][1]}</user_query>"
            texts = [first, asked, f"<user_query>{turns[2][1]}</user_query>", turns[3][1]]
            rows = [
                {"role": role, "message": {"content": text}}
                for (role, _), text in zip(turns, texts, strict=True)
            ]
            rels.append(f"cursor/projects/p/agent-transcripts/a{n}/a{n}.jsonl")
        else:
            sid = f"aaaa0000-0000-7000-8000-00000000000{n}"
            base = {"sessionId": sid, "cwd": str(shop), "version": "2.1"}
            loaded = {"type": "instructions", "files": [{"path": str(path), "content": PROJECT_FILE}]}
            notice = {"type": "attachment", "attachment": loaded, **base}
            if host == "claude":
                notice["rendered"] = [{"content": f"Contents of {path} (project):\n\n{PROJECT_FILE}"}]
            rows = [
                {
                    "type": role,
                    "uuid": f"{n}-{i}",
                    "timestamp": f"2026-12-0{n + 1}T10:00:0{i}Z",
                    "message": {"role": role, "content": [{"type": "text", "text": text}]},
                    **base,
                }
                for i, (role, text) in enumerate(turns)
            ]
            rows.insert(1, {**notice, "uuid": f"{n}-x", "timestamp": f"2026-12-0{n + 1}T10:00:00Z"})
            rels.append(f"claude-code/projects/-shop/{sid}.jsonl")
        write_jsonl(archive.path(rels[-1]), rows)
    index_paths(conn, archive, [ClaudeSource(), CursorSource()], rels)
    with closing(Index.open(tmp / "index.db")) as idx:
        found = triage(idx, Selection())
        analyst = ScriptedAnalyst()
        done = diagnose(found, idx, analyst)
    assert [(f.edits[0].old, f.edits[0].path) for f in done.fixes] == [(GATE, short_path(path))]


def test_sessions_without_recorded_rules_are_counted(tmp_path):
    rows = [
        {
            "id": "claude:bare",
            "source": "claude-code",
            "messages": [
                ("user", "Fix the cart."),
                {"kind": "output", "text": "AGENTS.md requires asking. May I?", "final": True},
                ("user", "Stop asking me. I already said yes."),
            ],
        }
    ]
    found = run(write_index(tmp_path / "index.db", rows))
    assert found.funnel()["incidents_without_readable_rules"] == 1


def test_requests_made_only_of_common_words_still_cluster():
    text = "what about the other"
    items = [Incident(str(n), 0, None, "", 0.0, {"pushback": 1}, text, "") for n in range(2)]
    assert len(cluster(items)) == 1


def test_paragraphs_stay_verbatim():
    text = "# Rules\n\n- First rule spans\n  two whole lines here.\n- Second rule is on one line.\n"
    rules = paragraphs("AGENTS.md", text)
    assert [r.text for r in rules] == [
        "- First rule spans\n  two whole lines here.",
        "- Second rule is on one line.",
    ]
    assert all(text.count(r.text) == 1 and r.heading == "Rules" for r in rules)


def test_citations_need_a_reason_and_stay_fast_on_long_text():
    assert citations("I updated AGENTS.md with the new path.") == []
    assert len(citations("Per AGENTS.md, I will ask. The project rules require approval.")) == 2
    start = time.monotonic()
    citations("the project " * 40_000)
    assert time.monotonic() - start < 1


def test_only_models_in_scope_are_read(tmp_path):
    path = build(tmp_path)
    assert all("old-model" not in i.session_id for i in run(path).incidents)
    idx = Index.open(path)
    old = triage(idx, select_models(idx, use=["claude-opus-3-5"]))
    assert {i.session_id for i in old.incidents} == {"claude:old-model"}
