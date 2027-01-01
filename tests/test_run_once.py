"""The nightly pass: only inside its hours, resumable, and cheap when little changed."""

import sqlite3
import types
from datetime import datetime

import pytest

from agent_replay.sessions import cli
from agent_replay.sessions import collector as collector_mod
from agent_replay.sessions.archive import MirrorRoot
from agent_replay.sessions.config import Config
from agent_replay.sessions.indexer import Indexer
from agent_replay.sessions.sources import t3 as t3_mod
from agent_replay.sessions.sources.base import ExportContext, Source
from agent_replay.sessions.sources.claude import hide_prompt_only_sessions

from conftest import write_jsonl


def at(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def test_window():
    assert cli.window_at("03:00-06:00", at("2026-12-30 03:00")) == (at("2026-12-30 03:00"), at("2026-12-30 06:00"))
    assert cli.window_at("03:00-06:00", at("2026-12-30 05:59:59")) is not None
    for outside in ("2026-12-30 02:59:59", "2026-12-30 06:00", "2026-12-30 15:00"):
        assert cli.window_at("03:00-06:00", at(outside)) is None
    late = (at("2026-12-30 23:00"), at("2026-12-31 02:00"))  # a window past midnight
    assert cli.window_at("23:00-02:00", at("2026-12-30 23:30")) == late
    assert cli.window_at("23:00-02:00", at("2026-12-31 01:30")) == late
    assert cli.window_at("23:00-02:00", at("2026-12-31 02:30")) is None


def test_nightly_command_works_once_per_window(tmp_path, monkeypatch):
    cfg = Config(data_dir=tmp_path, archive_dir=tmp_path / "archive", openai_key_file=None)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("NUMBA_NUM_THREADS", "4")
    results = [False, True]
    runs = []
    monkeypatch.setattr(collector_mod.Collector, "run_once",
                        lambda self, until=None: runs.append(until) or results[len(runs) - 1])
    clock = [at("2026-12-30 10:00")]  # e.g. the laptop woke up long after 03:00
    monkeypatch.setattr(cli, "time", types.SimpleNamespace(time=lambda: clock[0]))
    args = types.SimpleNamespace(window="03:00-06:00")
    assert cli.cmd_run(args) == 0 and runs == []
    clock[0] = at("2026-12-31 03:00")
    cli.cmd_run(args)  # left something unfinished
    clock[0] = at("2026-12-31 03:15")
    cli.cmd_run(args)  # so the next one goes on, and finishes
    clock[0] = at("2026-12-31 03:30")
    cli.cmd_run(args)  # nothing left for tonight
    assert runs == [at("2026-12-31 06:00")] * 2


def test_only_one_collector_at_a_time(tmp_path):
    cfg = Config(data_dir=tmp_path)
    first = cli._only_collector(cfg)
    assert first is not None and cli._only_collector(cfg) is None
    first.close()
    assert cli._only_collector(cfg) is not None


class Notes(Source):
    name = "notes"

    def __init__(self, root):
        self.root = root

    def mirror_roots(self):
        return [MirrorRoot("notes", self.root, "notes/files")]

    def parse(self, job):
        from agent_replay.sessions.model import Msg

        sid = f"notes:{job.path.stem}"
        job.session(sid, "notes", title=job.path.stem)
        for offset, _, d in job.json_lines():
            job.message(sid, Msg("user", d["t"], str(offset), ts=1.0, author_kind="human"))


@pytest.fixture
def col(tmp_path, monkeypatch):
    monkeypatch.setattr(collector_mod, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(collector_mod.signal, "signal", lambda *a: None)
    monkeypatch.setattr(collector_mod.pressure, "memory_blocker", lambda starting=True: None)
    cfg = Config(data_dir=tmp_path, archive_dir=tmp_path / "archive", openai_key_file=None)
    c = collector_mod.Collector(cfg)
    for i in range(3):
        write_jsonl(tmp_path / "in" / f"s{i}.jsonl", [{"t": f"hello from session {i}"}])
    c.sources = [Notes(tmp_path / "in")]
    c.indexer = Indexer(c.conn, c.archive, c.sources)
    monkeypatch.setattr(c, "embed", lambda force_now: 0)
    monkeypatch.setattr(c, "_map_due", lambda: False)
    return c


def count(col):
    return col.conn.execute("SELECT count(*) FROM messages").fetchone()[0]


def test_a_stopped_run_is_continued_by_the_next(col):
    real = col.indexer._index_file

    def stop_after_first(*a):
        real(*a)
        col.stop()

    col.indexer._index_file = stop_after_first
    assert col.run_once() is False
    assert count(col) == 1 and "stopped" in col.status["last_run_result"]
    col.indexer._index_file = real
    col._stop.clear()  # a new process
    assert col.run_once() is True
    assert count(col) == 3 and col.status["last_run_result"] == "complete" and col.status["state"] == "idle"


def test_a_second_run_parses_nothing_again(col):
    col.run_once()
    col.indexer._index_file = lambda *a: pytest.fail("parsed an unchanged file")
    assert col.run_once() is True


def test_waiting_for_the_gpu_is_not_complete(col, monkeypatch):
    def embed(force_now):
        col.status["paused"] = "other programs are using the GPU (90% busy)"
        return 0

    monkeypatch.setattr(col, "embed", embed)
    monkeypatch.setattr(col, "_map_due", lambda: pytest.fail("the map waits for the embeddings"))
    assert col.run_once() is False
    assert count(col) == 3 and "GPU" in col.status["last_run_result"]


def test_no_map_rebuild_just_before_the_end(col, monkeypatch):
    import time

    built = []
    monkeypatch.setattr(col, "_map_due", lambda: True)
    monkeypatch.setattr(col, "build_map", lambda: built.append(1))
    assert col.run_once(until=time.time() + 60) is False and not built
    assert col.run_once(until=time.time() + 3600) is True and built


def test_reconciling_history_never_reads_every_prompt(env):
    """Looking up one session's prompts through the index on ``kind`` reads all prompts of all
    sessions; done per recovered session that once took a minute of CPU, every minute."""
    conn, archive, _ = env
    idx = Indexer(conn, archive, [])
    conn.execute("INSERT INTO sessions(id, source, n_messages) VALUES ('codex:a', 'codex', 1)")
    conn.execute("INSERT INTO sessions(id, source, n_messages) VALUES ('codex-history:a', 'codex', 1)")
    seen = []
    conn.set_trace_callback(seen.append)
    hide_prompt_only_sessions(conn, "codex-history:", "codex:", idx)
    conn.set_trace_callback(None)
    lookups = [q for q in seen if q.startswith("SELECT") and "FROM messages WHERE session_id=" in q]
    assert len(lookups) >= 2
    for q in lookups:
        plan = " ".join(r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + q))
        assert "messages_session" in plan, (q, plan)


def test_t3_thread_whose_events_are_gone_is_still_exported(env, monkeypatch):
    conn, archive, tmp = env
    con = sqlite3.connect(tmp / "t3.sqlite")
    con.execute("CREATE TABLE orchestration_events (sequence INTEGER, stream_id TEXT, "
                "application_event_version INTEGER, aggregate_kind TEXT, event_type TEXT)")
    con.execute("CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT, updated_at TEXT)")
    con.executemany("INSERT INTO orchestration_v2_projection_threads VALUES (?,?)",
                    [("old", "2026-12-01T00:00:00Z"), ("t", "2026-12-02T00:00:00Z")])
    con.execute("INSERT INTO orchestration_events VALUES (5, 't', 2, 'thread', 'message.added')")
    src, ctx, exported = t3_mod.T3Source(), ExportContext(archive, conn), []
    monkeypatch.setattr(src, "_export_thread", lambda con, ctx, tid, *a: exported.append(tid) or False)
    src._export(con, ctx)
    assert sorted(exported) == ["old", "t"]
    # Days later: "old" went on, but only another thread's event is left in the log.
    exported.clear()
    con.execute("UPDATE orchestration_v2_projection_threads SET updated_at='2026-12-09T00:00:00Z' WHERE thread_id='old'")
    con.execute("DELETE FROM orchestration_events")
    con.execute("INSERT INTO orchestration_events VALUES (900, 'x', 2, 'thread', 'thread.visited')")
    src._export(con, ctx)
    assert "old" in exported


def test_older_file_is_parsed_first(env):
    conn, archive, _ = env
    conn.executemany("INSERT INTO archive_files(path, source, origin_ino) VALUES (?,?,?)", [
        ("claude-code/projects/a.jsonl", "claude-code", 9), ("claude-code/projects/b.jsonl", "claude-code", 4),
        ("t3/threads/a.jsonl", "t3", None)])
    assert [r["path"] for r in Indexer(conn, archive, []).pending()] == [
        "claude-code/projects/b.jsonl", "claude-code/projects/a.jsonl", "t3/threads/a.jsonl"]


def test_stopping_during_a_map_rebuild_keeps_the_old_map(col, monkeypatch):
    handlers = {}
    monkeypatch.setattr(collector_mod.signal, "signal", lambda sig, fn: handlers.setdefault(sig, fn))
    monkeypatch.setattr(col, "_map_due", lambda: True)
    col.conn.execute("INSERT INTO topics(id, level, label) VALUES (1, 0, 'before')")

    def build_map():
        col.conn.execute("BEGIN IMMEDIATE")
        col.conn.execute("DELETE FROM topics")
        handlers[collector_mod.signal.SIGTERM]()

    monkeypatch.setattr(col, "build_map", build_map)
    assert col.run_once() is False
    assert not col.conn.in_transaction
    assert col.conn.execute("SELECT label FROM topics").fetchone()[0] == "before"
