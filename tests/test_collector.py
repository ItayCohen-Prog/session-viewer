import threading
import time

from agent_replay.sessions import collector as collector_mod
from agent_replay.sessions import mapper
from agent_replay.sessions.config import Config
from agent_replay.sessions.db import get_meta, set_meta


def _collector(tmp_path, monkeypatch):
    monkeypatch.setattr(collector_mod, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(collector_mod.pressure, "memory_blocker", lambda starting=True: None)
    cfg = Config(data_dir=tmp_path, archive_dir=tmp_path / "archive", openai_key_file=None)
    return collector_mod.Collector(cfg)


def test_map_rebuild_runs_beside_collection(tmp_path, monkeypatch):
    """A slow rebuild runs on its own thread: the collector keeps writing meanwhile, and
    afterwards sessions embedded during the rebuild stay pending and are placed again."""
    col = _collector(tmp_path, monkeypatch)
    release = threading.Event()
    placed = []

    def slow_rebuild(conn):
        assert conn is not col.conn  # its own connection
        release.wait(10)
        return True

    monkeypatch.setattr(col, "_map_due", lambda: True)
    monkeypatch.setattr(col, "_rebuild", slow_rebuild)
    monkeypatch.setattr(mapper, "place_new_sessions", lambda conn, cfg: placed.append(1) or 0)
    set_meta(col.conn, "map_pending", "30")

    col.start_map_build()
    assert col._map_thread is not None and col._map_thread.is_alive()
    assert col.status.get("map_build_started_at")
    # Collection goes on: the main connection can write while the rebuild runs.
    col.conn.execute("INSERT INTO sessions(id, source) VALUES ('x:1', 'x')")
    set_meta(col.conn, "map_pending", "34")  # four sessions embedded during the rebuild
    col.start_map_build()  # one at a time
    col.finish_map_build()  # still running: nothing recorded
    assert get_meta(col.conn, "map_built_at") is None

    release.set()
    col._map_thread.join(5)
    col.finish_map_build()
    assert col._map_thread is None
    assert float(get_meta(col.conn, "map_built_at")) > 0
    assert get_meta(col.conn, "map_pending") == "4"
    assert placed == [1]
    assert "map_build_started_at" not in col.status


def test_failed_map_rebuild_waits_before_retrying(tmp_path, monkeypatch):
    col = _collector(tmp_path, monkeypatch)
    monkeypatch.setattr(col, "_map_due", lambda: True)
    monkeypatch.setattr(col, "_rebuild", lambda conn: False)
    col.start_map_build()
    col._map_thread.join(5)
    col.finish_map_build()
    assert col._map_retry_at > time.time() + 500
    col.start_map_build()
    assert col._map_thread is None  # not again right away


def test_a_good_cycle_clears_the_last_error(tmp_path, monkeypatch):
    from agent_replay.sessions.embedder import EmbeddingError

    col = _collector(tmp_path, monkeypatch)
    monkeypatch.setattr(collector_mod, "MIN_SYNC_INTERVAL", 0)
    monkeypatch.setattr(collector_mod.signal, "signal", lambda *a: None)
    monkeypatch.setattr(col, "_watch_thread", lambda: None)
    stop_wait = col._stop.wait
    monkeypatch.setattr(col._stop, "wait", lambda timeout=None: stop_wait(0))  # no back-off
    for name in ("sync_archive", "segment", "finish_map_build", "start_map_build"):
        monkeypatch.setattr(col, name, lambda *a, **k: None)
    monkeypatch.setattr(col, "index", lambda **k: 0)
    seen = []

    def embed():
        seen.append(dict(col.status))
        if len(seen) == 1:
            col._wake.set()  # retry right away
            raise EmbeddingError("local embedding server did not start: GPU out of memory")
        if len(seen) == 3:
            col.stop()
        else:
            col._wake.set()
        return 0

    monkeypatch.setattr(col, "embed", embed)
    col.run_forever()
    assert "GPU out of memory" in seen[1]["error"]  # the failure was reported
    assert "error" not in seen[2]  # the next good cycle cleared it
    assert "error" not in col.status


def test_embedding_pauses_for_other_programs_and_resumes(tmp_path, monkeypatch):
    from agent_replay.sessions import embedder as embedder_mod

    col = _collector(tmp_path, monkeypatch)
    busy = ["other programs are using the GPU (90% busy)"]

    def pending(*a, **k):
        if busy:
            raise embedder_mod.EmbeddingPaused(busy[0])
        return 0

    monkeypatch.setattr(embedder_mod, "embed_pending", pending)
    monkeypatch.setattr(col, "embedder", lambda: None)
    assert col.embed(force_now=False) == 0
    assert col.status["paused"] == busy[0]
    busy.clear()
    col._last_embed = 0.0
    col.embed()
    assert "paused" not in col.status


def test_map_rebuild_waits_while_memory_is_short(tmp_path, monkeypatch):
    col = _collector(tmp_path, monkeypatch)
    monkeypatch.setattr(col, "_map_due", lambda: True)
    monkeypatch.setattr(collector_mod.pressure, "memory_blocker", lambda starting=True: "memory is under pressure")
    col.start_map_build()
    assert col._map_thread is None


def test_foreground_embedding_survives_a_pause(tmp_path, monkeypatch):
    """`agent-replay sync --embed` and `map` keep going when the GPU is busy."""
    from agent_replay.sessions import embedder as embedder_mod

    col = _collector(tmp_path, monkeypatch)

    def pending(*a, **k):
        exc = embedder_mod.EmbeddingPaused("other programs are using the GPU")
        exc.sessions_done = 3
        raise exc

    monkeypatch.setattr(embedder_mod, "embed_pending", pending)
    monkeypatch.setattr(col, "embedder", lambda: None)
    assert col.embed(force_now=True) == 3  # sessions embedded before the pause still count
    assert col.status["paused"] == "other programs are using the GPU"


def test_a_failed_embedding_run_is_retried_next_cycle(tmp_path, monkeypatch):
    from agent_replay.sessions import embedder as embedder_mod

    col = _collector(tmp_path, monkeypatch)
    calls = []

    def pending(*a, **k):
        calls.append(1)
        raise embedder_mod.EmbeddingError("llama-server or model missing")

    monkeypatch.setattr(embedder_mod, "embed_pending", pending)
    monkeypatch.setattr(col, "embedder", lambda: None)
    for _ in range(2):
        try:
            col.embed()
        except embedder_mod.EmbeddingError:
            pass
    assert len(calls) == 2  # not skipped by the interval, so its error isn't cleared unseen
