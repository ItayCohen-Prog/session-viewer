import numpy as np

from agent_replay.sessions.config import Config
from agent_replay.sessions.embedder import Embedder, embed_pending, embedding_tag, load_vectors


class _Flaky(Embedder):
    """Fails on texts containing 'bad'."""

    name = "test"
    model = "flaky"

    def embed_partial(self, texts):
        out = []
        for t in texts:
            if "bad" in t:
                out.append(None)
            else:
                v = np.ones(8, dtype=np.float32)
                out.append(v / np.linalg.norm(v))
        return out


def _seed(conn):
    conn.execute("INSERT INTO sessions(id, source, n_messages, updated_at) VALUES ('s1','t',1,0)")
    for i, text in enumerate(["good one", "bad one", "good two"]):
        conn.execute("INSERT INTO segments(session_id, idx, text, text_hash) VALUES ('s1',?,?,?)", (i, text, f"h{i}"))


def test_failed_texts_stay_pending_and_are_never_zero_vectors(env):
    conn, archive, tmp = env
    _seed(conn)
    emb = _Flaky(Config())
    embed_pending(conn, emb, quiet_seconds=0)
    rows = conn.execute("SELECT g.text, e.vec FROM segments g LEFT JOIN embeddings e ON e.segment_id=g.id").fetchall()
    stored = {r[0]: r[1] for r in rows}
    assert stored["bad one"] is None
    for t in ("good one", "good two"):
        v = np.frombuffer(stored[t], dtype=np.float16).astype(np.float32)
        assert abs(np.linalg.norm(v) - 1) < 1e-2
    ids, mat = load_vectors(conn, emb.tag)
    assert len(ids) == 2 and mat.shape == (2, 8)


def test_tag_tracks_settings_that_change_vectors():
    a = Config()
    b = Config()
    b.embedding.instruction = "Instruct: something else\nQuery: "
    c = Config()
    c.embedding.backend = "openai"
    d = Config()
    d.embedding.backend = "openai"
    d.embedding.openai_dimensions = 256
    tags = {embedding_tag(x) for x in (a, b, c, d)}
    assert len(tags) == 4


def _local(tmp_path, monkeypatch, background):
    from agent_replay.sessions import embedder as embedder_mod

    cfg = Config(data_dir=tmp_path, archive_dir=tmp_path / "archive", openai_key_file=None)
    emb = embedder_mod.LocalEmbedder(cfg)
    emb.background = background
    started = []
    monkeypatch.setattr(embedder_mod.embed_service, "healthy", lambda cfg, timeout=1.0: False)
    monkeypatch.setattr(embedder_mod.embed_service, "ensure_running", lambda cfg: started.append(1) or False)
    monkeypatch.setattr(embedder_mod.pressure, "gpu_blocker", lambda starting=True: "other programs are using the GPU")
    return emb, started


def test_background_embedding_waits_for_a_free_gpu(tmp_path, monkeypatch):
    import pytest

    from agent_replay.sessions.embedder import EmbeddingPaused

    emb, started = _local(tmp_path, monkeypatch, background=True)
    with pytest.raises(EmbeddingPaused, match="other programs"):
        emb.embed_partial(["x"])
    assert started == []  # never tried to load the model


def test_a_search_still_tries_to_start_the_server(tmp_path, monkeypatch):
    import pytest

    from agent_replay.sessions.embedder import EmbeddingError, EmbeddingPaused

    emb, started = _local(tmp_path, monkeypatch, background=False)
    with pytest.raises(EmbeddingError) as info:
        emb.embed_partial(["x"])
    assert started == [1] and not isinstance(info.value, EmbeddingPaused)


def test_a_pause_keeps_count_of_what_was_already_embedded(env):
    import pytest

    from agent_replay.sessions.embedder import EmbeddingPaused

    conn, archive, tmp = env
    conn.execute("INSERT INTO sessions(id, source, n_messages, updated_at) VALUES ('s1','t',1,0), ('s2','t',1,0)")
    conn.execute("INSERT INTO segments(session_id, idx, text, text_hash) VALUES ('s1',0,'one','h1'), ('s2',0,'two','h2')")

    class _PausesSecond(_Flaky):
        calls = 0

        def embed_partial(self, texts):
            self.calls += 1
            if self.calls == 2:
                raise EmbeddingPaused("other programs are using the GPU")
            return super().embed_partial(texts)

    with pytest.raises(EmbeddingPaused) as info:
        embed_pending(conn, _PausesSecond(Config()), quiet_seconds=0, batch=1)
    assert info.value.sessions_done == 1
    assert conn.execute("SELECT count(*) FROM embeddings").fetchone()[0] == 1
