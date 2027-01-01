import os
from pathlib import Path

import orjson
import pytest

from agent_replay.sessions.archive import Archive
from agent_replay.sessions.db import connect_writer
from agent_replay.sessions.indexer import Indexer


@pytest.fixture(autouse=True)
def no_host_models(tmp_path_factory, monkeypatch):
    """The developer's own Codex model list must not change what a test selects."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path_factory.mktemp("codex")))


@pytest.fixture
def env(tmp_path: Path):
    """An isolated archive + index."""
    conn = connect_writer(tmp_path / "index.db")
    archive = Archive(conn, tmp_path / "archive")
    return conn, archive, tmp_path


def write_jsonl(path: Path, rows: list[dict], mode: str = "wb") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode) as f:
        for r in rows:
            f.write(orjson.dumps(r) + b"\n")


def index_paths(conn, archive, sources, rels):
    for rel in rels:
        p = archive.path(rel)
        size = os.path.getsize(p)
        conn.execute(
            "INSERT INTO archive_files(path, source, origin, size) VALUES (?,?,?,?) "
            "ON CONFLICT(path) DO UPDATE SET size=excluded.size",
            (rel, rel.split("/")[0], str(p), size),
        )
    idx = Indexer(conn, archive, sources)
    idx.run()
    idx.finalize()
    return idx
