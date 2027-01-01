"""SQLite index. The collector is the only writer; the web server opens it read-only."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

-- One row per artifact copied into the archive folder.
CREATE TABLE IF NOT EXISTS archive_files (
    path TEXT PRIMARY KEY,            -- relative to the archive dir
    source TEXT NOT NULL,
    origin TEXT,                      -- where it was copied from
    size INTEGER DEFAULT 0,
    origin_dev INTEGER, origin_ino INTEGER, origin_size INTEGER, origin_mtime REAL,
    head_hash TEXT, tail_hash TEXT,
    synced_at REAL,
    origin_missing INTEGER DEFAULT 0, -- upstream copy is gone; the archive keeps it
    versions INTEGER DEFAULT 0,       -- earlier divergent copies kept under .versions/
    indexed_size INTEGER DEFAULT 0,
    index_generation INTEGER DEFAULT 0,
    parse_state TEXT,
    index_error TEXT
);
CREATE INDEX IF NOT EXISTS archive_files_source ON archive_files(source);

-- Free-form cursors for database-backed sources.
CREATE TABLE IF NOT EXISTS cursors (source TEXT, key TEXT, value TEXT, PRIMARY KEY (source, key));

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,             -- claude-code | codex | t3 | cursor | grok-bot | aria
    harness TEXT,                     -- what ran it: "Claude Code CLI", "T3 Code", "codex exec", ...
    provider TEXT,
    model TEXT,
    models TEXT,                      -- JSON array
    providers TEXT,                   -- JSON array
    title TEXT,
    project TEXT,
    git_branch TEXT,
    started_at REAL,
    updated_at REAL,
    parent_id TEXT,
    root_id TEXT,
    relation TEXT,                    -- subagent | delegated | fork | spawned | resumed
    origin TEXT,                      -- human | model | program
    archive_path TEXT,
    counts TEXT,                      -- JSON {kind: n}
    n_messages INTEGER DEFAULT 0,
    extra TEXT,                       -- JSON
    content_version INTEGER DEFAULT 0,
    segmented_version INTEGER DEFAULT -1,
    last_output_id INTEGER,           -- open turn's latest output (gets final=1)
    hidden INTEGER DEFAULT 0          -- duplicate views (e.g. a T3 thread that mirrors a native session)
);
CREATE INDEX IF NOT EXISTS sessions_parent ON sessions(parent_id);
CREATE INDEX IF NOT EXISTS sessions_updated ON sessions(updated_at);
CREATE INDEX IF NOT EXISTS sessions_project ON sessions(project);

CREATE TABLE IF NOT EXISTS links (
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    kind TEXT NOT NULL,               -- subagent | delegated | context_transfer | mirror | fork
    message_uid TEXT,
    ts REAL,
    PRIMARY KEY (src, dst, kind)
);
CREATE INDEX IF NOT EXISTS links_dst ON links(dst);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    uid TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    ts REAL,
    kind TEXT NOT NULL,               -- user | agent | thinking | output | tool_call | tool_result | context | event
    final INTEGER DEFAULT 0,          -- last visible output of a turn
    author_kind TEXT,                 -- human | model | program | tool | system
    author TEXT,
    recipient TEXT,
    direction TEXT,                   -- agent messages: in | out
    provider TEXT,
    model TEXT,
    tool TEXT,
    link_session TEXT,
    nkey TEXT,                        -- cross-session identity of copied history
    text TEXT,
    text_len INTEGER DEFAULT 0,       -- original length before truncation
    inherited INTEGER DEFAULT 0,      -- copied in from a parent or earlier session
    src TEXT,                         -- archive file the message was parsed from
    raw_ref TEXT                      -- archive_path:offset:length of the source record
);
CREATE INDEX IF NOT EXISTS messages_src ON messages(src);
CREATE INDEX IF NOT EXISTS messages_model_counts ON messages(model, provider, inherited) WHERE model IS NOT NULL;
CREATE INDEX IF NOT EXISTS messages_session ON messages(session_id, seq);
CREATE INDEX IF NOT EXISTS messages_kind_model ON messages(kind, model);
CREATE INDEX IF NOT EXISTS messages_provider ON messages(provider, kind);
CREATE INDEX IF NOT EXISTS messages_ts ON messages(ts);
CREATE INDEX IF NOT EXISTS messages_nkey ON messages(nkey) WHERE nkey IS NOT NULL;
CREATE INDEX IF NOT EXISTS messages_link ON messages(link_session) WHERE link_session IS NOT NULL;

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    text, content='messages', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages
    WHEN new.kind NOT IN ('tool_result', 'context') BEGIN
    INSERT INTO messages_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE OF text, kind ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, text)
        SELECT 'delete', old.id, old.text WHERE old.kind NOT IN ('tool_result', 'context');
    INSERT INTO messages_fts(rowid, text)
        SELECT new.id, new.text WHERE new.kind NOT IN ('tool_result', 'context');
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages
    WHEN old.kind NOT IN ('tool_result', 'context') BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

-- Embedding units. idx = -1 is the whole-session digest; idx >= 0 are turns.
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    first_seq INTEGER,
    last_seq INTEGER,
    ts REAL,
    label TEXT,
    text TEXT,
    text_hash TEXT,
    UNIQUE (session_id, idx)
);

CREATE TABLE IF NOT EXISTS embeddings (
    segment_id INTEGER PRIMARY KEY,
    model TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL                 -- float16, L2-normalised
);

-- The semantic map, rebuilt by the mapper.
CREATE TABLE IF NOT EXISTS map_sessions (
    session_id TEXT PRIMARY KEY,
    x REAL, y REAL,
    ux REAL, uy REAL,                 -- raw layout coordinates, reused to keep the map stable
    topic_path TEXT                   -- JSON list of topic ids, broadest first
);
CREATE TABLE IF NOT EXISTS map_edges (
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    kind TEXT NOT NULL,               -- subagent | delegated | fork | similar
    weight REAL,
    PRIMARY KEY (src, dst, kind)
);
CREATE TABLE IF NOT EXISTS map_segments (
    segment_id INTEGER PRIMARY KEY,
    session_id TEXT,
    x REAL, y REAL,
    subtopic INTEGER
);
CREATE TABLE IF NOT EXISTS topics (
    id INTEGER PRIMARY KEY,
    level INTEGER NOT NULL,           -- 0 = broadest
    parent_id INTEGER,
    label TEXT,
    keywords TEXT,
    x REAL, y REAL,
    radius REAL,
    size INTEGER,
    signature TEXT                    -- member fingerprint, used to reuse labels
);
CREATE TABLE IF NOT EXISTS session_subtopics (
    session_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    label TEXT,
    x REAL, y REAL,
    size INTEGER,
    PRIMARY KEY (session_id, idx)
);
CREATE TABLE IF NOT EXISTS label_cache (signature TEXT PRIMARY KEY, label TEXT, created_at REAL);
"""


def _tune(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA busy_timeout=60000")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-65536")


# Columns added after the first release: (table, column, declaration).
MIGRATIONS = [
    ("map_sessions", "ux", "REAL"),
    ("map_sessions", "uy", "REAL"),
    ("sessions", "gen_title", "TEXT"),  # model-written title when the tool gave none
    ("topics", "same_as_parent", "INTEGER DEFAULT 0"),  # cluster does not split at this level
    ("archive_files", "verified", "INTEGER DEFAULT 1"),  # 0: appended after a sampled check only
]


def connect_writer(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    _tune(conn)
    conn.executescript(SCHEMA)
    for table, column, decl in MIGRATIONS:
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
    conn.execute(
        "INSERT INTO meta(key, value) VALUES ('schema_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (str(SCHEMA_VERSION),),
    )
    return conn


def connect_reader(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _tune(conn)
    conn.execute("PRAGMA query_only=ON")
    return conn


def get_meta(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )
