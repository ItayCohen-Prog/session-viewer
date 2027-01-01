"""Bounded, query-only access to the collector's normalized index."""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path

import orjson

from .sessions.config import load_config
from .sessions.db import connect_reader
from .sessions.labeler import redact
from .sessions.model import diagnostic_channels


class IndexMissing(FileNotFoundError):
    """The collector hasn't created the selected index yet."""


def default_db_path() -> Path:
    if path := os.environ.get("AGENT_REPLAY_DB"):
        return Path(path)
    if directory := os.environ.get("SESSION_VIEWER_DATA_DIR"):
        return Path(directory) / "index.db"
    return load_config().db_path


_FAILURE_PREFIX = re.compile(r"^(?:\[(?:exit -?[1-9]\d*|failed|error|cancelled|canceled)\]\s*)+", re.I)


def diagnostic_text(text: str, tool: str | None) -> str:
    """Recover line boundaries for mining, without changing the indexed transcript.

    Only inspect a payload after the importer marks a failure. Successful stdout
    can itself be JSON describing another program's results.
    """
    prefix = _FAILURE_PREFIX.match(text)
    if not prefix and tool != "error":
        return text
    payload = text[prefix.end() :] if prefix else text.lstrip()
    if not payload.startswith(("{", "[")):
        return text
    try:
        data = orjson.loads(payload)
    except orjson.JSONDecodeError:
        return text
    body = diagnostic_channels(data)
    if not body:
        return text
    return (prefix.group().rstrip() + "\n" if prefix else "") + body


# Bounded repeats keep this linear on long logs. What comes before the word does not matter.
_SECRET_NAME = (
    r"(?:(?:passw(?:or)?d|passphrase|passcode|secret|credential|token(?!s|iz|_count|_limit|_usage))[\w-]{0,40}"
    r"|(?:api|access|account|private|signing|encryption|auth|master|service|license|ssh)[ _-]?key[\w-]{0,40}"
    r"|(?<![a-z])(?:pass|pwd|pw|pat)"
    r"|(?-i:(?<![A-Za-z0-9_])[A-Z][A-Z0-9_]{0,60}_KEY))"
)
_VALUE = r"(?:(\\*[\"'`]).*?(?:\2|$)|[^\s,;\"'`\\]+)"
# "API key: never print it" is an instruction about a secret, not a secret.
_RULE = r"(?!(?:never|always|do not|don't|must|only|ask) +[a-z]+\b)"
_MASKS = (
    (r"\bBearer\s+[^\s,;\"']+", "Bearer [redacted]"),
    (r"\b([a-z][a-z\d+.-]{0,20}://[^\s:/@]{0,80}:)[^\s/@]+(?=@)", r"\1[redacted]"),
    # NAME=value, name: value, "name": "value", and the same inside an escaped string.
    (rf"(?m)({_SECRET_NAME}\\*[\"']?[ \t]*[:=]+>?[ \t]*){_RULE}{_VALUE}", r"\1[redacted]"),
    # "the token is abc123", "the password for prod is abc123" and "auth_token abc123"
    (
        rf"({_SECRET_NAME}[ \t]+(?:(?:(?:for|on|of|to)[ \t]+(?:[\w.-]{{1,60}}[ \t]+){{1,3}})?(?:is|was)[ \t]+)?[\"'`]?)(?=[^\s\d]*\d)(?=[^\sa-z]*[a-z])[\w+/=.-]{{6,}}",
        r"\1[redacted]",
    ),
    (rf"(?m)(?<![\w-])(--?[\w-]{{0,40}}?{_SECRET_NAME}[ \t]+)(?!-){_VALUE}", r"\1[redacted]"),
    (r"(\s(?:-u|--user)[ \t=]+[\"']?[^\s:\"']{1,80}:)(?!\d+(?:\s|$))[^\s\"']+", r"\1[redacted]"),
    (rf"(<{_SECRET_NAME}>)[^<\n]+(?=</)", r"\1[redacted]"),
    (r"(\bredis-cli\s[^\n|;]{0,200}?(?-i:(?<=\s)-a)\s*)\S+", r"\1[redacted]"),
    (r"(\bsshpass\s+-p\s*)\S+", r"\1[redacted]"),
    (r"(\b(?:mysql|mariadb)[\w-]{0,20}\s[^\n|;]{0,200}?(?-i:(?<=\s)-p))[^\s\"']+", r"\1[redacted]"),
    # Signed links and webhooks carry their secret in the address.
    (r"([?&](?:[\w-]{0,40}[_-])?(?:key|sig|signature|auth|code)=)[^&\s\"'`<>)]+", r"\1[redacted]"),
    (r"(hooks\.slack\.com/[a-z]+/|/api/webhooks/|api\.telegram\.org/bot)[^\s\"'`<>)]+", r"\1[redacted]"),
    (r"\b(?:sk|pk|rk|whsec)_(?:live|test|[a-z]+)_\w{8,}|\bwhsec_\w{8,}", "[redacted]"),
    # Long random strings. Session IDs and commit hashes have no capitals.
    (r"(?-i:(?<![\w-])(?=[\w-]*[a-z])(?=[\w-]*[A-Z])(?=(?:[\w-]*?\d){3})[\w-]{24,}\b)", "[redacted]"),
)
_MASKS = tuple((re.compile(pattern, re.I), new) for pattern, new in _MASKS)


def mask(text: str | None) -> str:
    """Mask before clipping. Snippets can still contain private information."""
    text = text or ""
    for pattern, new in _MASKS:
        text = pattern.sub(new, text)
    return redact(text)


def excerpt(text: str | None, limit: int = 240) -> str:
    clean = " ".join(mask(text).split())
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


_COLUMNS = (
    "id, hidden, source, harness, provider, model, models, title, project, n_messages, updated_at, content_version, "
    "CASE WHEN json_valid(extra) THEN json_extract(extra, '$.prompts_only') END AS prompts_only"
)
_VISIBLE = "n_messages > 0 AND hidden=0"


def model_names(row) -> list[str]:
    """Every model a session used. Older rows may only name the last one."""
    return orjson.loads(row["models"] or b"[]") or ([row["model"]] if row["model"] else [])


class Index:
    def __init__(self, conn: sqlite3.Connection, path: Path):
        self.conn = conn
        self.path = path

    @classmethod
    def open(cls, path: Path | None = None) -> Index:
        path = path or default_db_path()
        if not path.is_file():
            raise IndexMissing(f"index not found at {path}; run 'agent-replay collect' first")
        conn = connect_reader(path)
        # Keep a consistent view if the collector commits during a report.
        conn.execute("BEGIN")
        return cls(conn, path)

    def close(self) -> None:
        self.conn.close()

    def visible_sessions(
        self, source=None, project=None, limit=None, selection=None
    ) -> list[sqlite3.Row]:
        """Filter on metadata first, so an excluded model never costs a transcript read."""
        rows = self.conn.execute(
            f"SELECT {_COLUMNS} FROM sessions WHERE {_VISIBLE} "
            "AND (? IS NULL OR source=?) AND (? IS NULL OR project=?) "
            "ORDER BY updated_at DESC, id",
            (source, source, project, project),
        ).fetchall()
        if selection is not None:
            kept = [row for row in rows if any(map(selection.includes, model_names(row) or [None]))]
            selection.sessions_excluded = len(rows) - len(kept)
            rows = kept
        return rows[:limit]

    def session(self, session_id: str) -> sqlite3.Row | None:
        return self.conn.execute(
            f"SELECT {_COLUMNS} FROM sessions WHERE {_VISIBLE} AND id=?", (session_id,)
        ).fetchone()

    def messages(self, session_id: str):
        """Include inbound delegations as prompts, following Indexer.message turn boundaries."""
        return self.conn.execute(
            "SELECT seq, kind, final, tool, direction, author, CASE WHEN kind!='output' THEN text END AS text "
            "FROM messages WHERE session_id=? AND inherited=0 "
            "AND (kind IN ('user','tool_result','event','output') "
            "OR (kind='agent' AND direction='in')) ORDER BY seq, id",
            (session_id,),
        )

    def raw_record(self, ref: str, *, max_bytes: int | None = None):
        """Read one archived record without letting its reference escape the archive."""
        config = load_config()
        root = (
            config.archive_dir if config.db_path == self.path else self.path.parent / "archive"
        ).resolve()
        try:
            name, offset, length = ref.rsplit(":", 2)
            path = (root / name).resolve()
            size = int(length)
            if (
                not path.is_relative_to(root)
                or size <= 0
                or (max_bytes is not None and size > max_bytes)
            ):
                return None
            with path.open("rb") as file:
                file.seek(int(offset))
                return orjson.loads(file.read(size))
        except (OSError, ValueError):
            return None

    def full_text(self, row) -> str:
        """Read a capped message back from the local archive. Fall back to the indexed text."""
        text = row["text"] or ""
        if len(text) >= (row["text_len"] or 0) or not row["raw_ref"]:
            return text
        pending = [self.raw_record(row["raw_ref"])]
        best = text
        while pending:
            value = pending.pop()
            if isinstance(value, str):
                if value.lstrip().startswith(text[:120]) and len(value) > len(best):
                    best = value
            elif isinstance(value, dict | list):
                pending.extend(value.values() if isinstance(value, dict) else value)
        return best

    def turn_model(self, session_id: str, prompt_seq: int) -> str | None:
        """Use only this turn's last recorded respondent, never a later session majority."""
        model = None
        rows = self.conn.execute(
            "SELECT kind,model,tool FROM messages WHERE session_id=? AND inherited=0 AND seq>? "
            "AND (kind IN ('user','tool_call','output') OR (kind='agent' AND direction='in') "
            "OR (kind='event' AND tool IN ('run_status','run_interrupt_request','run_interrupt_result','error','missing_prompt'))) "
            "ORDER BY seq,id",
            (session_id, prompt_seq),
        )
        for row in rows:
            if row["kind"] in ("user", "agent") or (
                row["kind"] == "event" and row["tool"] == "missing_prompt"
            ):
                break
            if row["model"] and row["model"] != "<synthetic>":
                model = row["model"]
        return excerpt(model) or None

    def masked_message(self, session_id: str, seq: int, kind: str) -> str:
        row = self.conn.execute(
            "SELECT text,tool FROM messages WHERE session_id=? AND seq=? AND kind=? AND inherited=0",
            (session_id, seq, kind),
        ).fetchone()
        if not row:
            return ""
        text = row["text"] or ""
        return mask(diagnostic_text(text, row["tool"]) if kind == "tool_result" else text)

    def search_sessions(self, query: str, limit: int = 10) -> list[dict]:
        """Return metadata only. FTS snippets can split a credential before masking."""
        query = query.strip()
        if not query:
            return []
        terms = re.findall(r"\w+", query[:512])[:12]
        where = (
            "instr(lower(title),lower(?)) OR instr(lower(project),lower(?)) OR instr(lower(id),lower(?))"
        )
        params = [query] * 3
        if terms:
            where += """ OR id IN (
                SELECT m.session_id FROM messages_fts JOIN messages m ON m.id=messages_fts.rowid
                WHERE messages_fts MATCH ? AND m.inherited=0 AND m.kind IN ('user','output')
            )"""
            params.append(" ".join(f'"{t}"' for t in terms))
        rows = self.conn.execute(
            f"SELECT {_COLUMNS} FROM sessions WHERE {_VISIBLE} AND ({where}) "
            "ORDER BY updated_at DESC, id LIMIT ?",
            (*params, max(1, min(limit, 50))),
        )
        return [
            dict(
                session_id=r["id"],
                source=r["source"],
                project=excerpt(r["project"]),
            )
            for r in rows
        ]
