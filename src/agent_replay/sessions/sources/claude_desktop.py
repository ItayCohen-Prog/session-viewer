"""Claude desktop app session records (``%APPDATA%\\Claude`` / ``~/.config/Claude``).

``claude-code-sessions/<account>/<org>/local_<id>.json`` (Code tab) and
``local-agent-mode-sessions/<account>/<org>/local_<id>.json`` (Cowork) describe each
desktop session: title, model, working folder, times and ``cliSessionId``, the Claude Code
session that holds the transcript (``claude:<cliSessionId>``). These records add the
desktop title and settings to that session; the transcript itself is parsed by the Claude
Code source (Cowork transcripts are imported under ``claude-code/hosts/<host>/cowork/``).
"""

from __future__ import annotations

import orjson

from ..archive import MirrorRoot
from ..model import parse_ts
from .base import HostImport, ParseJob, Source, home

SRC = "claude-desktop"
KINDS = {"claude-code-sessions": "code", "local-agent-mode-sessions": "cowork"}


def _roots(app, prefix: str) -> list[MirrorRoot]:
    def include(rel: str) -> bool:
        parts = rel.split("/")
        return len(parts) == 3 and parts[2].startswith("local_") and parts[2].endswith(".json")

    return [MirrorRoot(SRC, app / d, f"{prefix}/{kind}", include=include, prune_dirs=frozenset({"skills-plugin"}))
            for d, kind in KINDS.items()]


class ClaudeDesktopSource(Source):
    name = SRC
    label = "Claude desktop"
    parser_version = 1
    incremental = False

    def mirror_roots(self) -> list[MirrorRoot]:
        return _roots(home(".config", "Claude"), SRC)

    def host_import(self, imp: HostImport) -> list[str]:
        app = imp.first("AppData/Roaming/Claude", ".config/Claude")
        return imp.mirror(_roots(app, imp.prefix(SRC))) if app is not None else []

    def handles(self, rel: str) -> bool:
        return rel.startswith(SRC + "/") and rel.endswith(".json")

    def parse(self, job: ParseJob) -> None:
        try:
            d = orjson.loads(job.read_all())
        except orjson.JSONDecodeError:
            return
        cli = d.get("cliSessionId") if isinstance(d, dict) else None
        if not cli:
            return
        kind = job.inner.split("/")[1]
        job.session(
            f"claude:{cli}", "claude-code", title=d.get("title"), title_rank=2,
            desktop_session=d.get("sessionId"), desktop_mode=kind, desktop_model=d.get("model"),
            desktop_cwd=d.get("cwd"), desktop_archived=d.get("isArchived"),
            started_at=parse_ts(d.get("createdAt")),
        )
