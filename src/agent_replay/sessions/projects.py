"""Group working directories into projects (worktrees fold into their repository)."""

from __future__ import annotations

import os
import re
from functools import lru_cache

HOME = os.path.expanduser("~")

_T3_WT = re.compile(r"/\.t3/worktrees/([^/]+)/")
_CODEX_WT = re.compile(r"/\.codex/worktrees/([^/]+)/?([^/]*)")
_NESTED_WT = re.compile(r"^(.*?)/\.(?:claude|codex|cursor)/worktrees/[^/]+")
_DATE_SUFFIX = re.compile(r"(-\d{6,}.*|-\d+(-.*)?)$")
# Folders whose sub-folders are separate projects (~/Videos/Edited Together/<project>/...).
_CONTAINERS = {"Videos": 3, "Documents": 2, "Downloads": 2, "Pictures": 2, "Desktop": 2}
SOURCE_PLACES = {"aria": "Aria voice", "grok-bot": "Grok Bot", "cursor": "Cursor"}


@lru_cache(maxsize=4096)
def _git_main_repo(path: str) -> str | None:
    """For a git worktree checkout, the path of the main repository."""
    try:
        with open(os.path.join(path, ".git"), encoding="utf-8") as f:
            line = f.readline().strip()
    except OSError:
        return None
    m = re.match(r"gitdir:\s*(.+?)/\.git/worktrees/", line)
    return m.group(1) if m else None


def project_group(path: str | None, source: str | None = None) -> tuple[str, str]:
    """Return (group key, display label) for a session's working directory."""
    if not path:
        place = SOURCE_PLACES.get(source or "")
        return (f"(none):{source}", place) if place else ("(none)", "(no project)")
    p = path.rstrip("/") or "/"
    m = _NESTED_WT.match(p)
    if m and m.group(1) != HOME:  # <repo>/.claude/worktrees/agent-xyz → <repo>
        return project_group(m.group(1), source)
    m = _T3_WT.search(p + "/")
    if m:
        return f"repo:{m.group(1)}", m.group(1)
    m = _CODEX_WT.search(p)
    if m:
        name, sub = m.group(1), m.group(2)
        main = _git_main_repo(p)
        if main:
            repo = os.path.basename(main)
        elif sub:
            repo = sub
        else:
            repo = _DATE_SUFFIX.sub("", name).split("-")[0] or name
        return f"repo:{repo}", repo
    if "/.t3/scratch/" in p + "/":
        return "t3-scratch", "T3 scratch"
    if "/.local/share/aria/" in p + "/":
        return "aria-tasks", "Aria tasks"
    if p.startswith("/tmp/") or p == "/tmp":
        return "tmp", "/tmp"
    if p == HOME:
        return "~", "~ (home)"
    if p.startswith(HOME + "/"):
        rel = p[len(HOME) + 1:]
        parts = rel.split("/")
        # ~/Work/projects/<area>/<repo>/... → the repository
        if len(parts) >= 4 and parts[0] == "Work" and parts[1] == "projects":
            return f"repo:{parts[3]}", parts[3]
        if parts[0] == ".t3" and len(parts) >= 3 and parts[1] == "projects":
            return f"repo:{parts[2]}", parts[2]
        depth = _CONTAINERS.get(parts[0])
        if depth and len(parts) > depth:
            rel = "/".join(parts[:depth])
            return os.path.join(HOME, rel), "~/" + rel
        return p, "~/" + rel
    # Windows paths from imported hosts.
    win = re.match(r"^[A-Za-z]:\\Users\\[^\\]+\\(.*)$", p)
    if win:
        parts = [x for x in win.group(1).split("\\") if x]
        if not parts:
            return "win:~", "~ (Windows home)"
        name = parts[:4][-1]
        return f"repo:{name}", name
    return p, p
