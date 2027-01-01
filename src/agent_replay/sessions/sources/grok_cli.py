"""Grok CLI (xAI's ``grok``): ``~/.grok/sessions/<url-encoded cwd>/<sessionId>/``.

Each session directory holds ``chat_history.jsonl`` (``{"type": "system"|"user"|"assistant"|
"tool", "content": …}``; injected reminders carry ``synthetic_reason``) and
``summary.json`` (cwd, model, agent, times). The CLI creates a directory for every start,
so most hold only the system prompt; those are not copied. The prompt the user typed is
the ``<user_query>`` block of a user record.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

import orjson

from ..archive import MirrorRoot
from ..model import Msg, json_text, outcome_text, parse_ts, to_text
from .base import HostImport, ParseJob, Source, home

SRC = "grok-cli"
SESSIONS = home(".grok", "sessions")
_QUERY_RE = re.compile(r"<user_query>(.*?)(?:</user_query>|\Z)", re.S)


def has_conversation(chat_history: Path) -> bool:
    """True if a session has anything beyond the system prompt and injected reminders."""
    try:
        with open(chat_history, "rb") as f:
            for line in f:
                try:
                    d = orjson.loads(line)
                except orjson.JSONDecodeError:
                    continue
                t = d.get("type") or d.get("role")
                if t in ("assistant", "tool") or (t == "user" and not d.get("synthetic_reason")):
                    return True
    except OSError:
        return False
    return False


def _roots(sessions: Path, prefix: str) -> list[MirrorRoot]:
    def include(rel: str) -> bool:
        parts = rel.split("/")
        if len(parts) != 3 or parts[2] not in ("chat_history.jsonl", "summary.json"):
            return False
        return has_conversation(sessions / parts[0] / parts[1] / "chat_history.jsonl")

    return [MirrorRoot(SRC, sessions, f"{prefix}/sessions", include=include)]


def _blocks(content) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [b for b in content or [] if isinstance(b, dict)]


class GrokCliSource(Source):
    name = SRC
    label = "Grok CLI"
    parser_version = 2
    incremental = False

    def mirror_roots(self) -> list[MirrorRoot]:
        return _roots(SESSIONS, SRC)

    def host_import(self, imp: HostImport) -> list[str]:
        return imp.mirror(_roots(imp.profile / ".grok" / "sessions", imp.prefix(SRC)))

    def handles(self, rel: str) -> bool:
        return rel.startswith(SRC + "/") and rel.endswith("/chat_history.jsonl")

    def parse(self, job: ParseJob) -> None:
        native = job.path.parent.name
        sid = f"grok-cli:{native}"
        try:
            summary = orjson.loads(job.sibling("summary.json").read_bytes())
        except (OSError, orjson.JSONDecodeError):
            summary = {}
        info = summary.get("info") or {}
        model = summary.get("current_model_id")
        job.session(sid, SRC, harness="Grok CLI", origin="human", root_id=sid, native_id=native,
                    project=info.get("cwd") or unquote(job.path.parent.parent.name),
                    title=summary.get("title") or summary.get("session_summary") or None, title_rank=2,
                    started_at=parse_ts(summary.get("created_at")), updated_at=parse_ts(summary.get("updated_at")),
                    agent_name=summary.get("agent_name"), reasoning_effort=summary.get("reasoning_effort"))
        mk = dict(author_kind="model", author=model, model=model)
        for offset, length, d in job.json_lines():
            base = dict(raw_ref=job.ref(offset, length), ts=parse_ts(d.get("timestamp") or d.get("created_at")))
            nid = str(d.get("id") or offset)
            t = d.get("type") or d.get("role")
            if t == "system":
                text = to_text(d.get("content"))
                if text.strip():
                    job.message(sid, Msg("context", text, nid, tool="system_prompt", **base))
            elif t == "user":
                self._user(job, sid, nid, d, base)
            elif t == "assistant":
                for i, b in enumerate(_blocks(d.get("content"))):
                    bt = b.get("type")
                    if bt in ("thinking", "reasoning") and (b.get("thinking") or b.get("text")):
                        job.message(sid, Msg("thinking", b.get("thinking") or b["text"], f"{nid}:{i}", **mk, **base))
                    elif bt == "text" and (b.get("text") or "").strip():
                        job.message(sid, Msg("output", b["text"], f"{nid}:{i}", **mk, **base))
                    elif bt in ("tool_use", "tool_call", "function_call"):
                        args = b.get("input") if "input" in b else b.get("arguments")
                        job.message(sid, Msg("tool_call", args if isinstance(args, str) else json_text(args),
                                             str(b.get("id") or f"{nid}:{i}"), tool=b.get("name"), **mk, **base))
                if (d.get("reasoning_content") or "").strip():
                    job.message(sid, Msg("thinking", d["reasoning_content"], f"{nid}:reasoning", **mk, **base))
                for tc in d.get("tool_calls") or []:
                    fn = (tc or {}).get("function") or {}
                    job.message(sid, Msg("tool_call", fn.get("arguments") or json_text(tc), str(tc.get("id") or nid),
                                         tool=fn.get("name") or tc.get("name"), **mk, **base))
            elif t in ("tool", "tool_result"):
                text = to_text(d.get("content") if "content" in d else d.get("output"))
                job.message(sid, Msg("tool_result", outcome_text(text, d), f"res:{d.get('tool_call_id') or nid}", author_kind="tool",
                                     tool=d.get("name"), **base))

    @staticmethod
    def _user(job, sid, nid, d, base) -> None:
        if d.get("synthetic_reason"):
            text = to_text(d.get("content"))
            if text.strip():
                job.message(sid, Msg("context", text, nid, tool=str(d["synthetic_reason"]), **base))
            return
        texts, ctx = [], []
        for b in _blocks(d.get("content")):
            if b.get("type") in ("image", "image_url"):
                texts.append("[image]")
                continue
            text = b.get("text") or ""
            m = _QUERY_RE.search(text)
            if m:
                texts.append(m.group(1).strip())
                rest = (text[: m.start()] + text[m.end():]).strip()
                if rest:
                    ctx.append(rest)
            elif text.lstrip().startswith("<"):
                ctx.append(text)
            else:
                texts.append(text)
        if ctx:
            job.message(sid, Msg("context", "\n\n".join(ctx), f"{nid}:ctx", **base))
        text = "\n".join(t for t in texts if t).strip()
        if text:
            job.message(sid, Msg("user", text, nid, author_kind="human", author="human", **base))
