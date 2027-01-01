"""Gemini CLI: ``~/.gemini/tmp/<project>/chats/session-<time>-<id8>.json``.

Each file is a whole conversation, rewritten as it grows: ``{"sessionId", "projectHash",
"startTime", "lastUpdated", "messages": [...]}``. Messages are ``user`` (content blocks),
``gemini`` (text, ``thoughts``, ``toolCalls`` with their results, ``model``) or
``info``/``error``/``warning`` notices. The project directory is in ``../.project_root``.

Sub-agents (e.g. ``cli_help``) are written as extra files with the parent's sessionId; the
earliest file of a sessionId is the main session and the others become its sub-agents.
"""

from __future__ import annotations

import re

import orjson

from ..archive import MirrorRoot
from ..model import (Msg, diagnostic_channels, json_text, parse_ts, to_text,
                     tool_exit_code, tool_failure_status, tool_result_envelope, tool_status_text)
from .base import HostImport, ParseJob, Source, home

SRC = "gemini"
TMP = home(".gemini", "tmp")
_FILE_RE = re.compile(r"^session-(.+)-([0-9a-f]{8})\.json$")
NOTICE_TYPES = {"info", "error", "warning"}


def _include(rel: str) -> bool:
    parts = rel.split("/")
    return (len(parts) == 3 and parts[1] == "chats" and parts[2].endswith(".json")) or (
        len(parts) == 2 and parts[1] == ".project_root")


class GeminiSource(Source):
    name = SRC
    label = "Gemini CLI"
    parser_version = 8
    incremental = False  # the CLI rewrites the whole file

    def mirror_roots(self) -> list[MirrorRoot]:
        return [MirrorRoot(SRC, TMP, f"{SRC}/tmp", include=_include, prune_dirs=frozenset({"bin"}))]

    def host_import(self, imp: HostImport) -> list[str]:
        return imp.mirror([MirrorRoot(SRC, imp.profile / ".gemini" / "tmp", f"{imp.prefix(SRC)}/tmp",
                                      include=_include, prune_dirs=frozenset({"bin"}))])

    def handles(self, rel: str) -> bool:
        return rel.startswith(SRC + "/") and "/chats/" in rel and rel.endswith(".json")

    def parse(self, job: ParseJob) -> None:
        try:
            d = orjson.loads(job.read_all())
        except orjson.JSONDecodeError:
            return
        if not isinstance(d, dict) or not d.get("sessionId"):
            return
        native = d["sessionId"]
        main = f"gemini:{native}"
        sid, parent = main, None
        m = _FILE_RE.match(job.path.name)
        if m:
            siblings = sorted(p.name for p in job.path.parent.glob(f"session-*-{m.group(2)}.json"))
            if siblings and siblings[0] != job.path.name:
                sid, parent = f"gemini:{native}:{m.group(1)}", main
        project = None
        try:
            project = (job.path.parent.parent / ".project_root").read_text().strip() or None
        except OSError:
            pass
        fields = dict(harness="Gemini CLI" + (" sub-agent" if parent else ""), project=project,
                      started_at=parse_ts(d.get("startTime")), updated_at=parse_ts(d.get("lastUpdated")),
                      native_session=native, project_hash=d.get("projectHash"), root_id=main,
                      origin="model" if parent else "human")
        if parent:
            fields.update(parent_id=parent, relation="subagent")
            job.link(parent, sid, "subagent")
        job.session(sid, SRC, **fields)
        first_user = True
        for i, msg in enumerate(d.get("messages") or []):
            if not isinstance(msg, dict):
                continue
            mid = msg.get("id") or f"m{i}"
            ts = parse_ts(msg.get("timestamp"))
            base = dict(ts=ts)  # whole-file JSON: no line to point raw_ref at
            t = msg.get("type")
            if t == "user":
                text = to_text(msg.get("content"))
                if not text.strip():
                    continue
                if parent and first_user:
                    job.message(sid, Msg("agent", text, mid, author_kind="model", author="parent agent",
                                         direction="in", link_session=parent, **base))
                elif parent:
                    # Turn-limit nudges and similar come from the CLI, not a person.
                    job.message(sid, Msg("agent", text, mid, author_kind="program", author="Gemini CLI",
                                         direction="in", **base))
                else:
                    job.message(sid, Msg("user", text, mid, author_kind="human", author="human", **base))
                first_user = False
                continue
            if t in NOTICE_TYPES:
                text = to_text(msg.get("content"))
                if text.strip():
                    job.message(sid, Msg("event", text.strip(), mid, tool=t if t == "error" else None, **base))
                continue
            if t != "gemini":
                continue
            model = msg.get("model")
            mk = dict(author_kind="model", author=model, model=model)
            thoughts = [x for x in msg.get("thoughts") or [] if isinstance(x, dict)]
            if thoughts:
                text = "\n\n".join(f"**{x.get('subject')}**\n{x.get('description') or ''}".strip()
                                   if x.get("subject") else (x.get("description") or "") for x in thoughts)
                if text.strip():
                    job.message(sid, Msg("thinking", text, f"{mid}:think", **mk, **base))
            text = to_text(msg.get("content"))
            if text.strip():
                job.message(sid, Msg("output", text, mid, **mk, **base))
            for j, tc in enumerate(msg.get("toolCalls") or []):
                if isinstance(tc, dict):
                    self._tool(job, sid, f"{mid}:t{j}", tc, mk, base)

    @staticmethod
    def _tool(job, sid, nid, tc, mk, base) -> None:
        name = tc.get("name") or "tool"
        args = tc.get("args") or {}
        out_parts = []
        display = tc.get("resultDisplay")
        status = tool_failure_status(tc, display)
        code = tool_exit_code(tc, display)
        for r in tc.get("result") or []:
            resp = ((r or {}).get("functionResponse") or {}).get("response") if isinstance(r, dict) else None
            resp = tool_result_envelope(resp)
            if isinstance(resp, dict):
                result = resp.get("output")
                code = code or tool_exit_code(resp, result)
                status = status or tool_failure_status(resp, result)
                out_parts.append(diagnostic_channels(resp) or to_text(resp))
        # The display projection can carry stderr even when the function
        # response contains stdout. Keep both without duplicating echoes.
        output = "\n".join(p for p in out_parts if p)
        # Structured displays also describe file edits and listings for the UI.
        # Keep their diagnostic streams only, never whole files or metadata.
        details = diagnostic_channels(display)
        if details and details not in output:
            if output and details.startswith(output + "\n"):
                output = details
            else:
                output = "\n".join(filter(None, (output, details)))
        tbase = {**base, "ts": parse_ts(tc.get("timestamp")) or base["ts"]}
        if output.startswith("Subagent '"):
            # Gemini CLI sub-agents (cli_help, codebase_investigator, …) run as tools.
            job.message(sid, Msg("agent", args.get("question") or args.get("objective") or json_text(args), nid,
                                 direction="out", recipient=name, tool=name, **mk, **base))
            if not code and not tool_status_text("", status):
                job.message(sid, Msg("agent", output, f"{nid}:out", author_kind="model", author=name,
                                     direction="reply", tool=name, **tbase))
                return
        else:
            job.message(sid, Msg("tool_call", json_text(args), nid, tool=name, **mk, **base))
        if code:
            output = f"[exit {code}]\n{output}".rstrip()
        output = tool_status_text(output, status)
        if output:
            job.message(sid, Msg("tool_result", output, f"{nid}:out", author_kind="tool", tool=name, **tbase))
