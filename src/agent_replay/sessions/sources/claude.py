"""Claude Code: ~/.claude/projects/<slug>/<session>.jsonl and sub-agent transcripts.

Also parsed here:

* ``history.jsonl``: every prompt typed into the CLI, with its session id. Claude deletes
  transcripts after about 30 days but keeps this file, so each session that has prompts
  but no transcript becomes a "prompts only" session ``claude-history:<sessionId>``. It is
  hidden as soon as the real transcript (``claude:<sessionId>``) or a T3 Code thread that
  drove it is indexed, so nothing is shown twice.
* Imported copies under ``claude-code/hosts/<host>/``: ``projects/`` (Claude Code),
  ``gptcode/projects/`` (gptCode, a Claude Code fork that runs OpenAI models) and
  ``cowork/projects/`` (Claude desktop's Cowork agent mode, which runs Claude Code in a VM).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import orjson

from ..archive import MirrorRoot
from ..model import (Msg, json_text, parse_ts, to_text,
                     tool_exit_code, tool_failure_status, tool_status_text)
from .base import HostImport, ParseJob, Source, home

SRC = "claude-code"

HARNESS = {
    "cli": "Claude Code CLI",
    "sdk-cli": "Claude Code (claude -p)",
    "sdk-ts": "Claude Agent SDK",
    "sdk-py": "Claude Agent SDK",
    "local-agent": "Claude Cowork",
}
VARIANT_HARNESS = {"gptcode": "gptCode", "cowork": "Claude Cowork"}
HISTORY_PREFIX = "claude-history:"
_PASTE_RE = re.compile(r"\[Pasted text #(\d+)(?: \+\d+ lines)?\]")

# Attachment types that are pure bookkeeping or repeat every turn.
NOISY_ATTACHMENTS = {
    "total_tokens_reminder", "deferred_tools_record", "thinking_drop", "prompt_snapshot",
    "skill_listing", "atis_latch", "date", "model", "todo_reminder", "plan_mode",
}

AGENT_TOOLS = {"Agent", "Task"}
T3_DELEGATION_TOOLS = {
    "mcp__t3-code__delegate_task": ("task", "target"),
    "mcp__t3-code__t3_thread_send": ("message", "threadId"),
    "mcp__t3-code__t3_thread_launch": ("message", "title"),
    "mcp__t3-code__create_threads": ("threads", None),
    "mcp__t3-code__schedule_task": ("prompt", "schedule"),
}
_CLI_AGENT_RE = re.compile(r"(?:^|[\s;&|(])(codex\s+exec|claude\s+(?:-p|--print)|cursor-agent\s|grok\s+-p)\b")
_TASK_ID_RE = re.compile(r"<task-id>([^<]+)</task-id>")
_SUMMARY_RE = re.compile(r"<summary>(.*?)</summary>", re.S)


def _title_from_prompt(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    return " ".join(text.split())[:120]


def gptcode_model(model: str | None) -> tuple[str | None, str | None]:
    """gptCode labels OpenAI models as ``claude-gptcode-gpt-5.6-sol``: return (model, provider)."""
    if not model:
        return model, None
    if model.startswith("claude-gptcode-"):
        model = model[len("claude-gptcode-"):]
        m = re.match(r"^(?:haiku|sonnet|opus)-[\d-]+-(sol|terra|luna)$", model)
        if m:
            # A Claude tier alias routed to a GPT-5.6 tier ("Set model to GPT-5.6 Luna via gptCode").
            model = f"gpt-5.6-{m.group(1)}"
        return model, "openai"
    if model.startswith("claude-gpt-"):
        return model[len("claude-"):], "openai"
    return model, None


def split_path(inner: str) -> tuple[str | None, list[str]]:
    """(variant, parts after ``projects``) for ``claude-code/[variant/]projects/...``."""
    parts = inner.split("/")
    try:
        i = parts.index("projects")
    except ValueError:
        return None, []
    variant = parts[1] if i == 2 else None
    return variant, parts[i + 1:]


def resolve_pastes(display: str, pasted: dict, paste_dir: Path | None) -> str:
    """Put pasted text back into a history prompt (``[Pasted text #1 +13 lines]``)."""
    if not pasted or not isinstance(pasted, dict):
        return display
    texts: dict[str, str] = {}
    for key, item in pasted.items():
        if not isinstance(item, dict) or item.get("type") not in (None, "text"):
            continue
        content = item.get("content")
        if not content and item.get("contentHash") and paste_dir is not None:
            try:
                content = (paste_dir / f"{item['contentHash']}.txt").read_text(errors="replace")
            except OSError:
                content = None
        if content:
            texts[str(item.get("id", key))] = content
    if not texts:
        return display
    return _PASTE_RE.sub(lambda m: texts.get(m.group(1), m.group(0)), display)


class ClaudeSource(Source):
    name = SRC
    label = "Claude Code"
    parser_version = 9

    def mirror_roots(self) -> list[MirrorRoot]:
        return self._roots(home(".claude"), SRC)

    @staticmethod
    def _roots(claude_dir: Path, prefix: str) -> list[MirrorRoot]:
        return [
            MirrorRoot(SRC, claude_dir / "projects", f"{prefix}/projects",
                       include=lambda rel: "/memory/" not in f"/{rel}" and not rel.endswith(".lock"),
                       prune_dirs=frozenset({"memory"})),
            MirrorRoot(SRC, claude_dir / "history.jsonl", f"{prefix}/history.jsonl"),
            MirrorRoot(SRC, claude_dir / "paste-cache", f"{prefix}/paste-cache"),
        ]

    def handles(self, rel: str) -> bool:
        if not rel.startswith(f"{SRC}/") or not rel.endswith(".jsonl"):
            return False
        from .base import split_host

        inner = split_host(rel)[1]
        if inner in (f"{SRC}/history.jsonl", f"{SRC}/gptcode/history.jsonl"):
            return True
        variant, rest = split_path(inner)
        return (
            bool(rest) and len(rest) >= 2
            and (variant is None or variant in VARIANT_HARNESS)
            and not rel.endswith("/journal.jsonl")
            and "/tool-results/" not in rel
        )

    # -- host import -------------------------------------------------------------------
    def host_import(self, imp: HostImport) -> list[str]:
        changed: list[str] = []
        base = imp.prefix(SRC)
        claude_dir = imp.profile / ".claude"
        changed += imp.mirror(self._roots(claude_dir, base))
        changed += imp.mirror(self._roots(imp.profile / ".gptcode" / "claude", f"{base}/gptcode"))
        # Cowork: Claude desktop runs Claude Code in a VM; each session keeps its own
        # ~/.claude under local-agent-mode-sessions/<account>/<org>/local_<id>/.claude.
        cowork = imp.first("AppData/Roaming/Claude/local-agent-mode-sessions", ".config/Claude/local-agent-mode-sessions")
        if cowork is not None:
            for projects in sorted(cowork.glob("*/*/local_*/.claude/projects")):
                changed += imp.mirror([MirrorRoot(
                    SRC, projects, f"{base}/cowork/projects",
                    include=lambda rel: rel.endswith(".jsonl") or rel.endswith(".meta.json"),
                    prune_dirs=frozenset({"memory", "tool-results"}))])
            # The desktop app's own log of each Cowork session (stream records, permission
            # prompts, rate limits, results). Kept in the archive; the conversation in it is
            # the transcript above, so it is not parsed again.
            for audit in sorted(cowork.glob("*/*/local_*/audit.jsonl")):
                changed += imp.mirror([MirrorRoot(SRC, audit, f"{base}/cowork/audit/{audit.parent.name}.jsonl")])
        return changed

    # -- identity --------------------------------------------------------------------
    @staticmethod
    def ids_for(rel: str) -> tuple[str, str | None, str]:
        """Return (session id, parent session id, native session id) for an archive path."""
        from .base import split_host

        _, rest = split_path(split_host(rel)[1])
        # projects/<slug>/<sid>.jsonl
        if len(rest) == 2:
            sid = rest[1][: -len(".jsonl")]
            return f"claude:{sid}", None, sid
        # projects/<slug>/<sid>/subagents/[workflows/wf_x/]agent-<aid>.jsonl
        sid = rest[1]
        agent = rest[-1][: -len(".jsonl")]
        if agent.startswith("agent-"):
            agent = agent[len("agent-"):]
        return f"claude:{sid}:{agent}", f"claude:{sid}", sid

    def parse(self, job: ParseJob) -> None:
        if job.inner.endswith("/history.jsonl"):
            self._parse_history(job)
            return
        sid, parent, native = self.ids_for(job.rel)
        variant, _ = split_path(job.inner)
        st = job.state
        if job.full:
            st.clear()
        st["variant"] = variant
        is_sub = parent is not None
        if is_sub and not st.get("meta_done"):
            meta_path = job.path.with_name(job.path.name[: -len(".jsonl")] + ".meta.json")
            meta = {}
            if meta_path.exists():
                try:
                    meta = orjson.loads(meta_path.read_bytes())
                except orjson.JSONDecodeError:
                    meta = {}
            parent_sid = parent
            if meta.get("parentAgentId"):
                parent_sid = f"claude:{native}:{meta['parentAgentId']}"
            st["parent"] = parent_sid
            st["tool_use_id"] = meta.get("toolUseId")
            job.session(
                sid, SRC, parent_id=parent_sid, root_id=f"claude:{native}", relation="subagent",
                origin="model", title=meta.get("description"), title_rank=2,
                agent_type=meta.get("agentType"), workflow_phase=meta.get("workflowPhase"),
                native_session=native,
            )
            if meta.get("toolUseId"):
                job.link(parent_sid, sid, "subagent", f"{parent_sid}#{meta['toolUseId']}")
            st["meta_done"] = True
        elif not is_sub:
            job.session(sid, SRC, native_session=native, root_id=sid)

        agent_calls: dict = st.setdefault("agent_calls", {})
        first_sidechain_seen = st.get("first_seen", False)

        for offset, length, d in job.json_lines():
            t = d.get("type")
            ref = job.ref(offset, length)
            if t == "ai-title" and d.get("aiTitle"):
                job.session(sid, SRC, title=d["aiTitle"], title_rank=2)
                continue
            if t == "custom-title" and (d.get("customTitle") or d.get("title")):
                job.session(sid, SRC, title=d.get("customTitle") or d.get("title"), title_rank=3)
                continue
            if t == "summary" and d.get("summary"):
                job.session(sid, SRC, title=d["summary"], title_rank=2)
                continue
            if t == "agent-name" and d.get("agentName"):
                job.session(sid, SRC, agent_name=d.get("agentName"))
                continue
            if t == "pr-link" and d.get("prUrl"):
                prs = st.setdefault("prs", [])
                if d["prUrl"] not in prs:
                    prs.append(d["prUrl"])
                    job.session(sid, SRC, pull_requests=list(prs))
                continue
            if t not in ("user", "assistant", "system", "attachment"):
                continue

            uuid = d.get("uuid") or f"o{offset}"
            ts = parse_ts(d.get("timestamp"))
            if not st.get("ctx"):
                entry = d.get("entrypoint")
                if d.get("cwd") or entry:
                    st["ctx"] = True
                    origin = "human" if entry == "cli" else ("program" if entry == "sdk-cli" else "human")
                    harness = VARIANT_HARNESS.get(st.get("variant")) or HARNESS.get(entry, "Claude Code")
                    fields = dict(project=d.get("cwd"), git_branch=d.get("gitBranch"),
                                  harness=harness, entrypoint=entry,
                                  claude_version=d.get("version"))
                    if not is_sub:
                        fields["origin"] = origin
                        if d.get("sessionKind") == "bg":
                            fields["background_job"] = True
                    else:
                        fields["harness"] = harness + " sub-agent"
                    job.session(sid, SRC, **fields)
            st["entry"] = d.get("entrypoint") or st.get("entry")
            base = dict(ts=ts, raw_ref=ref, global_key=f"claude:{uuid}")

            if t == "assistant":
                msg = d.get("message") or {}
                model, provider = gptcode_model(msg.get("model"))
                if provider:
                    base = {**base, "provider": provider}
                content = msg.get("content")
                if isinstance(content, str):
                    content = [{"type": "text", "text": content}]
                for i, block in enumerate(content or []):
                    if not isinstance(block, dict):
                        continue
                    bt = block.get("type")
                    nid = f"{uuid}:{i}"
                    gk = f"claude:{uuid}:{i}"
                    if bt == "thinking":
                        text = block.get("thinking") or ""
                        if not text.strip():
                            continue
                        job.message(sid, Msg("thinking", text, nid, author_kind="model", author=model,
                                             model=model, **{**base, "global_key": gk}))
                    elif bt == "redacted_thinking":
                        continue
                    elif bt == "text":
                        text = block.get("text") or ""
                        if model == "<synthetic>" or d.get("isApiErrorMessage"):
                            job.message(sid, Msg("event", text, nid, author_kind="system",
                                                 tool="error" if d.get("isApiErrorMessage") else None,
                                                 **{**base, "global_key": gk}))
                        elif text.strip():
                            job.message(sid, Msg("output", text, nid, author_kind="model", author=model,
                                                 model=model, **{**base, "global_key": gk}))
                    elif bt in ("tool_use", "server_tool_use"):
                        self._tool_use(job, sid, block, model, base, agent_calls)
                continue

            if t == "user":
                self._user(job, sid, d, uuid, base, agent_calls, is_sub, first_sidechain_seen)
                if is_sub:
                    first_sidechain_seen = True
                    st["first_seen"] = True
                continue

            if t == "system":
                sub = d.get("subtype")
                if sub == "api_error":
                    err = (d.get("error") or {}).get("formatted") or (d.get("error") or {}).get("message")
                    job.message(sid, Msg("event", f"API error: {err}", uuid, **base))
                elif sub == "compact_boundary":
                    meta = d.get("compactMetadata") or {}
                    job.message(sid, Msg("event", f"Conversation compacted ({meta.get('trigger', 'auto')}, "
                                         f"{meta.get('preTokens', '?')} tokens before)", uuid, **base))
                elif sub == "scheduled_task_fire":
                    job.message(sid, Msg("agent", to_text(d.get("content")) or "Scheduled task fired", uuid,
                                         author_kind="program", author="scheduler", direction="in", **base))
                elif sub in ("local_command", "informational"):
                    text = to_text(d.get("content"))
                    if text.strip():
                        job.message(sid, Msg("context", text, uuid, **base))
                continue

            if t == "attachment":
                att = d.get("attachment") or {}
                at = att.get("type")
                if at == "queued_command":
                    self._queued(job, sid, att, uuid, base)
                    continue
                if at in NOISY_ATTACHMENTS:
                    continue
                rendered = d.get("rendered") or []
                text = "\n".join(r.get("content", "") for r in rendered if isinstance(r, dict))
                if not text.strip():
                    if at == "instructions":
                        text = "\n\n".join(f"# {f.get('path')}\n{f.get('content', '')}" for f in att.get("files", []))
                    elif at == "hook_additional_context":
                        text = to_text(att.get("content"))
                if text.strip():
                    job.message(sid, Msg("context", text, uuid, tool=at, **base))

    # -- pieces ----------------------------------------------------------------------
    def _tool_use(self, job, sid, block, model, base, agent_calls) -> None:
        name = block.get("name") or "tool"
        inp = block.get("input") or {}
        tid = block.get("id") or base["raw_ref"]
        common = {**base, "global_key": f"claude:tool:{tid}"}
        if name in AGENT_TOOLS:
            desc = inp.get("description") or ""
            prompt = inp.get("prompt") or ""
            agent_calls[tid] = "agent"
            text = (f"**{desc}**\n\n" if desc else "") + prompt
            job.message(sid, Msg("agent", text, tid, author_kind="model", author=model, model=model,
                                 recipient=inp.get("subagent_type") or "sub-agent", direction="out",
                                 tool=name, **common))
            return
        if name == "SendMessage":
            job.message(sid, Msg("agent", to_text(inp.get("message")) or json_text(inp), tid,
                                 author_kind="model", author=model, model=model, recipient=str(inp.get("to")),
                                 direction="out", tool=name, **common))
            return
        if name in T3_DELEGATION_TOOLS:
            field, rcpt = T3_DELEGATION_TOOLS[name]
            body = inp.get(field)
            body = body if isinstance(body, str) else json_text(body)
            recipient = inp.get(rcpt) if rcpt else None
            if isinstance(recipient, dict):
                recipient = recipient.get("model") or recipient.get("providerInstanceId")
            title = inp.get("title")
            text = (f"**{title}**\n\n" if title else "") + (body or "")
            agent_calls[tid] = "t3"
            job.message(sid, Msg("agent", text, tid, author_kind="model", author=model, model=model,
                                 recipient=str(recipient) if recipient else "T3 Code", direction="out",
                                 tool=name.split("__")[-1], **common))
            return
        if name == "Bash":
            cmd = inp.get("command") or ""
            if _CLI_AGENT_RE.search(cmd):
                agent_calls[tid] = "cli"
                job.message(sid, Msg("agent", cmd, tid, author_kind="model", author=model, model=model,
                                     recipient=_CLI_AGENT_RE.search(cmd).group(1).split()[0],
                                     direction="out", tool="Bash", **common))
                return
        job.message(sid, Msg("tool_call", json_text(inp), tid, author_kind="model", author=model,
                             model=model, tool=name, **common))

    def _user(self, job, sid, d, uuid, base, agent_calls, is_sub, first_seen) -> None:
        msg = d.get("message") or {}
        content = msg.get("content")
        origin = (d.get("origin") or {}).get("kind")
        blocks = content if isinstance(content, list) else None

        if blocks and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks):
            tur = d.get("toolUseResult") if isinstance(d.get("toolUseResult"), dict) else {}
            for i, b in enumerate(blocks):
                if not isinstance(b, dict) or b.get("type") != "tool_result":
                    continue
                tid = b.get("tool_use_id") or f"{uuid}:{i}"
                # Claude's content is display data, including literal stdout from
                # a successful read. Outcome metadata lives on the result block.
                text = to_text(b.get("content"))
                for channel in ("stdout", "stderr"):
                    extra = to_text(tur.get(channel))
                    if extra and extra not in text:
                        text = "\n".join(filter(None, (text, extra)))
                common = {**base, "global_key": f"claude:res:{tid}"}
                call = agent_calls.get(tid)
                child = None
                if call == "agent" and tur.get("agentId"):
                    child = f"claude:{self._native(sid)}:{tur['agentId']}"
                status = tool_failure_status(b, tur)
                code = tool_exit_code(tur, b)
                if code:
                    text = f"[exit {code}]\n{text}".rstrip()
                if code or tool_status_text("", status):
                    tool = {"cli": "Bash", "agent": "Agent"}.get(call, "error")
                    job.message(sid, Msg("tool_result", tool_status_text(text, status), f"res:{tid}",
                                         author_kind="tool", tool=tool, link_session=child, **common))
                elif call == "cli":
                    job.message(sid, Msg("agent", text, f"res:{tid}", author_kind="program",
                                         author="cli agent", direction="reply", tool="Bash", **common))
                elif call == "agent":
                    if tur.get("isAsync") or tur.get("status") == "async_launched":
                        job.message(sid, Msg("tool_result", text, f"res:{tid}", author_kind="tool",
                                             tool="Agent", link_session=child, **common))
                    else:
                        job.message(sid, Msg("agent", text, f"res:{tid}", author_kind="model",
                                             author=tur.get("resolvedModel") or tur.get("agentType") or "sub-agent",
                                             model=tur.get("resolvedModel"), direction="reply",
                                             link_session=child, tool="Agent", **common))
                else:
                    job.message(sid, Msg("tool_result", text, f"res:{tid}", author_kind="tool", **common))
            return

        text = to_text(content)
        if not text.strip():
            return
        stripped = text.lstrip()
        if d.get("isCompactSummary"):
            job.message(sid, Msg("context", text, uuid, tool="compact_summary", **base))
            return
        if stripped.startswith("[Workflow harness"):
            job.message(sid, Msg("agent", text, uuid, author_kind="program", author="workflow script",
                                 direction="in", **base))
            return
        if is_sub and not first_seen and d.get("parentUuid") is None:
            job.message(sid, Msg("agent", text, uuid, author_kind="model", author="parent agent",
                                 direction="in", link_session=job.state.get("parent"), **base))
            return
        if origin in ("coordinator", "peer"):
            job.message(sid, Msg("agent", text, uuid, author_kind="model", author=origin, direction="in", **base))
            return
        if origin == "task-notification" or stripped.startswith("<task-notification>"):
            job.message(sid, Msg("agent", text, uuid, author_kind="program", author="task-notification",
                                 direction="reply", **base))
            return
        if d.get("isMeta"):
            turn_origin = d.get("turnOrigin")
            if turn_origin == "scheduled":
                job.message(sid, Msg("agent", text, uuid, author_kind="program", author="scheduler",
                                     direction="in", **base))
            else:
                job.message(sid, Msg("context", text, uuid, **base))
            return
        if stripped.startswith("[SYSTEM NOTIFICATION") or stripped.startswith("<local-command"):
            job.message(sid, Msg("context", text, uuid, **base))
            return
        if stripped.startswith("<bash-stdout>") or stripped.startswith("<bash-stderr>"):
            job.message(sid, Msg("tool_result", text, uuid, author_kind="tool", tool="shell", **base))
            return
        if stripped.startswith("[Request interrupted"):
            job.message(sid, Msg("event", text, uuid, author_kind="human", author="human", tool="run_status", **base))
            return
        if is_sub:
            # Nobody types into a sub-agent: later prompts come from the parent agent.
            job.message(sid, Msg("agent", text, uuid, author_kind="model", author="parent agent",
                                 direction="in", link_session=job.state.get("parent"), **base))
            return
        entry = d.get("entrypoint") or job.state.get("entry")
        if entry == "sdk-cli" and origin != "human":
            # `claude -p` runs are started by scripts or other agents.
            job.message(sid, Msg("agent", text, uuid, author_kind="program", author="claude -p caller",
                                 direction="in", **base))
            return
        job.message(sid, Msg("user", text, uuid, author_kind="human", author="human", **base))
        if not job.state.get("title_set"):
            job.state["title_set"] = True
            job.session(sid, SRC, title=_title_from_prompt(text), title_rank=1)

    def _queued(self, job, sid, att, uuid, base) -> None:
        text = to_text(att.get("prompt"))
        if not text.strip():
            return
        mode = att.get("commandMode")
        origin = (att.get("origin") or {}).get("kind")
        if origin in ("coordinator", "peer"):
            job.message(sid, Msg("agent", text, uuid, author_kind="model", author=origin, direction="in", **base))
        elif mode == "task-notification" or text.lstrip().startswith("<task-notification>"):
            job.message(sid, Msg("agent", text, uuid, author_kind="program", author="task-notification",
                                 direction="reply", **base))
        elif mode == "prompt" and origin in (None, "human"):
            job.message(sid, Msg("user", text, uuid, author_kind="human", author="human", **base))
        else:
            job.message(sid, Msg("context", text, uuid, tool="queued_command", **base))

    @staticmethod
    def _native(sid: str) -> str:
        return sid.split(":")[1]

    # -- history.jsonl: prompts of sessions whose transcript is gone ---------------------
    def _parse_history(self, job: ParseJob) -> None:
        st = job.state
        if job.full:
            st.clear()
        gptcode = "/gptcode/" in job.inner
        harness = ("gptCode" if gptcode else "Claude Code") + " (prompts only)"
        paste_dir = job.path.parent / "paste-cache"
        titled: list = st.setdefault("titled", [])
        for offset, length, d in job.json_lines():
            native = d.get("sessionId")
            display = d.get("display")
            if not native or not isinstance(display, str) or not display.strip():
                continue
            sid = f"{HISTORY_PREFIX}{native}"
            ts = parse_ts(d.get("timestamp"))
            text = resolve_pastes(display, d.get("pastedContents"), paste_dir)
            if native not in st:
                st[native] = 1
                job.session(sid, SRC, harness=harness, project=d.get("project"), origin="human",
                            root_id=sid, native_session=native, prompts_only=True,
                            title="Prompts only", title_rank=0)
            if native not in titled and not display.lstrip().startswith("/"):
                titled.append(native)
                job.session(sid, SRC, title=_title_from_prompt(text), title_rank=1)
            nid = f"{d.get('timestamp')}:{hashlib.blake2b(display.encode(), digest_size=6).hexdigest()}"
            job.message(sid, Msg("user", text, nid, ts=ts, author_kind="human", author="human",
                                 raw_ref=job.ref(offset, length)))

    def finalize(self, indexer) -> None:
        hide_prompt_only_sessions(indexer.conn, HISTORY_PREFIX, "claude:", indexer)
        self._reclaim_continued_history(indexer)
        # Prompts a parent agent sent into a sub-agent: name the sending model, taken from the
        # parent's matching outgoing message, else the parent session's main model.
        indexer.conn.execute(
            """UPDATE messages SET
                   model = coalesce(
                       (SELECT o.model FROM messages o WHERE o.link_session = messages.session_id
                          AND o.kind = 'agent' AND o.direction = 'out' AND o.model IS NOT NULL LIMIT 1),
                       (SELECT s.model FROM sessions s WHERE s.id = messages.link_session)),
                   author = coalesce(
                       (SELECT o.model FROM messages o WHERE o.link_session = messages.session_id
                          AND o.kind = 'agent' AND o.direction = 'out' AND o.model IS NOT NULL LIMIT 1),
                       (SELECT s.model FROM sessions s WHERE s.id = messages.link_session), author)
               WHERE kind = 'agent' AND direction = 'in' AND author_kind = 'model' AND model IS NULL
                 AND session_id >= 'claude:' AND session_id < 'claude;' AND link_session IS NOT NULL"""
        )
        indexer.conn.execute(
            """UPDATE messages SET provider = CASE
                   WHEN model LIKE 'claude%' OR model LIKE '%opus%' OR model LIKE '%sonnet%'
                        OR model LIKE '%haiku%' OR model LIKE '%fable%' THEN 'anthropic'
                   WHEN model LIKE 'gpt%' OR model LIKE 'o_-%' OR model LIKE 'codex%' THEN 'openai'
                   WHEN model LIKE 'grok%' THEN 'xai' END
               WHERE kind = 'agent' AND direction = 'in' AND provider IS NULL AND model IS NOT NULL
                 AND session_id >= 'claude:' AND session_id < 'claude;'"""
        )
        # Attach sub-agent sessions to the parent's Agent tool call message.
        indexer.conn.execute(
            """UPDATE messages SET link_session = (
                   SELECT l.dst FROM links l WHERE l.message_uid = messages.uid AND l.kind='subagent')
               WHERE link_session IS NULL AND kind='agent' AND direction='out'
                 AND uid IN (SELECT message_uid FROM links WHERE kind='subagent' AND message_uid IS NOT NULL)"""
        )


    @staticmethod
    def _reclaim_continued_history(indexer) -> None:
        """A session made only of history that also appears elsewhere is the original.

        When a session is continued in a new file, the new file starts with a copy of the
        old one. Whichever file is parsed second gets its copy marked as inherited, so if the
        continuation was parsed first the original would look empty. Hand the shared lines
        back to the session that consists of nothing else.
        """
        conn = indexer.conn
        empty = [r[0] for r in conn.execute(
            """SELECT s.id FROM sessions s WHERE s.source = 'claude-code' AND s.n_messages = 0
               AND EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.inherited = 1)""")]
        for sid in empty:
            others = [r[0] for r in conn.execute(
                """SELECT DISTINCT o.session_id FROM messages m
                   JOIN messages o ON o.nkey = m.nkey AND o.session_id <> m.session_id AND o.inherited = 0
                   WHERE m.session_id = ? AND m.nkey IS NOT NULL""", (sid,))]
            # Only a real continuation: every other holder must have content beyond the shared
            # lines. Two identical copies would otherwise hand the history back and forth.
            if not others or not all(conn.execute(
                """SELECT 1 FROM messages o WHERE o.session_id = ? AND o.inherited = 0
                   AND (o.nkey IS NULL OR o.nkey NOT IN (SELECT nkey FROM messages WHERE session_id = ?
                                                           AND nkey IS NOT NULL)) LIMIT 1""",
                    (o, sid)).fetchone() for o in others):
                continue
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """UPDATE messages SET inherited = 1 WHERE session_id <> ? AND inherited = 0
                       AND nkey IN (SELECT nkey FROM messages WHERE session_id = ? AND nkey IS NOT NULL)""",
                    (sid, sid))
                conn.execute("UPDATE messages SET inherited = 0 WHERE session_id = ?", (sid,))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            indexer._touched.update([sid, *others])
            indexer._changed.update([sid, *others])
        if empty:
            indexer._flush_sessions()


_WS_RE = re.compile(r"\s+")


def prompt_key(text: str | None) -> str:
    """Normalised start of a prompt, for matching recovered prompts to transcripts."""
    return _WS_RE.sub(" ", text or "").strip().lower()[:160]


def hide_prompt_only_sessions(conn, prefix: str, real_prefix: str, indexer=None) -> None:
    """Reconcile every ``<prefix><id>`` prompts-only session with its real transcript.

    Each recovered prompt is matched (normalised text) against the prompts of the transcript
    with the same id, or of the T3 thread that drove it. If at least 80% of the prompts
    (slash commands aside) are there, the recovered session is hidden behind a mirror link.
    Otherwise it stays visible and only the matched prompts are marked as copies. This runs
    on every reconciliation, hidden sessions included, so earlier decisions are corrected.
    """
    hi = prefix[:-1] + chr(ord(prefix[-1]) + 1)
    rows = conn.execute("SELECT id, hidden FROM sessions WHERE id >= ? AND id < ?", (prefix, hi)).fetchall()
    if not rows:
        return
    t3_native: dict[str, str] = {}
    for r in conn.execute("SELECT id, extra FROM sessions WHERE source='t3' AND extra LIKE '%native_sessions%'"):
        for native in orjson.loads(r[1]).get("native_sessions") or []:
            t3_native[native] = r[0]
    conn.execute("BEGIN IMMEDIATE")
    try:
        for sid, hidden in rows:
            real = real_prefix + sid[len(prefix):]
            row = conn.execute("SELECT n_messages FROM sessions WHERE id=?", (real,)).fetchone()
            canon = real if row and row[0] else t3_native.get(real)
            have = set()
            if canon:
                have = {prompt_key(t) for (t,) in conn.execute(
                    "SELECT text FROM messages WHERE session_id=? AND +kind IN ('user','agent')", (canon,))}
            # The + keeps SQLite on the session index. Without it the planner takes the index on
            # ``kind`` and reads every prompt ever written, once per recovered session.
            msgs = conn.execute(
                "SELECT id, text, inherited FROM messages WHERE session_id=? AND +kind='user'", (sid,)).fetchall()
            considered = [m for m in msgs if not (m[1] or "").lstrip().startswith("/")]
            def found(text: str | None) -> bool:
                k = prompt_key(text)
                if k in have:
                    return True
                # Pasted text is expanded in one copy and not the other: a shared start counts.
                return len(k) >= 12 and any(len(h) >= 12 and (k.startswith(h) or h.startswith(k)) for h in have)

            matched = {m[0] for m in msgs if found(m[1])}
            covered = bool(canon) and sum(1 for m in considered if m[0] in matched) >= 0.8 * len(considered)
            changed = False
            if int(covered) != hidden:
                conn.execute("UPDATE sessions SET hidden=?, content_version=content_version+1 WHERE id=?",
                             (int(covered), sid))
                changed = True
            if covered:
                conn.execute("INSERT OR IGNORE INTO links(src, dst, kind) VALUES (?,?, 'mirror')", (canon, sid))
            else:
                conn.execute("DELETE FROM links WHERE dst=? AND kind='mirror'", (sid,))
            for mid, _, inh in msgs:
                want = 1 if (not covered and mid in matched) else 0
                if inh != want:
                    conn.execute("UPDATE messages SET inherited=? WHERE id=?", (want, mid))
                    changed = True
            if changed and indexer is not None:
                indexer._touched.add(sid)
                indexer._changed.add(sid)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    if indexer is not None and indexer._touched:
        indexer._flush_sessions()
