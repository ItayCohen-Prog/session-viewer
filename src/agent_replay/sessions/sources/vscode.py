"""VS Code Copilot Chat: ``workspaceStorage/<ws>/chatSessions/<sessionId>.json[l]``.

Older VS Code writes the whole session as one JSON object (``version`` 3, ``requests``).
Newer versions append a mutation log, one operation per line:

* ``{"kind": 0, "v": {...}}`` the initial state
* ``{"kind": 1, "k": [path], "v": value}`` set a value
* ``{"kind": 2, "k": [path], "v": [items], "i": start}`` splice items into an array
  (``i`` truncates the array first)
* ``{"kind": 3, "k": [path]}`` delete a value

Each request holds the prompt (``message.text``), the response parts (markdown text,
``thinking``, ``toolInvocationSerialized``, edits) and, in ``result.metadata``, the model
that answered and the tool results. The project comes from ``../workspace.json``.
"""

from __future__ import annotations

import re

import orjson

from ..archive import MirrorRoot
from ..model import Msg, json_text, outcome_text, parse_ts, to_text
from .base import HostImport, ParseJob, Source, home
from .cursor import file_uri_path

SRC = "vscode"
USER = home(".config", "Code", "User")


def _include(rel: str) -> bool:
    parts = rel.split("/")
    return (len(parts) == 3 and parts[1] == "chatSessions" and parts[2].endswith((".json", ".jsonl"))) or (
        len(parts) == 2 and parts[1] == "workspace.json")


def _roots(user, prefix: str) -> list[MirrorRoot]:
    return [
        MirrorRoot(SRC, user / "workspaceStorage", f"{prefix}/workspaceStorage", include=_include),
        MirrorRoot(SRC, user / "globalStorage" / "emptyWindowChatSessions", f"{prefix}/emptyWindowChatSessions",
                   include=lambda rel: rel.endswith((".json", ".jsonl"))),
    ]


def load_session(data: bytes, log: bool) -> dict | None:
    """Rebuild the chat session object from a whole-file JSON or a mutation log."""
    if not log:
        try:
            obj = orjson.loads(data)
        except orjson.JSONDecodeError:
            return None
        return obj if isinstance(obj, dict) else None
    state = None
    for line in data.splitlines():
        if not line.strip():
            continue
        try:
            op = orjson.loads(line)
        except orjson.JSONDecodeError:
            continue
        kind = op.get("kind")
        try:
            if kind == 0:
                state = op.get("v")
            elif state is None:
                continue
            elif kind == 1:
                _set(state, op["k"], op.get("v"))
            elif kind == 2:
                arr = _get(state, op["k"], create=True)
                if op.get("i") is not None:
                    del arr[op["i"]:]
                arr.extend(op.get("v") or [])
            elif kind == 3:
                parent = _get(state, op["k"][:-1])
                if isinstance(parent, dict):
                    parent.pop(op["k"][-1], None)
                elif isinstance(parent, list) and op["k"][-1] < len(parent):
                    parent.pop(op["k"][-1])
        except (KeyError, IndexError, TypeError):
            continue
    return state if isinstance(state, dict) else None


def _get(obj, path, create: bool = False):
    for i, k in enumerate(path):
        if isinstance(obj, dict) and k not in obj and create:
            obj[k] = [] if i == len(path) - 1 else {}
        obj = obj[k]
    return obj


def _set(obj, path, value) -> None:
    parent = _get(obj, path[:-1])
    k = path[-1]
    if isinstance(parent, list) and k == len(parent):
        parent.append(value)
    else:
        parent[k] = value


def _md(value) -> str:
    if isinstance(value, dict):
        return value.get("value") or ""
    return value if isinstance(value, str) else ""


def model_slug(text: str | None) -> str | None:
    """'copilot/gpt-5-mini' -> 'gpt-5-mini'; 'Claude Sonnet 4.5' -> 'claude-sonnet-4.5'."""
    if not text:
        return None
    text = text.split("/", 1)[-1].strip()
    if text in ("auto", "default"):
        return None
    return "-".join(re.sub(r"\s*\(.*?\)", "", text).lower().split())


class VSCodeSource(Source):
    name = SRC
    label = "VS Code Copilot"
    parser_version = 2
    incremental = False  # the mutation log rewrites earlier state

    def mirror_roots(self) -> list[MirrorRoot]:
        return _roots(USER, SRC)

    def host_import(self, imp: HostImport) -> list[str]:
        changed = []
        for user, sub in (("AppData/Roaming/Code/User", ""), (".config/Code/User", ""),
                          (".vscode-server/data/User", "/vscode-server")):
            p = imp.profile / user
            if p.is_dir():
                changed += imp.mirror(_roots(p, imp.prefix(SRC) + sub))
        return changed

    def handles(self, rel: str) -> bool:
        return rel.startswith(SRC + "/") and rel.endswith((".json", ".jsonl")) and not rel.endswith("/workspace.json")

    def parse(self, job: ParseJob) -> None:
        state = load_session(job.read_all(), job.rel.endswith(".jsonl"))
        if not state or not state.get("sessionId"):
            return
        sid = f"vscode:{state['sessionId']}"
        project = None
        try:
            ws = orjson.loads((job.path.parent.parent / "workspace.json").read_bytes())
            folder = ws.get("folder") or ws.get("workspace")
            project = file_uri_path(folder) if isinstance(folder, str) else None
        except (OSError, orjson.JSONDecodeError):
            pass
        sel = (state.get("inputState") or {}).get("selectedModel") or state.get("selectedModel") or {}
        job.session(sid, SRC, harness="VS Code Copilot Chat", project=project, root_id=sid, origin="human",
                    title=state.get("customTitle"), title_rank=3,
                    started_at=parse_ts(state.get("creationDate")),
                    updated_at=parse_ts(state.get("lastMessageDate")),
                    native_id=state["sessionId"], mode=((state.get("inputState") or {}).get("mode") or {}).get("id"),
                    selected_model=sel.get("identifier"))
        for n, req in enumerate(state.get("requests") or []):
            if isinstance(req, dict):
                self._request(job, sid, n, req)

    def _request(self, job, sid, n, req) -> None:
        rid = req.get("requestId") or f"r{n}"
        ts = parse_ts(req.get("timestamp"))
        base = dict(ts=ts)
        text = _md(req.get("message")) or (req.get("message") or {}).get("text") or ""
        if text.strip():
            job.message(sid, Msg("user", text, rid, author_kind="human", author="human", **base))
        meta = (req.get("result") or {}).get("metadata") or {}
        model = model_slug(meta.get("resolvedModel")) or model_slug(req.get("modelId"))
        mk = dict(author_kind="model", author=model, model=model)
        # Tool ids in the metadata carry a "__vscode-<n>" suffix.
        results = {k.split("__", 1)[0]: v for k, v in (meta.get("toolCallResults") or {}).items()}
        calls = {tc.get("id", "").split("__", 1)[0]: tc for rnd in meta.get("toolCallRounds") or []
                 if isinstance(rnd, dict) for tc in rnd.get("toolCalls") or [] if isinstance(tc, dict)}
        done = parse_ts((req.get("modelState") or {}).get("completedAt")) or ts
        rbase = dict(ts=done)
        buf: list[str] = []
        kind = None
        i = 0

        def flush():
            nonlocal buf, kind, i
            body = ("\n\n" if kind == "thinking" else "").join(buf)
            if body.strip():
                job.message(sid, Msg("output" if kind == "text" else "thinking", body, f"{rid}:{i}", **mk, **rbase))
            buf, kind = [], None
            i += 1

        for part in req.get("response") or []:
            if not isinstance(part, dict):
                continue
            pk = part.get("kind")
            if pk in (None, "markdownContent", "markdownVuln"):
                value = _md(part.get("content")) if pk == "markdownContent" else _md(part)
                if kind != "text":
                    flush()
                    kind = "text"
                buf.append(value)
            elif pk == "thinking":
                value = part.get("value") if isinstance(part.get("value"), str) else to_text(part.get("value"))
                if kind != "thinking":
                    flush()
                    kind = "thinking"
                if value and value.strip():
                    buf.append(value.strip())
            elif pk == "toolInvocationSerialized":
                flush()
                self._tool(job, sid, f"{rid}:{i}", part, results, calls, mk, rbase)
                i += 1
            elif pk == "textEditGroup":
                flush()
                uri = part.get("uri") or {}
                path = uri.get("path") or uri.get("fsPath") or ""
                edits = [e.get("text") for group in part.get("edits") or [] for e in (group or [])
                         if isinstance(e, dict) and e.get("text")]
                job.message(sid, Msg("tool_call", path + ("\n\n" + "\n".join(edits) if edits else ""),
                                     f"{rid}:{i}", tool="edit", **mk, **rbase))
                i += 1
        flush()
        err = (req.get("result") or {}).get("errorDetails")
        cancelled = (req.get("isCanceled") or (req.get("modelState") or {}).get("value") == 2
                     or isinstance(err, dict) and err.get("code") == "canceled")
        if cancelled:
            job.message(sid, Msg("event", "Turn aborted", f"{rid}:error", **rbase))
        elif isinstance(err, dict) and err.get("message"):
            job.message(sid, Msg("event", f"Error: {err['message']}", f"{rid}:error", **rbase))

    @staticmethod
    def _tool(job, sid, nid, part, results, calls, mk, base) -> None:
        name = part.get("toolId") or "tool"
        data = part.get("toolSpecificData") or {}
        call = None
        args = (calls.get(part.get("toolCallId") or "") or {}).get("arguments")
        if args:
            try:
                call = json_text(orjson.loads(args))
            except orjson.JSONDecodeError:
                call = args
        elif isinstance(data, dict):
            cmd = data.get("commandLine")
            if isinstance(cmd, dict):
                call = cmd.get("toolEdited") or cmd.get("original")
            elif data.get("kind") == "input" and data.get("rawInput") is not None:
                call = json_text(data["rawInput"])
        call = call or _md(part.get("pastTenseMessage")) or _md(part.get("invocationMessage"))
        job.message(sid, Msg("tool_call", call, nid, tool=name, **mk, **base))
        res = results.get(part.get("toolCallId") or "")
        text = ""
        if isinstance(res, dict):
            text = "".join(_texts(res.get("content")))
        elif isinstance(part.get("resultDetails"), dict):
            text = to_text(part["resultDetails"].get("output") or part["resultDetails"])
        terminal = data.get("terminalCommandState") if isinstance(data, dict) else None
        confirmed = part.get("isConfirmed")
        denied = confirmed is False or isinstance(confirmed, dict) and confirmed.get("type") == 0
        text = outcome_text(
            text,
            part.get("resultDetails"),
            terminal,
            {"error": res.get("toolResultError") if isinstance(res, dict) else None},
            {"status": "declined" if denied else None},
        )
        if text.strip():
            job.message(sid, Msg("tool_result", text, f"{nid}:out", author_kind="tool", tool=name, **base))


def _texts(node) -> list[str]:
    """Text leaves of a tool result (plain values or a rendered prompt-tsx tree)."""
    out: list[str] = []
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, list):
        for x in node:
            out += _texts(x)
    elif isinstance(node, dict):
        if isinstance(node.get("text"), str):
            out.append(node["text"])
        elif isinstance(node.get("value"), str):
            out.append(node["value"] + "\n")
        for k in ("value", "node", "children", "content"):
            if not isinstance(node.get(k), str) and node.get(k) is not None:
                out += _texts(node[k])
    return out
