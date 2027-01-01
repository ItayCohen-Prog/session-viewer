"""Normalised message model shared by every source parser."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

# Message kinds, in the order the UI lists them.
KINDS = ("user", "agent", "thinking", "output", "tool_call", "tool_result", "context", "event")

KIND_LABELS = {
    "user": "User",
    "agent": "Agent ↔ agent",
    "thinking": "Thinking",
    "output": "Output",
    "tool_call": "Tool call",
    "tool_result": "Tool result",
    "context": "Injected context",
    "event": "Event",
}

# Characters kept in the index per kind. Longer texts stay complete in the archive and
# are served from there on demand.
TEXT_CAPS = {
    "user": 400_000,
    "agent": 400_000,
    "thinking": 400_000,
    "output": 400_000,
    "tool_call": 20_000,
    "tool_result": 20_000,
    "context": 20_000,
    "event": 20_000,
}


@dataclass
class Msg:
    kind: str
    text: str
    native_id: str  # unique within the session; makes re-ingest idempotent
    ts: float | None = None
    author_kind: str = "system"  # human | model | program | tool | system
    author: str | None = None
    recipient: str | None = None
    # For agent messages: "out" = sent to another agent, "in" = a prompt/message received
    # from another agent or program, "reply" = a result returned by an agent this session
    # delegated to (sub-agent hand-back, task notification).
    direction: str | None = None
    provider: str | None = None
    model: str | None = None
    tool: str | None = None
    link_session: str | None = None
    # Output only: True/False when the source says whether this is the turn's answer or
    # progress commentary (Codex ``phase``); None = the last output of the turn is final.
    final: bool | None = None
    inherited: bool = False
    global_key: str | None = None  # same value in two sessions = copied history
    raw_ref: str | None = None


@dataclass
class SessionInfo:
    id: str
    source: str
    fields: dict = field(default_factory=dict)


_PROVIDER_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"claude|opus|sonnet|haiku|fable|anthropic", re.I), "anthropic"),
    (re.compile(r"^(gpt|o\d|codex|chatgpt|text-embedding|openai)", re.I), "openai"),
    (re.compile(r"grok|xai", re.I), "xai"),
    (re.compile(r"gemini|gemma|google", re.I), "google"),
    (re.compile(r"composer|cursor", re.I), "cursor"),
    (re.compile(r"kimi|moonshot", re.I), "moonshot"),
    (re.compile(r"glm|zhipu|z-ai", re.I), "zhipu"),
    (re.compile(r"muse|llama|meta", re.I), "meta"),
    (re.compile(r"deepseek", re.I), "deepseek"),
    (re.compile(r"qwen", re.I), "alibaba"),
    (re.compile(r"mistral|codestral", re.I), "mistral"),
]

PROVIDER_LABELS = {
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "xai": "xAI",
    "google": "Google",
    "cursor": "Cursor",
    "moonshot": "Moonshot",
    "zhipu": "Zhipu",
    "meta": "Meta",
    "deepseek": "DeepSeek",
    "alibaba": "Alibaba",
    "mistral": "Mistral",
}


def provider_for_model(model: str | None) -> str | None:
    if not model or model in ("<synthetic>", "default", "auto"):
        return None
    for pat, prov in _PROVIDER_PATTERNS:
        if pat.search(model):
            return prov
    return None


def parse_ts(value) -> float | None:
    """Accept ISO strings, epoch seconds or epoch milliseconds."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        if v > 1e14:  # microseconds
            return v / 1e6
        if v > 1e11:  # milliseconds
            return v / 1000.0
        return v
    if isinstance(value, str):
        s = value.strip()
        if s.isdigit():
            return parse_ts(int(s))
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except ValueError:
            return None
    return None


_B64_RE = re.compile(r"data:([\w/+.-]+);base64,[A-Za-z0-9+/=\s]{200,}")
_LONG_B64_RE = re.compile(r"[A-Za-z0-9+/]{4000,}={0,2}")


def strip_binary(text: str) -> str:
    """Replace inline base64 payloads with a short placeholder."""
    if len(text) < 300:
        return text
    text = _B64_RE.sub(lambda m: f"[{m.group(1)} data, {len(m.group(0)) * 3 // 4 // 1024} KB]", text)
    return _LONG_B64_RE.sub(lambda m: f"[binary data, {len(m.group(0)) * 3 // 4 // 1024} KB]", text)


def to_text(value) -> str:
    """Flatten common content shapes (strings, block lists, dicts) into display text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("type")
                if t in ("image", "input_image", "local_image", "image_url"):
                    parts.append("[image]")
                elif "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                elif "content" in item:
                    parts.append(to_text(item["content"]))
                elif t == "encrypted_content" or "encrypted_content" in item:
                    parts.append("[encrypted]")
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        if "text" in value and isinstance(value["text"], str):
            return value["text"]
        if "content" in value:
            return to_text(value["content"])
    try:
        import orjson

        return orjson.dumps(value, option=orjson.OPT_INDENT_2).decode()
    except Exception:  # noqa: BLE001
        return str(value)


_OUTPUT_FIELDS = ("content", "output", "text", "stdout", "stderr", "error")
_RESULT_FIELDS = {*_OUTPUT_FIELDS, "status", "exitCode", "exit_code", "is_error", "isError",
                  "metadata", "duration_seconds", "value"}


def diagnostic_channels(data) -> str:
    """Keep all the diagnostic streams, including a main response alongside stderr."""
    if not isinstance(data, dict):
        return to_text(data)
    parts = [to_text(data.get(key)) for key in _OUTPUT_FIELDS]
    value = data.get("value")
    if isinstance(value, dict):
        parts.extend(to_text(value.get(key)) for key in _OUTPUT_FIELDS)
    elif value is not None:
        parts.append(to_text(value))
    return "\n".join(filter(None, parts))


def tool_result_envelope(value):
    """Decode at most one explicit result envelope, leaving ordinary JSON logs alone."""
    if not isinstance(value, str) or not value.lstrip().startswith("{"):
        return value
    import orjson

    try:
        obj = orjson.loads(value)
    except orjson.JSONDecodeError:
        return value
    if not isinstance(obj, dict):
        return value
    # Text and error alone are ambiguous outside a small protocol object.
    # Leave unrelated status documents (build IDs, logs, etc.) as literal text.
    if not obj.keys() <= _RESULT_FIELDS and not any(
        k in obj for k in ("content", "output", "value", "stdout", "stderr")
    ):
        return value
    if any(k in obj for k in ("isError", "is_error", "status", "error")) or tool_exit_code(obj):
        return obj
    return value


def tool_failure_status(*records) -> str | None:
    """An explicit failure in a result takes precedence over a completed wrapper."""
    for data in records:
        if not isinstance(data, dict):
            continue
        if data.get("isError") is True or data.get("is_error") is True or data.get("error"):
            return "error"
        if tool_status_text("", data.get("status")):
            return data["status"]
    return "error" if tool_exit_code(*records) is not None else None


def tool_exit_code(*records) -> int | None:
    """Find a nonzero process exit before a result envelope is flattened for display."""
    for record in records:
        if not isinstance(record, dict):
            continue
        for data in (record, record.get("metadata")):
            if not isinstance(data, dict):
                continue
            for key in ("exit_code", "exitCode"):
                code = data.get(key)
                if isinstance(code, str) and re.fullmatch(r"-?[0-9]{1,10}", code):
                    code = int(code)
                if type(code) is int and code:
                    return code
    return None


def tool_status_text(text: str, status: str | None) -> str:
    """Keep a terminal tool failure even if there was no result or stderr."""
    status = str(status or "").lower()
    if status in ("failed", "error", "cancelled", "canceled", "interrupted", "declined"):
        if not text.lower().startswith(("[exit ", "[error]", "[failed]", "[cancelled]", "[canceled]")):
            marker = status if status in ("failed", "error", "cancelled", "canceled") else "error"
            reason = f" {status}" if marker != status else ""
            return f"[{marker}]{reason}" + (f" {text}" if text else "")
    return text


def outcome_text(text: str, *records) -> str:
    """A tool's output, marked with the exit code or failure status its client recorded."""
    if code := tool_exit_code(*records):
        text = f"[exit {code}]\n{text}".rstrip()
    return tool_status_text(text, tool_failure_status(*records))


def json_text(value, limit: int = 20_000) -> str:
    """Pretty JSON for tool inputs, truncated."""
    import orjson

    if isinstance(value, str):
        s = value
    else:
        try:
            s = orjson.dumps(value, option=orjson.OPT_INDENT_2).decode()
        except TypeError:
            s = str(value)
    return s if len(s) <= limit else s[:limit] + f"\n… [{len(s) - limit} more characters]"
