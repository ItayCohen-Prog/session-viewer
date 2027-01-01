"""Separate archived execution metadata from the command's own output."""

import re
from dataclasses import dataclass

from ...index import _FAILURE_PREFIX, diagnostic_text
from ...mining import _TEST, _TOOL

_SHELL_RESULT = re.compile(
    r"(?:^|[_.:])(?:exec_command|write_stdin|shell_command|local_shell|shell)$", re.I
)
_WALL_TIME = r"Wall time: \d+(?:\.\d+)? seconds\r?\n"
_OUTPUT = r"(?:Final output|Output):[ \t]*(?:\r?\n|$)"
_UNIFIED_EXEC = re.compile(
    r"^(?:Chunk ID: [^\r\n]+\r?\n)?"
    + _WALL_TIME
    + r"(?:Process exited with code (?P<exit>-?\d+)\r?\n"
    + r"(?:Process running with session ID \d+\r?\n)?|"
    + r"(?P<running>Process running with session ID \d+)\r?\n)"
    + r"(?:Original token count: \d+\r?\n)?"
    + _OUTPUT
)
_LEGACY_EXEC = re.compile(
    r"^Exit code: (?P<exit>-?\d+)\r?\n" + _WALL_TIME + r"(?:Total output lines: \d+\r?\n)?" + _OUTPUT
)
_EXIT_ZERO = re.compile(r"^\[exit 0\]\s*", re.I)
_TRUNCATED_BODY = re.compile(
    r"^Warning: truncated output[^\r\n]*(?:\r?\nTotal output lines: \d+)?(?:\r?\n)*|"
    r"…\d+ (?:tokens|chars|bytes) truncated…"
)


@dataclass(frozen=True)
class Result:
    body: str
    complete: bool
    recorded_failure: bool | None
    running: bool = False
    cancelled: bool = False

    def errored(self, *, observational: bool) -> bool:
        if self.recorded_failure is not None:
            return self.recorded_failure
        return not observational and bool(_TOOL.search(self.body) or _TEST.search(self.body))


def result(row, call_tool: str | None) -> Result:
    """Recognize one outer transport envelope and leave nested stdout as data."""
    raw = row["text"] or ""
    complete = len(raw) >= (row["text_len"] or 0)
    text = diagnostic_text(raw, row["tool"])
    marked = _FAILURE_PREFIX.match(text)
    explicit_zero = _EXIT_ZERO.match(text)
    failure = row["tool"] == "error" or bool(marked)
    cancelled = bool(marked and re.search(r"\[cancel+ed\]", marked.group(), re.I))
    prefix = marked or explicit_zero
    body = text[prefix.end() :] if prefix else text
    if _SHELL_RESULT.search(call_tool or ""):
        envelope = _UNIFIED_EXEC.match(body) or _LEGACY_EXEC.match(body)
        if envelope:
            code = envelope["exit"]
            running = code is None
            output = body[envelope.end() :]
            output, notices = _TRUNCATED_BODY.subn("", output)
            return Result(
                output,
                complete and "Total output lines:" not in body[: envelope.end()] and not notices,
                failure or (bool(int(code)) if code is not None else False),
                running,
                cancelled,
            )
    return Result(
        body, complete, True if failure else False if explicit_zero else None, False, cancelled
    )
