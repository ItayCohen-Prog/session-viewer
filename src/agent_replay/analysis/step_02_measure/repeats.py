"""Measure repeated calls from normalized archive events. No excerpts leave this stage."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from ...mining import _ABORT, _MISSING, _PERMISSION, _TEST, _TOOL

_APPROVAL = re.compile(
    r"approval (?:is )?(?:needed|required|pending|denied)|awaiting (?:approval|permission)", re.I
)
_PENDING = re.compile(
    r"\b(?:in.progress|still running|pending|queued|in.process|background|timed out waiting)\b", re.I
)
_WAIT = re.compile(
    r"(?:^|[;&|]\s*|\bdo\s+|\btimeout\s+\S+\s+)(?:sleep|wait|tail\s+(?:-f|--follow))\b|"
    r"\b(?:gh (?:run|pr) (?:view|watch|checks)|"
    r"systemctl (?:is-active|status)|(?:gitlab|glab) ci (?:status|view))\b",
    re.I,
)
_POLL_TOOL = re.compile(
    r"(?:^|[_.:])(?:sleep|wait|wait_agent|write_stdin|task_status|thread_wait|thread_read|"
    r"background_wait|pull_request_read|ci_status|job_status|poll)(?:$|[_.:])",
    re.I,
)
_READ = re.compile(
    r"^(?:cat|head|tail|ls|rg|grep|find|stat|git (?:diff|status|log|show))\b|"
    r"^(?:read|glob|grep|view_image|search)$",
    re.I,
)
_EDIT = re.compile(
    r"apply_patch|file_change|(?:^|[_.:])(?:edit(?:_file(?:_v\d+)?)?|write|multiedit)(?:$|[_.:])", re.I
)
_TEST_CALL = re.compile(
    r"\b(?:pytest|vitest|jest|cargo test|dotnet test|go test|npm test|ctest)\b", re.I
)
_TRANSIENT = re.compile(
    r"rate.limit|timed out|timeout|connection (?:reset|refused)|service unavailable|\b50[234]\b", re.I
)


@dataclass(frozen=True)
class Repeat:
    first: int
    last: int
    calls: int
    errors: int
    results: int
    seconds: float | None
    estimated_output_tokens: int
    ending: str
    impact: str
    cause: str
    intervention: bool

    @property
    def priority(self) -> float:
        if self.impact != "harmful":
            return 0
        return (
            1
            + min(3, math.log2(1 + (self.seconds or 0) / 30 + self.estimated_output_tokens / 200))
            + (self.ending in {"interrupted", "failed", "unrecovered"})
            + self.intervention
        )


def _native_id(row) -> str:
    return (row["uid"] or "").partition("#")[2]


def _arguments(row) -> str:
    text = row["text"] or ""
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return text
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=False)
        if isinstance(value, (dict, list))
        else text
    )


def _command(tool: str, args: str) -> str:
    if args.startswith("{"):
        try:
            values = json.loads(args)
        except (ValueError, RecursionError):
            return tool
        if isinstance(values, dict):
            command = values.get("command") or values.get("cmd")
            return command if isinstance(command, str) else tool
    return args if tool in {"shell", "Bash", "exec_command"} else tool


def _status(row) -> bool:
    text = row["text"] or ""
    return row["tool"] == "error" or bool(_TOOL.search(text) or _TEST.search(text))


def _pair(rows: list, call_positions: list[int]) -> dict[int, int]:
    """Use native IDs when present. Infer only an adjacent compatible result."""
    by_id = {_native_id(rows[p]): p for p in call_positions if _native_id(rows[p])}
    pairs = {}
    for p, row in enumerate(rows):
        if row["kind"] != "tool_result":
            continue
        native = _native_id(row)
        options = [native]
        if native.startswith("res:"):
            options.append(native.removeprefix("res:"))
        if native.endswith((":out", ":result")):
            options.append(native.rsplit(":", 1)[0])
        match = next((by_id[n] for n in options if n in by_id and by_id[n] < p), None)
        if match is None and len(options) == 1 and p and rows[p - 1]["kind"] == "tool_call":
            if row["tool"] in {None, "error", rows[p - 1]["tool"]}:
                match = p - 1
        if match is not None:
            pairs.setdefault(match, p)
    return pairs


def _cause(tool: str, args: str, output: str, errors: int, scattered: bool) -> str:
    command = _command(tool, args)
    if _APPROVAL.search(output):
        return "approval_wait"
    if errors and any(word in output.lower() for word in _PERMISSION):
        return "permission"
    if errors and any(word in output.lower() for word in _MISSING):
        return "missing_path"
    # Poll only when the call is a wait, or status results actually show work pending.
    if _WAIT.search(command.strip()) or (
        _POLL_TOOL.search(tool)
        and (_PENDING.search(output) or "wait" in tool.lower() or "sleep" in tool.lower())
    ):
        return "polling"
    if _TEST_CALL.search(command) or (errors and _TEST.search(output)):
        return "test"
    if _EDIT.search(tool):
        return "edit"
    if errors and _TRANSIENT.search(output):
        return "transient_tool"
    if errors:
        return "tool_failure"
    if scattered:
        return "interleaved_work"
    if _READ.search(command.strip()):
        return "read"
    return "other"


def measure(rows: list, *, feedback_at: float | None = None) -> list[Repeat]:
    """Group complete inputs in a turn and measure the consecutive retry bursts."""
    positions = [p for p, row in enumerate(rows) if row["kind"] == "tool_call"]
    if len(positions) < 3:
        return []
    by_key = defaultdict(list)
    for ordinal, p in enumerate(positions):
        row = rows[p]
        text = row["text"] or ""
        if text and (row["text_len"] or 0) <= len(text):
            by_key[row["tool"] or "", _arguments(row)].append(ordinal)
    groups = [(key, ordinals) for key, ordinals in by_key.items() if len(ordinals) >= 3]
    if not groups:
        return []
    pairs = _pair(rows, positions)
    return [
        repeat
        for (tool, args), ordinals in groups
        for repeat in _measure_group(rows, positions, pairs, ordinals, tool, args, feedback_at)
    ]


def _measure_group(rows, positions, pairs, ordinals, tool, args, feedback_at):
    found = []
    bursts = []
    for ordinal in ordinals:
        if bursts and bursts[-1][-1] + 1 == ordinal:
            bursts[-1].append(ordinal)
        else:
            bursts.append([ordinal])
    runs = [burst for burst in bursts if len(burst) >= 2]
    remainder = [burst[0] for burst in bursts if len(burst) == 1]
    if len(remainder) >= 3:
        runs.append(remainder)
    if not runs:
        runs = [ordinals]
    for run in runs:
        scattered = run[-1] - run[0] + 1 != len(run)
        calls = [positions[i] for i in run]
        results = [pairs[p] for p in calls if p in pairs]
        errors = sum(_status(rows[p]) for p in results)
        end = max(calls + results)
        next_call = positions[run[-1] + 1] if run[-1] + 1 < len(positions) else len(rows)
        tail = rows[calls[-1] + 1 : next_call]
        final = any(r["kind"] == "output" and r["final"] for r in tail)
        interruption = any(
            r["kind"] == "event"
            and (
                r["tool"] in {"run_interrupt_request", "run_interrupt_result"}
                or _ABORT.search(r["text"] or "")
            )
            for r in tail
        )
        last_result = pairs.get(calls[-1])
        failed = last_result is not None and _status(rows[last_result])
        stop = rows[end]["ts"]
        intervened = interruption or (
            feedback_at is not None
            and stop is not None
            and 0 <= feedback_at - stop <= 120
            and next_call == len(rows)
        )
        if interruption:
            ending = "interrupted"
        elif next_call < len(rows) and (failed or last_result is None):
            ending = "different_approach"
        elif failed:
            ending = "failed"
        elif last_result is not None:
            ending = "tool_success"
        elif final:
            ending = "unknown"
        elif next_call < len(rows):
            ending = "different_approach"
        else:
            ending = "unrecovered"
        output = "\n".join((rows[p]["text"] or "") for p in results)
        cause = _cause(tool, args, output, errors, scattered)
        unchanged = (
            len(results) == len(calls)
            and bool(output.strip())
            and len({rows[p]["text"] for p in results}) == 1
        )
        if cause in {"polling", "approval_wait"} and not errors:
            impact = "benign"
        elif errors >= 2 and (not scattered or ending in {"failed", "interrupted", "unrecovered"}):
            impact = "harmful"
        elif not scattered and (intervened or (unchanged and cause == "read")):
            impact = "harmful"
        elif not errors and (scattered or ending == "tool_success" and not unchanged):
            impact = "benign"
        else:
            impact = "unknown"
        # For scattered calls, avoid charging the unrelated work between them.
        spans = [(p, pairs.get(p, p)) for p in calls] if scattered else [(calls[0], end)]
        seconds = (
            sum(
                rows[b]["ts"] - rows[a]["ts"]
                for a, b in spans
                if rows[a]["ts"] is not None
                and rows[b]["ts"] is not None
                and rows[b]["ts"] >= rows[a]["ts"]
            )
            if all(rows[a]["ts"] is not None and rows[b]["ts"] is not None for a, b in spans)
            else None
        )
        # Count archived model-generated text, excluding tool outputs and user prompts.
        chars = sum(
            max(r["text_len"] or 0, len(r["text"] or ""))
            for a, b in spans
            for p, r in enumerate(rows[a : b + 1], a)
            if r["kind"] in {"thinking", "output"} or p in calls
        )
        found.append(
            Repeat(
                rows[calls[0]]["seq"],
                rows[end]["seq"],
                len(calls),
                errors,
                len(results),
                seconds,
                math.ceil(chars / 4),
                ending,
                impact,
                cause,
                intervened,
            )
        )
    return found


def coverage(groups) -> dict:
    """Report every measured repeat, including a measured zero."""
    repeats = [r for group in groups for r in group]
    return {
        "runs": len(repeats),
        "by_impact": dict(Counter(r.impact for r in repeats)),
        "by_ending": dict(Counter(r.ending for r in repeats)),
        "by_cause": dict(Counter(r.cause for r in repeats)),
        "seconds": round(sum(r.seconds or 0 for r in repeats), 3),
        "runs_with_timestamps": sum(r.seconds is not None for r in repeats),
        "estimated_output_tokens": sum(r.estimated_output_tokens for r in repeats),
        "runs_with_errors": sum(bool(r.errors) for r in repeats),
        "runs_with_intervention": sum(r.intervention for r in repeats),
    }
