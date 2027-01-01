"""Measure repeated calls from normalized archive events. No excerpts leave this stage."""

from __future__ import annotations

import json
import math
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import accumulate, pairwise

from ...commands import simple_commands
from ...index import _FAILURE_PREFIX, diagnostic_text
from ...mining import _ABORT, _MISSING, _PERMISSION, _TEST, _TOOL

_APPROVAL = re.compile(
    r"approval (?:is )?(?:needed|required|pending)|awaiting (?:approval|permission)", re.I
)
_PENDING = re.compile(
    r"\b(?:in[ -]progress|still running|pending|queued|in[ -]process|activating|starting)\b",
    re.I,
)
_WAIT = re.compile(
    r"^(?:sleep|wait|tail\s+(?:-f|--follow)|gh (?:run (?:view|watch)|pr (?:view|checks))|"
    r"systemctl (?:is-active|status)|(?:gitlab|glab) ci (?:status|view))\b",
    re.I,
)
_TERMINAL = re.compile(
    r"\b(?:fail|failed|failing|failures?|denied|declined|forbidden|aborted|cancel+ed|fatal|"
    r"bad config|connection refused|cannot (?:parse|connect)|not authorized|not permitted|"
    r"not found|could not be found|no such file|timed out)\b|\berror\s*:",
    re.I,
)
_NEGATED_STATE = re.compile(
    r"\b(?:0|no|not)\s+(?:(?:tests?|checks?|jobs?|steps?)\s+)?"
    r"(?:fail|failed|failing|failures?|errors?|cancel+ed|aborted|pending|queued|starting)\b",
    re.I,
)
_POLL_TOOL = re.compile(
    r"(?:^|[_.:])(?:sleep|wait|wait_agent|write_stdin|task_status|thread_wait|thread_read|"
    r"background_wait|pull_request_read|ci_status|job_status|poll)$",
    re.I,
)
_READ = re.compile(
    r"^(?:cat|head|tail|ls|rg|grep|find|stat|wc|git (?:diff|status|log|show))\b|"
    r"^(?:read|glob|grep|view_image|search|file_search)$",
    re.I,
)
_EDIT = re.compile(
    r"apply_patch|file_change|(?:^|[_.:])(?:edit(?:_file(?:_v\d+)?)?|write|multiedit)(?:$|[_.:])", re.I
)
_TEST_CALL = re.compile(
    r"\b(?:pytest|vitest|jest|cargo test|dotnet test|go test|npm test|ctest)\b", re.I
)
_TEST_COUNT = re.compile(r"\b(\d+) (?:tests? )?failed\b", re.I)
_TRANSIENT = re.compile(
    r"rate.limit|timed out|timeout|connection (?:reset|refused)|service unavailable|\b50[234]\b", re.I
)
_CAPPED = re.compile(r"\n… \[\d+ more characters\]$")
_SHELL_SEQUENCE = re.compile(r"[;|&<>\x60\n]|\$\(|^(?:timeout|watch|command)\s")
_GH_CHECKS = re.compile(r"^gh pr checks(?:\s|$)", re.I)
_GH_TALLY = re.compile(r"\b([1-9]\d*) (cancelled|canceled|failing|successful|pending)\b", re.I)
_GH_BUCKETS = {
    "fail": "failed",
    "cancel": "failed",
    "failure": "failed",
    "cancelled": "failed",
    "canceled": "failed",
    "timed_out": "failed",
    "action_required": "failed",
    "startup_failure": "failed",
    "error": "failed",
    "pending": "pending",
    "queued": "pending",
    "in_progress": "pending",
    "waiting": "pending",
    "requested": "pending",
    "expected": "pending",
    "pass": "success",
    "success": "success",
    "skipping": "success",
    "skipped": "success",
    "neutral": "success",
}
_READ_WRITE_FLAGS = re.compile(
    r"(?:^|\s)(?:-exec(?:dir)?|-delete|-ok(?:dir)?|-fls|-fprint(?:f|0)?|"
    r"--(?:output|compress-program|ext-diff|textconv|pre|pre-glob))(?=$|[=\s])"
)
_PRINT_LINES = re.compile(r"""^sed -n ['"]?\d+(?:,\d+)?p['"]?(?:\s+[^\s-]\S*)*$""")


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
        if isinstance(value, (dict, list)):
            return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except (ValueError, RecursionError):
        pass
    return text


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


@dataclass(frozen=True)
class CallMode:
    read: bool = False
    poll: bool = False
    test: bool = False
    pr_checks: bool = False


def _read_command(part: str) -> bool:
    program, _, args = part.partition(" ")
    if program == "sort":
        return not (_READ_WRITE_FLAGS.search(part) or re.search(r"(?:^|\s)-[A-Za-z]*o", args))
    if program == "uniq":
        # A second positional file is output. Only accept options that take no value.
        options, separator, paths = args.partition("-- ")
        words = options.split()
        if not all(
            not word.startswith("-")
            or re.fullmatch(r"-[cduizD]+|--(?:count|repeated|unique|ignore-case|zero-terminated)", word)
            or word == "-"
            for word in words
        ):
            return False
        inputs = [word for word in words if not word.startswith("-") or word == "-"]
        return len(inputs + (paths.split() if separator else [])) <= 1
    return bool((_READ.search(part) or _PRINT_LINES.search(part)) and not _READ_WRITE_FLAGS.search(part))


def _mode(tool: str, args: str) -> CallMode:
    command = _command(tool, args).strip()
    parts = (
        simple_commands(command, observational=True) if _SHELL_SEQUENCE.search(command) else [command]
    )
    operations = [part for part in parts if part.partition(" ")[0] != "cd"]
    readers = [_read_command(part) for part in operations]
    waits = [bool(_WAIT.search(part)) for part in operations]
    read = bool(readers) and all(readers)
    shell_poll = any(waits) and all(
        is_read or is_wait for is_read, is_wait in zip(readers, waits, strict=True)
    )
    polls = _POLL_TOOL.search(tool)
    if polls and polls.group(0).strip("_.:").lower() == "write_stdin":
        # Sending input can run a command or change state in an interactive session.
        polls = re.search(r'"chars":\s*""', args)
    poll = shell_poll or bool(polls)
    test = not read and bool(_TEST_CALL.search(command))
    return CallMode(read, poll, test, shell_poll and any(_GH_CHECKS.search(p) for p in operations))


def _errored(row, mode: CallMode) -> bool:
    text = row["text"] or ""
    if mode.read or mode.poll:
        # Stdout from a successful read can contain a log or test run from any time.
        return row["tool"] == "error" or bool(_FAILURE_PREFIX.match(text))
    return row["tool"] == "error" or bool(_TOOL.search(text) or _TEST.search(text))


def _gh_check_state(text: str) -> str | None:
    """Prefer the machine-readable bucket and tabular status column to arbitrary check names."""
    if text.lstrip().startswith("["):
        try:
            report = json.loads(text)
        except (ValueError, RecursionError):
            report = None
        statuses = (
            [item.get("bucket") or item.get("state") for item in report if isinstance(item, dict)]
            if isinstance(report, list)
            else []
        )
    else:
        statuses = [
            columns[1].strip() for line in text.splitlines() if len(columns := line.split("\t")) >= 3
        ]
    states = {_GH_BUCKETS.get(value.lower()) for value in statuses if isinstance(value, str)}
    if not states:
        tally = {
            "cancelled": "failed",
            "canceled": "failed",
            "failing": "failed",
            "pending": "pending",
            "successful": "success",
        }
        states = {tally[label.lower()] for _, label in _GH_TALLY.findall(text)}
    if "failed" in states:
        return "failed"
    if "pending" in states:
        return "pending"
    return "success" if states == {"success"} else None


def _wait_state(output: str, mode: CallMode, failed: bool) -> tuple[bool, bool]:
    text = _FAILURE_PREFIX.sub("", output)
    if mode.pr_checks and (state := _gh_check_state(text)):
        return state == "pending", state == "failed"
    if not failed:
        # Successful log commands can print historical failures and pending states.
        return False, False
    state = _NEGATED_STATE.sub("", text)
    terminal = output.lower().startswith(("[cancelled]", "[canceled]")) or bool(_TERMINAL.search(state))
    pending = not terminal and bool(_PENDING.search(state) or _APPROVAL.search(state))
    return pending, terminal


def _result_ids(native: str) -> tuple[str, ...]:
    if native.startswith("res:"):
        return (native.removeprefix("res:"),)
    if native.endswith((":out", ":result")):
        return (native.rsplit(":", 1)[0],)
    return ()


def _pair(rows: list, archived_id=None) -> dict[int, int]:
    """Match IDs first. A result without an ID may complete one unambiguous call."""
    by_id: dict[str, int] = {}
    outstanding: set[int] = set()
    pairs = {}
    for p, row in enumerate(rows):
        if row["kind"] == "tool_call":
            outstanding.add(p)
            identifier = archived_id(row) if archived_id else _native_id(row)
            if identifier:
                by_id[identifier] = p
        elif row["kind"] == "tool_result" and outstanding:
            identifier = archived_id(row) if archived_id else None
            options = (identifier,) if identifier else _result_ids(_native_id(row))
            match = next((by_id[n] for n in options if by_id.get(n) in outstanding), None)
            if match is None and not options and len(outstanding) == 1:
                candidate = next(iter(outstanding))
                if row["tool"] in {None, "tool", "error", rows[candidate]["tool"]}:
                    match = candidate
            if match is not None:
                pairs[match] = p
                outstanding.remove(match)
    return pairs


def _cause(tool: str, mode: CallMode, output: str, errors: int, scattered: bool) -> str:
    if mode.test or (errors and not (mode.read or mode.poll) and _TEST.search(output)):
        return "test"
    if errors and any(word in output.lower() for word in (*_PERMISSION, "approval denied")):
        return "permission"
    if errors and any(word in output.lower() for word in _MISSING):
        return "missing_path"
    if _APPROVAL.search(output) and not _TERMINAL.search(output):
        return "approval_wait"
    if mode.poll:
        return "polling"
    if _EDIT.search(tool):
        return "edit"
    if errors and _TRANSIENT.search(output):
        return "transient_tool"
    if errors:
        return "tool_failure"
    if mode.read:
        return "read"
    return "interleaved_work" if scattered else "other"


def _unchanged(rows, results):
    """A stored prefix and suffix cannot establish that the full result was unchanged."""
    return (
        bool(results)
        and all(0 < (rows[p]["text_len"] or 0) <= len(rows[p]["text"] or "") for p in results)
        and len({rows[p]["text"] for p in results}) == 1
    )


def _test_progress(texts: list[str], failures: list[bool], *, mixed: bool) -> bool:
    counts = [int(m.group(1)) if (m := _TEST_COUNT.search(text)) else None for text in texts]
    if not counts:
        return False
    if mixed and not failures[-1] and any(failures[:-1]):
        return True
    observed = [n for n in counts if n is not None]
    return (
        len(observed) >= 2 and observed[0] > observed[-1] and all(a >= b for a, b in pairwise(observed))
    )


def measure(
    rows: list, *, feedback_at: float | None = None, skipped=None, archived_id=None
) -> list[Repeat]:
    """Measure complete matching inputs, preserving failed retry cycles across read-only checks."""
    positions = [p for p, row in enumerate(rows) if row["kind"] == "tool_call"]
    by_key = defaultdict(list)
    keys = []
    for ordinal, p in enumerate(positions):
        row = rows[p]
        text = row["text"] or ""
        incomplete = (row["text_len"] or 0) > len(text) or _CAPPED.search(text)
        if text and not incomplete:
            key = (row["tool"] or "", _arguments(row))
            by_key[key].append(ordinal)
        else:
            key = (row["tool"] or "", "")
            if skipped is not None:
                skipped["capped_inputs" if incomplete else "missing_inputs"] += 1
        keys.append(key)
    groups = [(key, ordinals) for key, ordinals in by_key.items() if len(ordinals) >= 3]
    if not groups:
        return []
    pairs = _pair(rows, archived_id)
    texts = {p: diagnostic_text(rows[r]["text"] or "", rows[r]["tool"]) for p, r in pairs.items()}
    profiles = {key: _mode(*key) for key in set(keys)}
    modes = [profiles[key] for key in keys]
    reads = [mode.read for mode in modes]
    # A run may check its own log between retries. Other work breaks the chain.
    work = (not (mode.read or mode.poll) for mode in modes)
    boundaries = list(accumulate(work, initial=0))
    found = []
    for (tool, _), ordinals in groups:
        runs = [[ordinals[0]]]
        for a, b in pairwise(ordinals):
            intervening_work = boundaries[b] > boundaries[a + 1]
            if intervening_work:
                runs.append([])
            runs[-1].append(b)
        separated = [run[0] for run in runs if len(run) == 1]
        candidates = [(run, False) for run in runs if len(run) >= 2]
        if len(separated) >= 2:
            candidates.append((separated, True))
        for run, mixed in candidates:
            found.append(
                _measure_run(
                    rows,
                    positions,
                    pairs,
                    texts,
                    keys,
                    reads,
                    modes[run[0]],
                    run,
                    tool,
                    mixed,
                    feedback_at,
                )
            )
    return found


def _measure_run(rows, positions, pairs, texts, keys, reads, mode, run, tool, mixed, feedback_at):
    calls = [positions[i] for i in run]
    observed = [p for p in calls if p in pairs]
    results = [pairs[p] for p in observed]
    failures = [_errored(rows[p], mode) for p in results]
    outputs = [texts[p] for p in observed]
    states = (
        [_wait_state(output, mode, failed) for failed, output in zip(failures, outputs, strict=True)]
        if mode.poll
        else []
    )
    effective_errors = sum(terminal for _, terminal in states) if mode.poll else sum(failures)
    errors = (
        sum(failed or terminal for failed, (_, terminal) in zip(failures, states, strict=True))
        if mode.poll
        else effective_errors
    )
    end = max(calls + results)
    after = bisect_right(positions, end)
    next_call = positions[after] if after < len(positions) else len(rows)
    tail = rows[calls[-1] + 1 : next_call]
    interruption = any(
        r["kind"] == "event"
        and (
            r["tool"] in {"run_interrupt_request", "run_interrupt_result"}
            or _ABORT.search(r["text"] or "")
        )
        for r in tail
    )
    stop = rows[end]["ts"]
    intervention = interruption or (
        feedback_at is not None
        and stop is not None
        and 0 <= feedback_at - stop <= 120
        and next_call == len(rows)
    )
    scattered = run[-1] - run[0] + 1 != len(run)
    cause = _cause(tool, mode, "\n".join(outputs), errors, scattered)
    wait = mode.poll and all(
        not terminal and (not failed or pending)
        for failed, (pending, terminal) in zip(failures, states, strict=True)
    )
    last_result = pairs.get(calls[-1])
    last_failed = last_result is not None and (failures[-1] or bool(states and states[-1][1]))
    last_pending = last_result is not None and bool(states) and states[-1][0]
    if interruption:
        ending = "interrupted"
    elif next_call < len(rows) and (last_failed or last_pending or last_result is None):
        ending = "different_approach"
    elif last_pending:
        ending = "unrecovered"
    elif last_failed:
        ending = "failed"
    elif last_result is not None:
        ending = "tool_success"
    elif any(r["kind"] == "output" and r["final"] for r in tail):
        ending = "unknown"
    else:
        ending = "unrecovered"

    # Separate cycles with unrelated work between them. An uninterrupted retry cycle uses its
    # full elapsed span, even when a host only timestamps completed tool records.
    spans = [(p, pairs[p]) for p in observed] if mixed else [(calls[0], end)]
    deltas = [
        rows[b]["ts"] - rows[a]["ts"]
        for a, b in spans
        if rows[a]["ts"] is not None and rows[b]["ts"] is not None and rows[b]["ts"] > rows[a]["ts"]
    ]
    seconds = sum(deltas) if deltas else None
    if mixed:
        chars = sum(rows[p]["text_len"] or len(rows[p]["text"] or "") for p in calls)
    else:
        chars = sum(
            r["text_len"] or len(r["text"] or "")
            for r in rows[calls[0] : end + 1]
            if r["kind"] in {"thinking", "output", "tool_call"}
        )
    tokens = math.ceil(chars / 4)

    if intervention and (not mixed or ending == "interrupted"):
        impact = "harmful"
    elif wait and len(results) == len(calls) and ending == "tool_success":
        impact = "benign"
    elif cause == "test" and _test_progress(outputs, failures, mixed=mixed):
        impact = "benign"
    elif not mixed and effective_errors >= 2:
        impact = "harmful"
    elif (
        not mixed
        and cause == "read"
        and len(results) == len(calls)
        and _unchanged(rows, results)
        and (not scattered or _stable_read_cycle(rows, positions, pairs, keys, reads, run))
    ):
        impact = "harmful"
    elif not mode.poll and not errors and len(results) == len(calls) and not _unchanged(rows, results):
        impact = "benign"
    else:
        impact = "unknown"
    return Repeat(
        rows[calls[0]]["seq"],
        rows[end]["seq"],
        len(calls),
        errors,
        len(results),
        seconds,
        tokens,
        ending,
        impact,
        cause,
        intervention,
    )


def _stable_read_cycle(rows, positions, pairs, keys, reads, run):
    by_key = defaultdict(list)
    for i in range(run[0], run[-1] + 1):
        if not reads[i] or positions[i] not in pairs:
            return False
        by_key[keys[i]].append(pairs[positions[i]])
    return all(len(results) >= 2 and _unchanged(rows, results) for results in by_key.values())


def coverage(locations, skipped) -> dict:
    """Report every run and a bounded list of review locations without excerpts."""
    repeats = [r for _, _, r in locations]
    examples = []
    for impact in ("harmful", "unknown"):
        ranked = sorted(
            (entry for entry in locations if entry[2].impact == impact),
            key=lambda e: (e[2].priority, e[2].seconds or 0, e[2].estimated_output_tokens),
            reverse=True,
        )[:8]
        examples.extend({"session_id": sid, "prompt_seq": seq, **asdict(r)} for sid, seq, r in ranked)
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
        "calls_without_matched_result": sum(r.calls - r.results for r in repeats),
        "skipped_inputs": dict(skipped),
        "review_locations": examples,
    }
