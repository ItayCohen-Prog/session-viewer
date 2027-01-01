"""Measure repeated calls from normalized archive events. No excerpts leave this stage."""

from __future__ import annotations

import json
import math
import re
import shlex
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import accumulate, pairwise

from ...commands import simple_commands
from ...mining import _ABORT, _MISSING, _PERMISSION, _TEST
from .execution import Result, result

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
    r"^(?:cat|head|tail|ls|rg|grep|find|stat|wc|cut|jq|pwd|echo|git (?:diff|status|log|show))\b|"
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
_GH_STATUS = re.compile(r"^gh (?:pr checks|run (?:view|watch))(?:\s|$)", re.I)
_GH_SUMMARY = re.compile(
    r"^Some checks were (?:not successful|cancelled)|^Some checks are still pending|^All checks were successful",
    re.M,
)
_GH_REPO = re.compile(r"^(?:-R\S*|--repo(?:=\S+)?)$")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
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
_SHELL_TOOLS = {"shell", "Bash", "exec_command", "shell_command", "local_shell"}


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
            + min(3, math.log2(1 + _retry_cost(self.seconds, self.estimated_output_tokens)))
            + (self.ending in {"interrupted", "failed", "unrecovered"})
            + self.intervention
        )


def _retry_cost(seconds: float | None, tokens: int) -> float:
    return (seconds or 0) / 30 + tokens / 200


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
    if args.startswith(("{", "[")):
        try:
            values = json.loads(args)
        except (ValueError, RecursionError):
            return tool
        command = (values.get("command") or values.get("cmd")) if isinstance(values, dict) else values
        if isinstance(command, str):
            return command
        if isinstance(command, list) and command and all(isinstance(arg, str) for arg in command):
            return shlex.join(command)
        return tool
    return args if tool in _SHELL_TOOLS else tool


@dataclass(frozen=True)
class CallMode:
    read: bool = False
    poll: bool = False
    test: bool = False
    github_status: bool = False
    structured_query: bool = False


def _read_command(part: str) -> bool:
    program, _, args = part.partition(" ")
    if program == "sort":
        writes = any(
            "output".startswith(phrase) or "compress-program".startswith(phrase)
            for word in args.split()
            if word.startswith("--") and (phrase := word[2:].partition("=")[0])
        )
        return not (writes or _READ_WRITE_FLAGS.search(part) or re.search(r"(?:^|\s)-[A-Za-z]*o", args))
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


def _operation(part: str) -> str:
    """Remove recognized location/scope options before matching the command's action."""
    program, *args = part.split()
    if program == "gh":
        path = []
        cursor = 0
        while cursor < len(args) and len(path) < 2:
            word = args[cursor]
            cursor += 1
            if _GH_REPO.fullmatch(word):
                cursor += word in {"-R", "--repo"}
            else:
                path.append(word)
        args = path + args[cursor:]
    elif program == "systemctl":
        index = 0
        while index < len(args) and args[index].startswith("-"):
            index += 1
            if args[index - 1] in {
                "-H",
                "--host",
                "-M",
                "--machine",
                "-t",
                "--type",
                "--state",
                "-p",
                "--property",
                "-n",
                "--lines",
                "-o",
                "--output",
            }:
                index += 1
        args = args[index:]
    elif program == "git":
        while args and args[0] in {"-C", "--no-pager", "--paginate", "-P", "-p"}:
            args = args[2:] if args[0] == "-C" else args[1:]
    return " ".join((program, *args))


def _mode(tool: str, args: str) -> CallMode:
    command = _command(tool, args).strip()
    operations = [
        _operation(part)
        for part in simple_commands(command, observational=True)
        if part.strip() and part.partition(" ")[0] != "cd"
    ]
    readers = [_read_command(part) for part in operations]
    waits = [bool(_WAIT.search(part)) for part in operations]
    read = bool(readers) and all(readers)
    shell_poll = any(waits) and all(
        is_read or is_wait for is_read, is_wait in zip(readers, waits, strict=True)
    )
    polls = _POLL_TOOL.search(tool)
    if polls and polls.group(0).strip("_.:").lower() == "write_stdin":
        # Sending input can run a command or change state in an interactive session.
        try:
            request = json.loads(args)
        except (ValueError, RecursionError):
            request = None
        polls = isinstance(request, dict) and request.get("chars", "") == ""
    poll = shell_poll or bool(polls)
    test = not read and bool(_TEST_CALL.search(command))
    github = [part for part in operations if shell_poll and _GH_STATUS.search(part)]
    structured = any(re.search(r"(?:^|\s)--(?:json|jq)(?:[=\s]|$)", part) for part in github)
    return CallMode(read, poll, test, bool(github), structured)


def _github_check_state(text: str) -> str | None:
    """Use the final summary, status column or structured state instead of check names and log text."""
    text = _ANSI.sub("", text).strip()
    if summaries := list(_GH_SUMMARY.finditer(text)):
        text = text[summaries[-1].start() :]
    try:
        report = json.loads(text) if text.startswith(("[", "{", '"')) else None
    except (ValueError, RecursionError):
        report = None
    if isinstance(report, dict):
        state = report.get("status")
        statuses = [report.get("conclusion") if state == "completed" else state]
    elif isinstance(report, list):
        statuses = [
            item.get("bucket") or item.get("state") if isinstance(item, dict) else item
            for item in report
        ]
    elif isinstance(report, str):
        statuses = [report]
    else:
        lines = text.splitlines()
        statuses = [columns[1].strip() for line in lines if len(columns := line.split("\t")) >= 3]
        if lines and all(line.lower() in _GH_BUCKETS for line in lines):
            statuses = lines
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


def _wait_state(observation: Result, mode: CallMode, failed: bool) -> str:
    if mode.github_status and (state := _github_check_state(observation.body)):
        return state
    if observation.running:
        return "pending"
    if not failed:
        # Successful log commands can print historical failures and pending states.
        return "unknown" if mode.structured_query else "success"
    state = _NEGATED_STATE.sub("", observation.body)
    if observation.cancelled or _TERMINAL.search(state):
        return "failed"
    if _PENDING.search(state) or _APPROVAL.search(state):
        return "pending"
    return "unknown"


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


def _unchanged(results: list[Result]) -> bool:
    """A stored prefix and suffix cannot establish that the full result was unchanged."""
    return (
        bool(results)
        and all(r.complete and r.body.strip() for r in results)
        and len({r.body for r in results}) == 1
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
    evidence = {p: result(rows[r], rows[p]["tool"]) for p, r in pairs.items()}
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
                    evidence,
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


def _measure_run(rows, positions, pairs, evidence, keys, reads, mode, run, tool, mixed, feedback_at):
    calls = [positions[i] for i in run]
    observed = [p for p in calls if p in pairs]
    results = [pairs[p] for p in observed]
    observations = [evidence[p] for p in observed]
    failures = [r.errored(observational=mode.read or mode.poll) for r in observations]
    outputs = [r.body for r in observations]
    states = (
        [_wait_state(r, mode, failed) for failed, r in zip(failures, observations, strict=True)]
        if mode.poll
        else []
    )
    effective_errors = states.count("failed") if mode.poll else sum(failures)
    errors = (
        sum(failed or state == "failed" for failed, state in zip(failures, states, strict=True))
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
    wait = mode.poll and all(state in {"pending", "success"} for state in states)
    last_result = pairs.get(calls[-1])
    last_state = states[-1] if last_result is not None and states else None
    last_failed = last_result is not None and (failures[-1] or last_state == "failed")
    last_pending = last_result is not None and (observations[-1].running or last_state == "pending")
    if interruption:
        ending = "interrupted"
    elif next_call < len(rows) and (last_failed or last_pending or last_result is None):
        ending = "different_approach"
    elif last_pending:
        ending = "unrecovered"
    elif last_failed:
        ending = "failed"
    elif last_result is not None:
        ending = "unknown" if last_state == "unknown" else "tool_success"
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
        and len(calls) >= 3
        and (len(calls) >= 6 or _retry_cost(seconds, tokens) >= 1)
        and len(results) == len(calls)
        and _unchanged(observations)
        and (not scattered or _stable_read_cycle(positions, evidence, keys, reads, run))
    ):
        impact = "harmful"
    elif (
        not mode.poll
        and not errors
        and len(results) == len(calls)
        and (
            len({observation.body for observation in observations}) > 1
            or (all(r.complete for r in observations) and not _unchanged(observations))
        )
    ):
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


def _stable_read_cycle(positions, evidence, keys, reads, run):
    by_key = defaultdict(list)
    for i in range(run[0], run[-1] + 1):
        if not reads[i] or positions[i] not in evidence:
            return False
        by_key[keys[i]].append(evidence[positions[i]])
    return all(len(results) >= 2 and _unchanged(results) for results in by_key.values())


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
