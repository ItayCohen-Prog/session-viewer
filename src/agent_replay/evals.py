"""Versioned task contracts and candidate artifacts. Neither selects a host command."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .commands import simple_commands
from .index import Index, mask
from .mining import mine_session
from .sessions.segmenter import is_prompt
from .taxonomy import FailureCategory

MAX_BYTES = 2 * 1024 * 1024
MAX_PROMPT = 128_000
Text = Annotated[str, StringConstraints(min_length=1, max_length=MAX_PROMPT, pattern=r"\S")]
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}$")]


def safe_name(path: str) -> str:
    if (
        not path.isprintable()
        or len(path) > 240
        or "\\" in path
        or ":" in path
        or any(
            part.lower() in {"", ".", "..", ".git"} or len(part.encode("utf-8")) > 255
            for part in path.split("/")
        )
    ):
        raise ValueError("expected a relative file path without traversal")
    return path


FileName = Annotated[str, AfterValidator(safe_name)]
Files = Annotated[dict[FileName, str], Field(max_length=128)]


def safe_pattern(pattern: str) -> str:
    try:
        re.compile(pattern)
    except re.error:
        raise ValueError("expected a valid regular expression") from None
    return pattern


Pattern = Annotated[str, StringConstraints(min_length=1, max_length=2_000), AfterValidator(safe_pattern)]


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class ContainsGrader(Contract):
    kind: Literal["contains"] = "contains"
    needles: list[Text] = Field(min_length=1, max_length=32)


class FileGrader(Contract):
    kind: Literal["file"] = "file"
    path: FileName
    equals: str


class PythonGrader(Contract):
    kind: Literal["python"] = "python"
    code: Text


class AnswerGrader(Contract):
    """Search the final answer. Use absent for behavior a fix should remove."""

    kind: Literal["answer"] = "answer"
    pattern: Pattern
    expect: Literal["present", "absent"] = "present"

    def passes(self, output: str) -> bool:
        found = re.search(self.pattern, output, re.I | re.S)
        return bool(found) == (self.expect == "present")


class CommandGrader(Contract):
    """Judge the shell commands an agent ran. Writing or printing a command does not count.

    The pattern must match from the start of a command. Needs a solver that records tool calls.
    """

    kind: Literal["command"] = "command"
    pattern: Pattern
    expect: Literal["called", "not_called"] = "called"

    def passes(self, trace: list[ToolCall]) -> bool:
        found = any(
            re.match(self.pattern, command, re.S)
            for call in trace
            if re.search(r"bash|shell|terminal|command|monitor", call.tool, re.I)
            for command in simple_commands(call.input)
        )
        return found == (self.expect == "called")


class ToolGrader(Contract):
    """Judge the tools an agent used and the text it passed to them."""

    kind: Literal["tool"] = "tool"
    tool: Pattern = "."
    pattern: Pattern = "."
    expect: Literal["called", "not_called"] = "called"

    def passes(self, trace: list[ToolCall]) -> bool:
        found = any(
            re.search(self.tool, call.tool) and re.search(self.pattern, call.input, re.S)
            for call in trace
        )
        return found == (self.expect == "called")


Check = Annotated[
    ContainsGrader | FileGrader | PythonGrader | AnswerGrader | CommandGrader | ToolGrader,
    Field(discriminator="kind"),
]


# Far above any real run. A solver must refuse to report a cut trace, which could hide a command.
MAX_CALLS = 10_000
MAX_INPUT = 500_000


class ToolCall(Contract):
    """The input is the command for a shell tool, or the text values for any other tool."""

    tool: str = Field(min_length=1, max_length=200)
    input: str = Field(default="", max_length=MAX_INPUT)


def validate_tree(files: dict[str, str]):
    for name, content in files.items():
        safe_name(name)
        if "\0" in content:
            raise ValueError("workspace files must be text without NUL characters")
        if any(str(parent) in files for parent in Path(name).parents):
            raise ValueError("a file is also a parent directory")
    if len(files) > 128 or len(json.dumps(files, ensure_ascii=False).encode()) > MAX_BYTES // 2:
        raise ValueError("workspace exceeds 128 files or 1 MiB")


class Submission(Contract):
    output: str = Field(default="", max_length=128_000)
    files: Files = Field(default_factory=dict)
    # None means the solver cannot record tool calls, which differs from calling none.
    trace: list[ToolCall] | None = Field(default=None, max_length=MAX_CALLS)
    cost_usd: float | None = Field(default=None, ge=0, le=1e8)
    latency_ms: int | None = Field(default=None, ge=0, le=86_400_000)
    served_model: str | None = Field(default=None, min_length=1, max_length=200)
    input_tokens: int | None = Field(default=None, ge=0, le=10**10)
    cached_tokens: int | None = Field(default=None, ge=0, le=10**10)
    output_tokens: int | None = Field(default=None, ge=0, le=10**10)

    @model_validator(mode="after")
    def valid(self):
        if not self.model_fields_set.intersection({"output", "files"}):
            raise ValueError("a submission must include output or files")
        validate_tree(self.files)
        return self


class EvalTask(Contract):
    version: Literal[1]
    id: Identifier
    prompt: Text
    source_session_id: str | None = None
    prompt_seq: int | None = Field(default=None, ge=0)
    source: str | None = None
    harness: str | None = None
    model: str | None = None
    categories: list[FailureCategory] = Field(default_factory=list)
    commit: str | None = Field(default=None, pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    files: Files = Field(default_factory=dict)
    # Copies of user-level files such as .claude/CLAUDE.md, for solvers that emulate a home directory.
    home: Files = Field(default_factory=dict)
    checks: list[Check] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def valid(self):
        validate_tree(self.files)
        validate_tree(self.home)
        if len(self.model_dump_json(indent=2).encode()) >= MAX_BYTES:
            raise ValueError("task exceeds 2 MiB")
        return self

    def fingerprint(self):
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


def draft_fields(index: Index, session_id: str, *, seq: int | None = None) -> dict:
    """Let the local editor shorten long indexed prompts before task validation."""
    row = index.session(session_id)
    if row is None:
        raise KeyError(session_id)
    prompts = {m["seq"]: m["text"] for m in index.messages(session_id) if is_prompt(m)}
    if not prompts:
        raise ValueError("session has no user or delegated prompt to replay")
    hits = mine_session(index, session_id, evidence=False)
    if seq is not None:
        if seq not in prompts:
            seq = next((h.prompt_seq for h in hits if h.seq == seq), None)
        if seq not in prompts:
            raise ValueError("select a prompt or signal with a preceding prompt")
    else:
        seq = next((h.prompt_seq for h in hits if h.prompt_seq in prompts), None)
        if seq is None:
            if hits:
                raise ValueError("no signals have a recorded request. Select a prompt with --seq")
            seq = next(iter(prompts))
    prompt = mask(prompts[seq])
    digest = hashlib.sha256(f"{session_id}\n{seq}\n{prompt}".encode()).hexdigest()[:16]
    return dict(
        version=1,
        id=f"eval-{digest}",
        source_session_id=session_id,
        prompt_seq=seq,
        prompt=prompt,
        source=row["source"],
        harness=mask(row["harness"]) or None,
        model=index.turn_model(session_id, seq),
        categories=sorted({h.category for h in hits if h.prompt_seq == seq}),
    )


def extract_task(index: Index, session_id: str, *, seq: int | None = None, **fields) -> EvalTask:
    draft = draft_fields(index, session_id, seq=seq)
    if len(draft["prompt"]) > MAX_PROMPT:
        raise ValueError(f"Prompt exceeds {MAX_PROMPT:,} characters. Shorten it in the Replay editor.")
    return EvalTask(**draft, **fields)


def snapshot(repo: Path, revision: str, names: list[str]) -> dict:
    """Only materialize selected regular blobs. Never check out or run repository code."""

    def git(*args: str):
        p = subprocess.run(
            ["git", "--no-replace-objects", "--literal-pathspecs", "-C", str(repo), *args],
            capture_output=True,
            timeout=15,
        )
        if p.returncode:
            raise ValueError("cannot read Git snapshot, check repository, revision and file names")
        return p.stdout

    commit = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}").decode().strip()
    files = {}
    for name in names:
        safe_name(name)
        if any(
            part.lower().startswith(".env") or part.lower().endswith((".key", ".pem"))
            for part in name.split("/")
        ):
            raise ValueError("refusing to include a likely credential file")
        entry = git("ls-tree", "-z", commit, "--", name)
        if not entry.startswith((b"100644 blob ", b"100755 blob ")):
            raise ValueError(f"expected a committed regular file: {name}")
        obj = entry.split(b"\t", 1)[0].split()[2].decode()
        if int(git("cat-file", "-s", obj)) > MAX_BYTES // 2:
            raise ValueError("blob exceeds 1 MiB")
        value = git("cat-file", "blob", obj).decode()
        if "\0" in value:
            raise ValueError("binary inputs are unsupported")
        files[name] = value
        validate_tree(files)
    return dict(commit=commit, files=files)


def home_files(home: Path, names: list[str]) -> dict[str, str]:
    """Copy chosen instruction files. The originals are only read."""
    files = {}
    for name in names:
        path = home / safe_name(name.removeprefix("~/"))
        if path.suffix.lower() not in {".md", ".mdc"}:
            raise ValueError("only Markdown instruction files can be copied from your home")
        files[name.removeprefix("~/")] = read_bytes(path).decode()
    return files


def save_task(task: EvalTask, path: Path) -> None:
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with open(path, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        f.write(task.model_dump_json(indent=2) + "\n")


def read_bytes(path: Path) -> bytes:
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError(f"expected a regular file up to 2 MiB: {path}")
    return path.read_bytes()


def load_task(path: Path) -> EvalTask:
    return EvalTask.model_validate_json(read_bytes(path))


def load_suite(path: Path) -> list[EvalTask]:
    paths = sorted(path.glob("*.json")) if path.is_dir() else [path]
    if not 1 <= len(paths) <= 100:
        raise ValueError("select a task or a directory with 1 to 100 JSON tasks")
    tasks = [load_task(p) for p in paths]
    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("duplicate task ID in suite")
    for task in tasks:
        if not task.checks:
            raise ValueError(f"{task.id} is a draft. Add at least one reviewed check")
    return tasks
