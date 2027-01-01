"""Command line entry point: ``agent-replay <command>``."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import subprocess
import sys
from contextlib import closing, nullcontext
from pathlib import Path

from .adapters import Chat, Imported, Script
from .agents import ClaudeCode
from .analysis import STEPS, instructions, step_04_findings
from .diagnose import PATIENCE, make_analyst, render, render_fix, saved_fix, suggest, with_status
from .evals import (
    CommandGrader,
    ContainsGrader,
    PythonGrader,
    extract_task,
    home_files,
    load_suite,
    read_bytes,
    save_task,
    snapshot,
)
from .fixes import Fix, load_fix
from .history import history, record, save_fixes, saved_fixes
from .index import Index
from .mining import mine_index
from .models import select_models
from .report import render_report
from .runner import render_run, run_suite
from .sandbox import DEFAULT_IMAGE, ExecutionError, Sandbox
from .sessions import cli as sessions
from .taxonomy import FailureCategory as Category


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def output(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def percent(value):
    n = float(value)
    if not 0 < n <= 100:
        raise argparse.ArgumentTypeError("expected a percentage above 0 and up to 100")
    return n


def report(args):
    with closing(Index.open()) as idx:
        selection = select_models(idx, use=args.use_model, all_models=args.all_models)
        if sys.stderr.isatty() and not args.recent:
            print("Reading every session in scope. --recent 500 is faster.", file=sys.stderr)
        found = mine_index(
            idx,
            source=args.source,
            project=args.project,
            category=args.category,
            limit=args.recent,
            evidence=False,
            selection=selection,
        )
        found.load_evidence(idx, limit=args.limit, hits_per_session=12 if args.json else 4)
    if args.json:
        output(found.page(args.limit))
    else:
        print(render_report(found, max_sessions=args.limit), end="")


def suggest_fixes(args):
    destination = step_04_findings.destination(args.findings) if args.findings else nullcontext()
    with destination as findings, closing(Index.open()) as idx:
        selection = select_models(idx, use=args.use_model, all_models=args.all_models)
        analyst = None
        if args.analyst and not args.dry_run:
            analyst = make_analyst(args.analyst, args.analyst_model, selection, args.rates, idx)
        result = suggest(
            idx,
            selection,
            analyst,
            source=args.source,
            project=args.project,
            recent=args.recent,
            limit=args.limit,
            patience=args.patience,
            usage_limit=args.usage_limit,
            save=not args.no_save,
            progress=lambda line: print(line, file=sys.stderr),
        )
        rendered = render(result) if findings or not args.json else ""
        if args.json:
            output(result)
        else:
            print("\n".join(selection.lines()))
            print(rendered)
        if findings:
            findings.write("# Agent Replay findings\n\n" + rendered + "\n")


def workflow(args):
    print(instructions(args.step).rstrip())


def fixes(args):
    found = saved_fixes(args.limit, fix_id=args.id)
    if args.id and not found:
        raise ValueError("fix not found")
    if args.json:
        found = [with_status(item) for item in found]
        output(found[0] if args.id else found)
    else:
        print("\n".join(render_fix(item) for item in found) or "No saved fixes yet.")


def find_fix(value: str) -> Fix:
    if found := saved_fixes(1, fix_id=value):
        return saved_fix(found[0])
    return load_fix(Path(value))


def extract(args):
    fields = snapshot(args.repo, args.rev, args.file) if args.file else {}
    fields["home"] = home_files(Path.home(), args.home)
    checks = [CommandGrader(pattern=p) for p in args.require_command]
    checks += [CommandGrader(pattern=p, expect="not_called") for p in args.forbid_command]
    if args.expect:
        checks.append(ContainsGrader(needles=args.expect))
    for path in args.check:
        checks.append(PythonGrader(code=read_bytes(path).decode()))
    with closing(Index.open()) as idx:
        task = extract_task(idx, args.session_id, seq=args.seq, checks=checks, **fields)
    if args.output:
        save_task(task, args.output)
        print(args.output)
    else:
        print(task.model_dump_json(indent=2))


def run(args):
    fix = find_fix(args.fix) if args.fix else None
    tasks = load_suite(args.suite)
    executable = args.agent or any(isinstance(c, PythonGrader) for t in tasks for c in t.checks)
    timeout = args.timeout or (600 if args.claude else 30)
    if not args.claude and timeout > 600:
        raise ValueError("timeout must be between 1 and 600 seconds")
    if args.endpoint:
        if not args.model or not args.allow_send:
            raise ValueError("--endpoint needs --model and --allow-send to transmit prompts and files")
        if args.rates and any(not math.isfinite(n) or n < 0 for n in args.rates):
            raise ValueError("rates must be finite nonnegative USD per million tokens")
    elif args.model or args.rates or args.allow_send:
        raise ValueError("model, rates and --allow-send require --endpoint")
    sandbox = Sandbox(args.engine, args.image, min(timeout, 600)) if executable else None
    if args.agent:
        adapter = Script(args.agent, sandbox)
    elif args.endpoint:
        adapter = Chat(args.endpoint, args.model, timeout, args.rates)
    elif args.claude:
        adapter = ClaudeCode(args.claude, timeout, args.effort)
    else:
        adapter = Imported(args.submission)
    result = run_suite(
        tasks,
        adapter,
        sandbox=sandbox,
        repeat=args.repeat,
        fix=fix,
        jobs=args.jobs,
        keep=args.keep_answers,
    )
    if not args.no_save:
        record(result)
        if fix and not saved_fixes(1, fix_id=fix.id):
            save_fixes([{**fix.model_dump(), "id": fix.id}])
    if args.json:
        output(result)
    else:
        print(render_run(result))
    if any(t["status"] in {"error", "timeout"} for t in result["trials"]):
        return 2
    # A paired experiment can legitimately start with a failing baseline.
    return int(
        any(t["status"] == "fail" and (not fix or t["variant"] == "proposed") for t in result["trials"])
    )


def runs(args):
    results = history(args.limit, run_id=args.id)
    if args.id and not results:
        raise ValueError("run not found")
    if args.json:
        output(results)
    else:
        print("\n".join(render_run(r) for r in results) or "No saved runs yet.")


def mcp(args):
    from .mcp_server import serve_stdio

    serve_stdio(
        suite=args.suite,
        agent=args.agent,
        engine=args.engine,
        image=args.image,
        timeout=args.timeout or 30,
        analyst=args.analyst,
        analyst_model=args.analyst_model,
    )


def parser(former=False):
    """All commands. ``former`` is for ``session-viewer``, where ``run`` has always collected."""
    ap = argparse.ArgumentParser(
        prog="session-viewer" if former else "agent-replay",
        description="Find the instructions that make your agents misbehave and prove the fix. "
        "The evidence comes from a local archive of your agent sessions.",
        epilog="session-viewer is the former name of agent-replay. Its run command is collect; "
        "use agent-replay run to score tasks."
        if former
        else None,
    )
    ap.add_argument("-v", "--verbose", action="store_true", help="log more while collecting")
    sub = ap.add_subparsers(dest="cmd", required=True)
    categories = [c.value for c in Category]
    for name, handler, help_text in [
        ("report", report, "rank signals by affected sessions"),
        ("suggest", suggest_fixes, "find instructions that caused failures and edit them"),
        ("workflow", workflow, "list or read the analysis steps"),
        ("fixes", fixes, "inspect saved fixes and their replay results"),
        ("extract", extract, "turn a session into a private task draft"),
        ("run", run, "score a task or a directory of tasks"),
        ("runs", runs, "inspect saved run summaries or one run"),
        ("mcp", mcp, "serve local tools over stdio"),
    ]:
        if former and name == "run":
            continue
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=handler)
        if name in {"run", "report", "runs", "suggest", "fixes"}:
            p.add_argument("--json", action="store_true")
        if name in {"report", "runs", "fixes"}:
            p.add_argument("--limit", type=positive, default=20, help="maximum results to display")
        if name in {"report", "suggest"}:
            p.add_argument("--source")
            p.add_argument("--project", help="exact indexed project")
            p.add_argument("--recent", type=positive, help="scan only N most recently updated sessions")
            models = p.add_mutually_exclusive_group()
            models.add_argument(
                "--use-model",
                action="append",
                metavar="MODEL",
                help="replace the default scope (each family's most used and newest model)",
            )
            models.add_argument("--all-models", action="store_true", help="include every model")
        if name in {"suggest", "mcp"}:
            p.add_argument(
                "--analyst",
                metavar="claude|URL",
                help="send masked excerpts and instruction files to Claude Code or a chat completions URL",
            )
            p.add_argument("--analyst-model", help="default: your most used Claude model")
        if name in {"run", "mcp"}:
            p.add_argument("--engine", choices=["docker", "podman"])
            p.add_argument(
                "--image", default=DEFAULT_IMAGE, help="trusted local image containing python3"
            )
            p.add_argument(
                "--timeout",
                type=positive,
                help="seconds per solver or check (default 30, or 600 for --claude)",
            )
        if name == "report":
            p.add_argument("--category", choices=categories)
        elif name == "suggest":
            p.add_argument(
                "--dry-run", action="store_true", help="estimate tokens without sending anything"
            )
            p.add_argument(
                "--usage-limit",
                type=percent,
                metavar="PERCENT",
                help="stop before using more than this share of your weekly plan allowance",
            )
            p.add_argument("--limit", type=positive, metavar="CASES", help="read at most N cases")
            p.add_argument(
                "--patience",
                type=positive,
                default=PATIENCE,
                help="stop after N cases in a row without a usable fix",
            )
            p.add_argument("--rates", nargs=2, type=float, metavar=("INPUT", "OUTPUT"))
            p.add_argument("--no-save", action="store_true")
            p.add_argument(
                "--findings", type=Path, help="write completed findings to a private Markdown file"
            )
        elif name == "workflow":
            p.add_argument("step", nargs="?", choices=STEPS)
        elif name == "extract":
            p.add_argument("session_id")
            p.add_argument("--seq", type=int, help="prompt or signal sequence number")
            p.add_argument("-o", "--output", type=Path)
            p.add_argument("--repo", type=Path, default=Path.cwd())
            p.add_argument("--rev", default="HEAD")
            p.add_argument(
                "--home",
                action="append",
                default=[],
                metavar="PATH",
                help="copy this instruction file from your home, such as .claude/CLAUDE.md",
            )
            p.add_argument(
                "--require-command",
                action="append",
                default=[],
                metavar="REGEX",
                help="the agent must run a command that starts like this",
            )
            p.add_argument(
                "--forbid-command",
                action="append",
                default=[],
                metavar="REGEX",
                help="the agent must not run a command that starts like this",
            )
            p.add_argument(
                "--file", action="append", default=[], help="include this committed text file"
            )
            p.add_argument("--expect", action="append", default=[], help="required output substring")
            p.add_argument(
                "--check",
                type=Path,
                action="append",
                default=[],
                help="include a Python assertion script",
            )
        elif name == "run":
            p.add_argument("suite", type=Path)
            solver = p.add_mutually_exclusive_group(required=True)
            solver.add_argument("--agent", type=Path, help="Python adapter executed inside the sandbox")
            solver.add_argument("--submission", type=Path, help="grade one candidate JSON file")
            solver.add_argument("--endpoint", help="full OpenAI-compatible chat completions URL")
            solver.add_argument(
                "--claude", metavar="MODEL", help="Claude Code in a disposable home, using your login"
            )
            p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
            p.add_argument("--jobs", type=positive, default=1, help="trials to run at the same time")
            p.add_argument(
                "--keep-answers",
                type=Path,
                metavar="DIR",
                help="save each trial's tool calls and answer in an empty private folder",
            )
            p.add_argument("--model")
            p.add_argument(
                "--allow-send",
                action="store_true",
                help="send reviewed prompts and files to the endpoint",
            )
            p.add_argument(
                "--rates",
                nargs=2,
                type=float,
                metavar=("INPUT", "OUTPUT"),
                help="USD per million tokens",
            )
            p.add_argument("--repeat", type=positive, default=1)
            p.add_argument(
                "--fix",
                metavar="ID|FILE",
                help="pair trials with and without this instruction fix",
            )
            p.add_argument("--no-save", action="store_true")
        elif name in {"runs", "fixes"}:
            p.add_argument("id", nargs="?")
        elif name == "mcp":
            p.add_argument(
                "--suite", type=Path, help="explicitly enable offline runs for this reviewed suite"
            )
            p.add_argument("--agent", type=Path, help="fixed offline adapter for MCP runs")
    sessions.add_commands(sub, former_run=former)
    return ap


def main(argv: list[str] | None = None, *, former: bool = False) -> int:
    args = parser(former).parse_args(argv)
    if getattr(args, "archive", False):
        # These run as services, so let an unexpected error reach the journal with its traceback.
        sessions.setup_logging(args.verbose)
        return args.func(args)
    try:
        return args.func(args) or 0
    except KeyError as e:
        print(f"session not found: {e}", file=sys.stderr)
    except (ValueError, OSError, ExecutionError, sqlite3.Error, subprocess.TimeoutExpired) as e:
        print(f"agent-replay: {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
