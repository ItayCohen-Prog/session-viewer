# Agent Replay field guide

[Offline quick start](../README.md#try-it-without-an-archive-or-api-key) · [Plugin setup](../plugins/README.md) · [Design rationale](DECISIONS.md) · [HTTP API](API.md#replay)

Replay reads the index that `agent-replay collect` builds. Standalone tasks, scoring and run history also work on a machine with no archive, GPU or provider credentials. Use Linux, Python 3.13 or later and `uv sync --locked` from the checkout. Activate `.venv` or prefix the commands below with `uv run`. To update the local web UI from source, run `npm ci --prefix web && npm run build --prefix web` and restart the web server.

## 1. Find an incident

```sh
agent-replay report --recent 500 --limit 10
agent-replay report --source codex --category test_failure --json
agent-replay report --project "$PROJECT" --use-model claude-opus-5-5
```

Set `PROJECT` to the exact indexed project. The CLI scans all visible sessions unless you set `--recent`. Hidden mirrors and inherited messages are excluded. The collector preserves silent T3 command failures and explicit error statuses from T3, Cursor and Gemini tools. Existing archives pick up these parser updates during normal indexing. Prompt-only histories remain searchable and count toward the scanned window, but cannot trigger an incomplete-turn signal. The web UI and MCP use 500 recent sessions by default and cap the window at 2,000. Long-lived processes reuse a bounded in-memory cache keyed by index identity, session and content version. No embeddings, labeling calls or second collector are needed.

**Models in scope.** A failure of a model you no longer use is rarely worth fixing. For each model family in the archive, and each family your Codex login lists, Replay keeps the most used recent model and the newest one. Usage counts messages with a 30-day half-life. Dated snapshots and effort suffixes count as one model. The report prints the choice, the reasons and the number of sessions left out, including sessions with no model label. Repeat `--use-model NAME` to choose your own scope or pass `--all-models`. The same options exist on `suggest`, the MCP tools and, as a checkbox, in the web UI.

**Upgrading an archive.** The next normal collection checks Cursor IDE and SDK exports once for missing tool diagnostics, even when the native database is unchanged. It appends updated bubbles and refreshes matching SDK calls in their original positions, retaining replaced SDK logs under `.versions/`. It cannot recover fields already absent from both the archive and the native store. Replay queries never trigger collection or migrate the index.

T3 can deliver one run's results after a second request has started. The importer groups messages by run and preserves item order within each run. Where a run ID is missing, it uses an unambiguous run interval or a matching prompt or response boundary. Check the transcript before extraction when timestamps or run metadata are incomplete. A provider error and a stopped run are separate observations. The report can include both for the same request.

| Signal | What triggered it |
| --- | --- |
| `test_failure` | Assertion failures or recognizable test runner summaries |
| `tool_error` | Explicit error results, tracebacks or nonzero exit status |
| `permission_denied` | Access failure in tool output |
| `missing_path` | Missing file or directory diagnostics |
| `user_correction` | A subsequent prompt with a clear correction, such as "not what I asked". `suggest` looks for milder pushback too, because a model then checks each case |
| `api_error` | Provider errors, rate limits or error status events |
| `turn_aborted` | Interruption, cancellation or aborted turn event |
| `incomplete` | No final answer recorded after the last user or inbound agent turn |
| `context_pressure` | A recorded context compaction |

The rules mostly recognize English diagnostics. A failing test can be deliberate. A session can be in progress. A tool may print an error from documentation. Check the surrounding turns before acting. One message can match multiple signals. `by_category` counts affected sessions once per category and `hit_counts` counts every hit. The CLI shows the first 20 affected sessions by default, with four hits each in text or twelve in JSON. Expand a session in Replay and page through the remaining hits to create an eval from any linked turn. Evidence excerpts focus on the matched signal after masking. Use the reader for complete context.

## 2. Define a regression

From **Replay → Signals**, open a message number, review the request and choose **Create eval**. Edit the prompt and download a draft. For indexed requests above the 128,000-character task limit, the editor shows the full indexed text and how much to shorten it. CLI extraction rejects oversize prompts. A literal answer check is optional. Alternatively use a session ID and the **prompt_seq** field from the JSON report.

```sh
mkdir -p "$HOME/private-evals"
agent-replay extract "$SESSION_ID" --seq "$PROMPT_SEQ" \
  --repo "$REPO" --rev "$BASE_COMMIT" --file price.py \
  --check "$HOME/check_discount.py" -o "$HOME/private-evals/discount.json"
```

For this example, prepare a check file that imports `after_discount` and asserts the cases in the [sample task](../examples/replay/tasks/discount.json). Select the commit from **before** the fix. Repeat `--file` for each required module, fixture or existing instruction file. Git blob reads do not check out a tree. Only committed regular UTF-8 files are supported. Symlinks, absolute paths, traversal and common credential filenames are rejected. File contents are copied exactly and can contain secrets. Check them yourself.

Without `--seq`, extraction selects the prompt associated with the first replayable hit, falling back to the first prompt in a session with no signals. A T3 or Cursor SDK run with no recorded request cannot borrow the previous turn's prompt. An encrypted Codex delegation also starts a separate turn but cannot supply a task prompt. When all signals lack a request, select an explicit prompt to create a separate task. A user message or inbound delegation starts a turn. Outgoing delegations and replies stay within the current turn. A prompt sequence selects that turn directly. The model label comes from the last labelled output, tool call or run event within the turn. When none is available, the model stays unknown. Changing a T3 thread or Cursor composer default cannot relabel earlier turns. A tool or event hit can also select its preceding prompt. For a correction, use its `prompt_seq` to capture the earlier request. Combine context from earlier turns manually if needed. Replay cannot recover an unrecorded worktree. The prompt comes from the index, subject to the parser's text cap and best-effort masking. CLI output files use exclusive creation and owner-only permissions. Keep downloaded tasks outside version control.

### Task contract

A suite is a single JSON task or a directory of 1–100 top-level JSON files with distinct IDs. This is a complete task that needs no container when graded against an imported answer.

```json
{
  "version": 1,
  "id": "health-contract",
  "prompt": "Write ok followed by a newline to health.txt and reply with the endpoint path /health.",
  "files": {},
  "categories": ["user_correction"],
  "checks": [
    {"kind": "file", "path": "health.txt", "equals": "ok\n"},
    {"kind": "contains", "needles": ["/health"]}
  ]
}
```

- IDs start with a letter or digit and allow letters, digits, dots, underscores and hyphens up to 80 characters. Optional provenance includes `source_session_id`, `prompt_seq`, `source`, `harness`, `model` and `commit`. Solvers only receive the prompt and starting files.
- Checks run in order and stop at the first failure. Put prerequisites such as required files before a Python check that imports them. `contains` requires every literal substring, ignoring case but preserving surrounding whitespace. Prompts, checks and Python code must contain at least one non-whitespace character and retain their original spacing. `file` checks exact final text including newlines. `python` runs a Python assertion script from the workspace with the answer available as `output`. Normal completion passes. Assertions and exceptions traced to workspace modules (including syntax errors and missing imports from those files) fail the candidate. A broken check or missing runtime dependency is a grader error. A mismatch in the callable signature can raise in the check before the candidate runs. Assert the interface and translate contract violations into assertion failures, as in the [discount task](../examples/replay/tasks/discount.json). For expected output parsing or absent files, assert validity or existence before using them. Each Python check gets a new container. Workspace modules take priority in the verifier. A conflicting module in the starting tree is a task error. A conflict introduced by a candidate fails that attempt. Avoid built-in and frozen module names, and use explicit packages with `__init__.py` to prevent namespace collisions. Use tests that allow all valid solutions.
- A task with zero checks is a draft. The runner rejects drafts, unknown fields, unsafe paths and duplicate IDs. Maximums are 12 checks, 128 files, 1 MiB of JSON workspace, 2 MiB per input document and 128,000 characters per prompt or answer. An agent that changes more files than that ends the trial with an error.
- Exercise an unchanged or incorrect submission and a known-good one. If both pass or both fail, investigate the grader before comparing models. Tests share a process with any candidate modules they import. A deliberately adversarial module could interfere with the checks.

## 3. Choose a solver

### Imported results

Any agent can produce a candidate. Save this example as `answer.json` alongside the preceding example saved as `health.json`.

```json
{"output":"GET /health","files":{"health.txt":"ok\n"},"latency_ms":750,"cost_usd":0.002}
```

```sh
agent-replay run health.json --submission answer.json --json
```

Every candidate must explicitly include `output` or `files`. Use `{"files": {}}` to intentionally leave the workspace unchanged. An empty object or metrics alone cannot pass a preservation check. The file map overlays complete new or modified UTF-8 files onto the starting snapshot. Workspace contents must be NUL-free. Each path component is limited to 255 UTF-8 bytes. Deletions, binary data and file metadata are outside this format. Imported results score one task once. Time and cost are optional caller assertions. Omit unknown values. A solver may also supply `served_model`, `input_tokens` and `output_tokens`.

### Offline agent

```sh
podman pull docker.io/library/python:3.13-slim-bookworm
agent-replay run examples/replay/tasks --agent examples/replay/solver.py --repeat 3
```

The [sample solver](../examples/replay/solver.py) is a deterministic positive control. An adapter is a Python script running inside the operator's image in `/work`. It can read the starting files directly and gets `prompt` and `files` as globals. Invoke your offline program there, then print one candidate JSON object to stdout, including changed file contents. Local edits alone disappear when the container exits. No credentials, transcript, expected answers or test scripts are passed to the solver. A custom `--image` must contain `python3` and any required dependencies. Use separate, trusted images or machines for workloads with different trust requirements.

### Model endpoint

```sh
agent-replay run examples/replay/tasks \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model local-code --allow-send --repeat 3
```

This single-turn adapter targets an OpenAI-compatible chat completions API supporting JSON object responses. Supply a full URL. Only HTTPS and loopback HTTP are accepted. Set `AGENT_REPLAY_API_KEY` for a bearer token if required. The OpenAI key used for topic names is separate. Redirects and proxy environment variables are disabled. The host sends a format instruction, the reviewed prompt, model name and all starting files, including any proposed instructions, to the selected endpoint. Check provider data handling and fees before enabling this option. Each repeat and comparison variant issues a new request.

Use `--rates INPUT OUTPUT` for estimated USD per million prompt and completion tokens. For example, `--rates 1 2` prices 12 input and four output tokens at $0.000020. These are illustrative rates. Special pricing, caching and provider discounts are outside the estimate. Unknown usage or missing rates yield unknown cost. Served model and counters come from response metadata when present. The model's generated text cannot supply a price.

### Claude Code

```sh
agent-replay run "$HOME/private-evals" --claude claude-opus-5-5 --effort xhigh --repeat 5 --jobs 4
```

This runs the real Claude Code client with your existing login, so instruction files, skills and tools load the way they do in a normal session. It needs Linux, `bwrap` and `pasta` (package `passt`, installed with Podman on most systems). Each trial gets a disposable home and a Git repository built from the task. Trials use your plan or API credit. The run stops before starting if the login is about to expire.

What the agent can and cannot reach:

- Your real home, settings, MCP servers, SSH agent and other processes are not visible.
- It gets the current access token, which expires within hours, or the API key you set. The refresh token and other saved logins stay outside.
- It can use the internet, because the client needs the model. It cannot reach services on this machine's loopback address, such as Agent Replay's own web UI. Other devices on your network stay reachable.
- It runs without permission prompts. Only run tasks you reviewed.

Add `--keep-answers DIR` to save each trial's tool calls, final answer and changed files in an empty folder that only you can read. Use it when a score surprises you. In our own experiment it showed that a fake command, not the fix, was at fault. The run ledger itself never stores answers.

Every root instruction file in the task is loaded, including ones that Claude Code skips by itself: `~/.codex/AGENTS.md`, `GEMINI.md`, an `AGENTS.md` beside a `CLAUDE.md`, and Cursor rules with `alwaysApply: true`. So you can test their wording here, but not Codex, Gemini or Cursor themselves. Include only the files you want the agent to read. If two instruction files in a task are identical, a fix changes both.

Tasks for this solver can use these extra fields.

- `home` adds files to the disposable home, such as `.claude/CLAUDE.md`. `extract --home .claude/CLAUDE.md` copies the current one. A script under `bin/` replaces a command, so a fake `ssh` or `gh` can stand in for a server.
- A `command` check looks at the shell commands that ran: `{"kind":"command","pattern":"gh pr merge","expect":"called"}`. The regular expression must match from the start of a command, so `npm test` matches `cd app && CI=1 npm test` but not `echo npm test` or a file that mentions it. Commands passed to `bash -c`, `eval`, `env`, `sudo`, `xargs`, `find -exec` or a shell's input count. Aliases, arrays and programs started from another language's code are not followed, so pair a `not_called` check with one on the result. The check cannot see inside a script file the agent wrote and then ran, or tell that a condition skipped a command. Use `not_called` for actions that must not happen. `extract --require-command` and `--forbid-command` write these checks.
- A `tool` check covers other tools: `{"kind":"tool","tool":"^Web","expect":"not_called"}`. An optional `pattern` searches the text the agent passed to the tool.
- An `answer` check matches a regular expression in the final reply, with `"expect":"present"` or `"absent"`.

## 4. Fix the instruction that caused it

```sh
agent-replay suggest                                   # free, on this machine only
agent-replay suggest --analyst claude                  # read the few cases that matter
agent-replay suggest --analyst claude --usage-limit 10 # stop at 10% of your weekly plan
agent-replay fixes
```

The CLI and MCP use the same ordered workflow. List the folders with `agent-replay workflow` and read each step with `agent-replay workflow STEP`. Use `agent-replay suggest --findings PATH/findings.md` to save the completed result as private Markdown.

```text
analysis/
├── step_01_scope/       Select sessions from the read-only index
├── step_02_measure/     Measure repeats, detect other signals, deduplicate and group incidents
├── step_03_review/      Review representative evidence within the analyst budget
└── step_04_findings/    Verify coverage and assemble findings
```

The step files use progressive disclosure, as in [Claude Code skills](https://code.claude.com/docs/en/skills#add-supporting-files). [Nested AGENTS.md files](https://agents.md/) scope instructions to a checkout path. Here the stages also run in installed CLI and MCP processes, so the package carries the step files and checks that the measurement ran before analyst review or findings. This follows the fixed stages and intermediate checks in [Anthropic's workflow guide](https://www.anthropic.com/research/building-effective-agents).

1. **Scope.** Apply source, project, recency and model filters before reading messages.
2. **Measure.** The local scan tracks exact repeated inputs, matched tool results, elapsed time, nearby interventions and estimated generated tokens. The report includes successful waits, interleaved work and uncertain repeats. Cost and recovery can raise a harmful repeat's rank without user pushback. High-impact repeats without an actionable instruction remain available in the bounded review locations. Findings report missing inputs and results even when no repeats can be measured. Then Replay deduplicates copied turns and groups incidents by a likely shared cause. It looks for loaded instruction paragraphs at their recorded path and in relevant checkouts. Candidate rules must still be readable and editable.
3. **Review.** An optional analyst reads short, masked packets in batches of six. If a verdict is missing, Replay asks once more before marking it unread. The run stops after 24 groups without a usable fix by default. Answers are cached so a second run pays only for new packets.
4. **Findings.** The result reports repeat coverage, the groups skipped before review, remaining uncertainty, analyst usage and evidence-backed proposals.

There is no fixed token cap. `--dry-run` prints the estimate, `--limit` reads at most N groups, and `--usage-limit` stops before the run uses more than that share of your weekly plan. Every result reports tokens, cost and why it stopped. `--analyst` also accepts a chat completions URL, including a local one.

Some sources do not record which rules they loaded. The result counts those incidents. Rules that live only in Cursor's settings have no file, so Replay cannot propose an edit for them.

A proposal to add a new rule gets one more check, because the packets show only the rules that share words with the case. Replay first looks for the same text in the instruction files that are in effect, then sends their masked text once and asks whether another rule already covers it. If so, the proposal is rejected with the existing words: the agent ignored that rule or you added it later, and repeating it changes nothing.

Each fix names the text that caused the behavior and replaces it. A proposal is rejected when it leaves that text in place and appends a reminder, when it relies on advice nobody can check ("be careful", "make sure"), when it names no trigger, or when it no longer matches the file. Replay never edits your files.

### Prove it

A fix is a hypothesis until it is replayed. Turn the evidence into tasks, add at least one task that the fix must **not** change, and run both versions.

```sh
agent-replay extract "$SESSION_ID" --seq "$PROMPT_SEQ" --home .claude/CLAUDE.md \
  --repo "$REPO" --rev "$COMMIT" --file AGENTS.md --require-command "npm test" \
  -o "$HOME/private-evals/runs-tests.json"
agent-replay run "$HOME/private-evals" --claude claude-opus-5-5 --fix "$FIX_ID" --repeat 5
agent-replay runs "$RUN_ID"
```

Only the copies inside the trial change. The order of the two arms alternates. The result lists passes per task before and after, improved and regressed pairs, tokens, cost and an exact two-sided sign test over the pairs that changed. Repeats of one task are not independent evidence, so read the per-task lines before the p-value. `agent-replay fixes` and the **Fixes** tab then show the latest result beside the fix. A later run can word the same fix differently. The list then shows the newest and names the earlier ones, whose IDs still work. This compares words, so now and then it lists a fix twice or folds two that are close. Tested and applied fixes are always listed. Judge it on tasks that failed before the change. A task that passes in both arms shows only that nothing broke.

If some tasks still fail, the edit is too narrow. Export it, change the wording and replay the file. The new version is saved next to the first.

```sh
agent-replay fixes "$FIX_ID" --json > fix.json
agent-replay run "$HOME/private-evals" --claude claude-opus-5-5 --fix fix.json --repeat 5
```

Success is passes divided by graded trials. Malformed solver output and invalid candidate trees count as failed attempts. Completed chat responses retain provider-reported model and token counts even on these failures. Timeouts and harness errors are reported separately. With no graded trials success is unknown. Median latency covers completed solver calls, including sandbox startup for scripts. Per-trial elapsed time includes grading. Cost totals count known amounts only. CLI exit codes are 0 for all passing (proposed arm for comparisons), 1 for a failed check or invalid command input and 2 for runtime errors or timeouts. Argument parsing also uses 2 for usage errors.

## Isolation and private data

- CLI and MCP read `AGENT_REPLAY_DB`, then `SESSION_VIEWER_DATA_DIR/index.db`, then the configured index. HTTP always uses the configured index. Runs are saved to `agent-replay/runs.db` beside the index or `$AGENT_REPLAY_HOME/runs.db`. Set the same override in each process. Use `--no-save` for an ephemeral CLI run.
- The ledger stores structured metrics, labels, per-trial outcomes, task and adapter hashes, image identity, pricing, proposed fixes and analyst verdicts. It omits prompts, outputs, candidate files, provider error bodies and credentials. Solvers and checks receive files in sorted path order, matching the task fingerprint. Keep the exact tasks, agent code and image to reproduce a run. A provider alias or stochastic model can still change behavior.
- Podman is preferred when present. Select `--engine docker` explicitly if needed. Images are resolved locally to immutable IDs before a run. No implicit pull or host execution fallback occurs. Each container runs non-root with no external networking, no host workspace mounts, a read-only root, temporary filesystems, no extra capabilities, one CPU, 256 MiB memory and 48 processes. Use a runtime with resource controls enabled. The default timeout is 30 seconds per container or provider operation, configurable from 1 to 600. Combined container output is limited to 2 MiB. Raw stdout and stderr are discarded after parsing.
- Images and adapters are operator choices. Review tasks and code. Containers share a host kernel. For hostile code, use a separate disposable VM. The runner is for small regression fixtures, not faithful recreation of an entire interactive session.

## Model Context Protocol

`agent-replay mcp` speaks stdio. Use the [host instructions](../plugins/README.md) for installation. Keep tool access scoped to trusted clients.

| Tool | Example arguments | Result |
| --- | --- | --- |
| `search_sessions` | `{"query":"coupon","limit":5}` | Matching visible metadata, without message bodies |
| `failure_stats` | `{"source":"codex","recent":200}` | Distinct sessions, raw hits and the models in scope |
| `list_failures` | `{"category":"test_failure"}` | Session references with evidence and prompt sequences |
| `suggest_fixes` | `{"usage_limit_percent":10}` or `{"dry_run":true}` | Root-cause fixes with their exact edits, tokens spent and the stop reason |
| `list_fixes` | `{"limit":5}` | Saved fixes with evidence references and the latest replay result |
| `eval_runs` | `{"limit":5}` or `{"run_id":"…"}` | Summaries or up to 50 trials of a saved run |

`suggest_fixes` always runs the free local tiers. It calls a model only when the operator starts the server with `--analyst claude` or a URL. A long run continues in the background: the tool returns `running` and the next call returns the result.

Only an operator can enable execution. Start the server with fixed absolute paths. Restart to reload task or solver changes.

```sh
agent-replay mcp --suite "$PWD/examples/replay/tasks" --agent "$PWD/examples/replay/solver.py"
```

This adds `list_evals` and `run_eval`. A call with `{"task_id":"discount-floor"}` runs one approved offline task and records its result. Calls cannot provide code, paths, URLs, environment variables or model credentials. The HTTP API has no execution route.

## Verification

```sh
uv sync --locked
uv run ruff check
uv run ruff format --check
npm ci --prefix web
npm run build --prefix web
REPLAY_TEST_ENGINE=podman REPLAY_CHROMIUM="$(command -v chromium)" uv run pytest -q
uv build
```

Pull the Python image first. Without the two environment variables pytest skips the container and browser suites. CI enables both with Docker and Chrome. All archive fixtures are synthetic. The endpoint integration test uses loopback HTTP. No paid provider or live user profiles are needed.

With Claude Code, Codex and T3 Code already installed, exercise plugin installation and discovery in disposable profiles.

```sh
REPLAY_TEST_HOSTS=1 uv run --locked pytest -q tests/test_replay_hosts.py tests/test_replay_t3_host.py
```

Tested with Claude Code 2.1.346, Codex 0.177.3 and T3 Code 0.1.18-nightly.20261222. The Claude check requires a connected plugin server. The Codex check creates an ephemeral app-server thread and calls `failure_stats` against a synthetic index without starting a model turn. The T3 check starts a separate `t3 serve` with its own data directory and the [shipped settings](../plugins/t3-code/mcp-settings.snippet.json), then runs a real Claude Code thread against a scripted loopback model. The thread must see all six tools and return `failure_stats` from the synthetic index. These optional host checks use a fresh home without inherited credentials. CI runs the shared stdio contract tests, not these host checks.
