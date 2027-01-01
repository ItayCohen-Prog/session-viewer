# Agent Replay design decisions

## Name the product after the replay

This project started as Session Viewer, an archive with a reader, and Agent Replay was a
feature inside it. Replay is now the reason to install it, and the archive, search and
map feed it, so the product takes its name. One CLI, `agent-replay`, has every command.
The code that collects and serves the archive is `agent_replay.sessions`.

Names that other programs or stored data depend on did not change: the data, config and
state directories, the `SESSION_VIEWER_*` variables, the systemd units and the plugin
marketplace, all named `session-viewer`. Renaming them would mean moving an archive of
many gigabytes, or leave an old timer running beside a new one. The `session-viewer`
command and the `session_viewer` package remain as aliases. There `run` still collects,
because installed units call it. In `agent-replay`, `run` already scored tasks, so the
same work is called `collect`.

## Build on the archive

[Cursor's scaffold](https://github.com/ItayCohen-Prog/agent-replay/tree/cursor/agent-replay-scaffold-1c33)
already understands the archive's normalized message kinds, inherited history
and hidden mirrors. We fast-forwarded to that scaffold. A second
ingestion pipeline would have to keep up with every upstream parser. Use the
query-only SQLite reader, never touch collector state, and keep replay results
separate. Full-text search inherits the existing FTS exclusions. Treat excerpts,
titles and project names as private even after best-effort masking. Never enable
a provider based on the map's label settings.

## Count observations and evaluate outcomes separately

[MAST](https://arxiv.org/abs/2503.13657) used human annotation to classify
multi-agent failures. We cannot infer intent or root cause from a shell exit
status. Retain nine observable signal IDs, evidence and sequence numbers. Rank
categories by distinct affected sessions to prevent retry loops dominating the
report, and show raw hits separately. Compaction, an unfinished turn and a
failing test that later passed can all be benign. A user can inspect the turn in
the reader before promoting it. Evaluate the rules on labelled synthetic
positives and confounders. These checks say nothing about population precision.

## Curate the contract

[SWE-bench](https://arxiv.org/abs/2310.06770) pairs a problem with a concrete
codebase and executable checks. [OpenAI's later audit](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)
found both contamination and tests that reject valid solutions, even in a
reviewed benchmark. A transcript rarely records the exact starting tree. The
scaffold's final-answer substring grader could reward a confidently wrong
answer. Extract the prompt at the selected turn, require an explicit outcome
before execution, and keep expected answers and tests out of the solver input.
Use a versioned, self-contained UTF-8 file snapshot with optional Git provenance.
Explicitly selected committed blobs avoid shipping the user's dirty checkout,
credentials or unrelated files. Review the prompt, starting state and oracle.
Use a failing control and a known-good solution. Prefer behavioral tests where
several implementations would be valid. Reserve literal checks for literal
requirements. Model judges can handle subjective goals but add calibration,
privacy and reproducibility costs. Leave subjective drafts for human review.

## Run small, isolated trials

[Harbor](https://docs.harborframework.com/tasks/verifier) supports separate
verifier environments. [Inspect](https://inspect.aisi.org.uk/sandboxing.html)
distinguishes sandboxed work from provider calls and warns about shared kernels.
Use fresh OCI containers with no host mounts for local agents and executable
checks. Only bounded text crosses the boundary. Keep the image under operator
control, resolve it locally, disable [networking](https://docs.docker.com/engine/network/drivers/none/),
limit [resources](https://docs.docker.com/engine/containers/resource_constraints/)
and drop capabilities ([Podman run](https://docs.podman.io/en/stable/markdown/podman-run.1.html)).
Do not silently fall back to host execution. Bubblewrap needs a carefully built
[filesystem and security policy](https://github.com/containers/bubblewrap/blob/main/README.md)
and depends on host tools. A Git worktree alone shares host permissions.
For adversarial workloads use a disposable VM. These lightweight tasks target
reviewed regressions, not malicious benchmark submissions.

A single adapter contract lets an offline program, imported agent result or
explicit [chat completions endpoint](https://developers.openai.com/api/reference/cli/resources/chat/subresources/completions/methods/create)
solve the same task. This avoids mounting live Claude, Codex or Gemini profiles
inside a sandbox. Imported results have no measured inference time. A remote
request is opt-in, outside the container, and receives the reviewed problem and
files. No arbitrary archived commands, environment variables or grader text are
forwarded. No guessed price list. Record actual usage when supplied and keep
missing cost distinct from zero.

A completed solver response with invalid candidate JSON still consumes time and
tokens. Count it as a failed attempt, preserving provider metrics. A transport
failure has no candidate to grade. [HTTPX read timeouts](https://www.python-httpx.org/advanced/timeouts/)
limit inactivity between chunks and allow indefinitely slow headers. Even an
async deadline can stall while shutting down [resolver threads](https://docs.python.org/3/library/asyncio-eventloop.html#asyncio.loop.getaddrinfo).
Use a [time-limited child process](https://docs.python.org/3/library/subprocess.html#subprocess.run)
for the complete exchange. The extra startup time counts toward latency. Pass
credentials and the reviewed request through stdin, never command arguments.

## Grade the submitted module

[Python import resolution](https://docs.python.org/3/reference/import.html)
consults the module cache before the file search path. Appending a workspace to
that path can silently test the standard library instead of a submitted module.
Prepare the isolated verifier first, then drop cached names corresponding to
workspace modules and give the workspace priority. Reject ambiguous builtin,
frozen and conflicting namespace imports. Check the runtime search path before loading a submitted namespace. A [regular package wins over namespace portions](https://peps.python.org/pep-0420/#specification) even when that package has never been imported. Keep the adapter's own imports separate.

## Let local signals choose what a model reads

A model that reads every session would cost millions of tokens on a normal
archive, and most of it would be uneventful work. [Clio](https://arxiv.org/html/2412.13678v1)
puts a model on each conversation and reports about $49 per 100,000 short ones.
Coding sessions are far longer. Two studies of real coding sessions show a
cheaper way in. [How Coding Agents Fail Their Users](https://arxiv.org/abs/2605.29442)
covers 20,574 sessions and finds that misalignment shows in what the user says
next: 91% of cases needed an explicit correction. [SWE-chat](https://arxiv.org/abs/2604.20779)
finds pushback in 39% of turns, too many to send but easy to detect.

So the first two tiers are plain code. Tier one scores each turn for pushback,
repeated requests, interruptions, needless questions and rules the agent cites
as its reason. Tier two removes duplicates, matches incidents to the rules that
were loaded and groups similar ones with TF-IDF and agglomerative clustering. We
do not use embeddings: the index has them only for part of the text, and the rule
an agent cites is a stronger key than similarity. Only tier three calls a model,
on one short packet per group. [Docent](https://github.com/TransluceAI/docent)
and [FALAT](https://arxiv.org/abs/2606.00765) have a model read whole transcripts,
which suits a benchmark run, not years of history.

A rule counts as live when its own words are in a file today, not when the
recorded path exists. Codex [joins every `AGENTS.md`](https://developers.openai.com/codex/guides/agents-md)
from the repository root down to the working directory and labels the result with
the working directory. Sessions also come from worktrees and clones that are gone.
So Replay searches the folders above, the main checkout and every other path where
the same rule was loaded. A stale worktree does not keep a rule alive that the
main checkout has dropped. Groups left out are counted by reason in the output.

"No rule covers this" is a claim about whole files, while a packet shows at most
three rules per group. Sending the files with every batch would roughly double the cost
of a run. So only a proposed new rule is checked against them, in a call of its
own, and the answer must quote the existing rule. The same call shows the new rules
proposed earlier in the run, which is how repeats are merged. We first merged rules that
shared a third of their words, and lost a good one: two rules on one topic share words too. The stored answer depends on the
file's content, so an edit to the file asks again.

There is no default token cap. A cap hides misses. Instead we ordered the queue
so findings come early, and stop when they dry up. We measured this on one real
archive against six instruction problems found by hand.

| Setting | Groups read | Tokens | Problems found |
| --- | --- | --- | --- |
| Everything in scope, 5 runs | 168 | 138,000 to 141,000 | 6, 5, 6, 6 and 6 of 6 |
| Default, stop after 24 dry groups, 5 runs | 54 | 58,000 to 60,200 | 6 of 6 in every run |
| Default, with rules located by their words, 3 runs | 54 to 60 | 62,900 to 67,000 | 6 of 6 in every run |
| Default, with new rules checked against the files, 6 runs | 54 to 60 | 64,300 to 71,900 | 6, 5, 6, 6, 6 and 6 of 6 |
| Default, without groups no edit can help, 8 runs | 54 to 60 | 66,600 to 81,500 | 6 of 6 in seven runs, 5 in one |

Every find came in the first 36 groups, so stopping early loses nothing here and
reads about a third. Three changes made the difference between missing issues and finding
them: groups that cite a live rule go first, batches hold six groups, and the
model owes a verdict for every one. We rejected larger batches because the same
model then skipped clear cases. Smaller models found most issues but proposed
more noise or found some late, so the default is the user's most used Claude
model. To check what the filter throws away, we read 160 random unflagged replies
from 2,799 and found no new problem, so with 95% confidence fewer than about 2%
of unflagged replies hide one. The archive and hand labels belong to one person, so expect
other numbers elsewhere.

A user can still set a limit, as a share of the weekly plan. We read the plan's
own usage figure from the client's reply to each batch and stop 1% early, because the
figure moves in steps of 1%. The limit is therefore approximate for small runs.

## Judge the models people use now

Old failures of retired models fill a long archive. For each family, keep the
most used recent model and the newest. The first is where fixes pay off today.
The second is where the user is heading. Weight messages with a 30-day half-life,
so a favorite from last spring fades. Merge dated snapshots, effort suffixes and
the spellings of different clients, such as `claude-4.6-opus` and `claude-opus-4-6`. Read `20b` and `32k` as
sizes, not versions. When a session switches models, judge each turn by the model that answered it.
Router labels such as "auto" name no model and are skipped. Report the choice and
what was left out, because a silent filter looks like missing data.

## Change the cause, then prove it

The first version printed a canned rule for each signal, such as advice to rerun
tests after a failure. It never read the instructions the agent had. We removed
it. In the real archive, the problems came from rules that already existed and
covered too much: an approval gate that also blocked work the user had just asked
for, or a research duty that applied to picking a color. More advice cannot fix
that. The [survey of agent failures](https://arxiv.org/abs/2612.05702) makes the
same point: the visible failure is often not the cause.

A fix is therefore an exact edit to the text that caused the behavior. Plain code
rejects a proposal that keeps the causal text and appends to it, that nobody can
check, or that does not match the current file. This follows
[GEPA](https://arxiv.org/abs/2507.19457), which reflects on traces and accepts a
change only when it improves results. Broad studies disagree about instruction
files: [one](https://arxiv.org/abs/2601.20404) reports lower median runtime with
AGENTS.md, [another](https://arxiv.org/abs/2602.11988) higher cost and often worse
success. That is a reason to test each edit, not to trust any.

Run the same task with and without the edit, alternate the order, and report every
task by itself, including tasks that did not reproduce the problem. Add guard
tasks for behavior that must survive, since deleting every gate would also "fix"
an approval problem. Judge actions instead of wording where possible. Our first check searched
the whole tool input, so an agent that wrote "npm test" into a file passed a check
for running it. Our second split lines with regular expressions, and backticks in a
commit message still counted. Checks now read the line with the
[tree-sitter Bash grammar](https://github.com/tree-sitter/tree-sitter-bash) and match
each command from its first word. We rejected bashlex, whose GPL license does not fit this
project. As in [Anthropic's guidance](https://www.anthropic.com/research/demystifying-evals-for-ai-agents),
keep trial outcomes separate from harness failures. In Python checks, attribute
exceptions in workspace code to the candidate. A syntax error in the verifier is a
grader error. Never edit the user's files.

## Replay with the real client

Instruction problems depend on how a client loads files, skills and tools, so a
bare chat request cannot reproduce them. Run Claude Code itself in Bubblewrap with
an empty home, the task's instruction files and a small Git repository. Bubblewrap
is already a dependency of Claude Code's own sandbox on Linux. The user's home is
not mounted. The client receives the current access token without the refresh
token, so a leak ends within hours and the copy cannot sign the user out. A trial
does not start when that token is about to expire. A configured API key travels
in the environment, which only the same user can read, and never in the process list. The client needs the internet
but nothing on this machine, where the web server offers the whole archive without
a login. Claude Code skips Codex's personal rules, Gemini's rules and an `AGENTS.md`
beside a `CLAUDE.md`. We measured this with 17 file layouts. The runner imports such files when a task includes
them. Otherwise a fix to them would change nothing and look useless. [pasta](https://passt.top/passt/about/), which rootless Podman already
uses, gives each trial its own network stack with no route to the host's loopback.
An agent can still send data out, so this runner is for tasks the operator
reviewed. Fake commands on the path stand in for servers. Other
clients can join through the adapter contract. We started with Claude Code because
it reports tool calls, tokens and plan usage in one stream.

## One protocol, host-specific packaging

Use the [Python SDK](https://py.sdk.modelcontextprotocol.io/) for stdio and schema
validation. [MCP's trust model](https://modelcontextprotocol.io/specification/2026-07-28)
requires control over data access and execution. Default to bounded archive
queries and run inspection. Omit titles from MCP responses even when searchable.
The collector can derive a title verbatim from a user turn, and credential masking
cannot remove arbitrary personal details. Keep evidence in the local reader. Allow execution only with a local operator-selected
suite and solver. Keep HTTP read-only. Package [Claude Code](https://code.claude.com/docs/en/plugins/install)
and [Codex](https://developers.openai.com/plugins/build/plugins) marketplaces.
[T3 Code supports agent tools over MCP](https://github.com/pingdotgg/t3code/blob/main/docs/user/tools.md).
The [native plugin proposal](https://github.com/pingdotgg/t3code/discussions/31472)
is a separate build. Ship the supported stdio integration instead of a
non-loadable manifest. Comparing the settings example with the launch descriptor
cannot show that T3 loads it. The acceptance check boots a disposable T3 server
with that file and calls a tool from a thread. Only the model is scripted, so it
needs no account and cannot touch the live T3 profile.
