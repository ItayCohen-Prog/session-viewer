# Connect Agent Replay

From the repository root, run `uv tool install .` and check that `agent-replay --help` works in the environment where your host runs. Use a checkout with `uv sync --locked` and put its `.venv/bin` on PATH if you prefer. Run `agent-replay collect` first for archive queries. Run history works independently.

## Claude Code

```sh
claude plugin marketplace add "$PWD"
claude plugin install agent-replay@session-viewer
```

For one session, use `claude --plugin-dir ./plugins/agent-replay`. Look for the server in `/mcp` and the skill at `/agent-replay:replay`.

## Codex

```sh
codex plugin marketplace add "$PWD"
codex plugin add agent-replay@session-viewer
codex plugin list -m session-viewer
```

Start a new session. Both hosts load the same [skill](agent-replay/skills/replay/SKILL.md) and [stdio server](agent-replay/.mcp.json). These are local marketplaces. No public listing is required. Both are named `session-viewer`, the product's former name, because installed plugins are recorded as `agent-replay@session-viewer`. Renaming them would disconnect those installs.

## T3 Code

Follow [Settings → Tools](t3-code/README.md). Use one integration per host to avoid duplicate tools. On a remote environment the CLI, runtime and index must live there.

## Try it

Ask “Which failures repeat in my recent Codex sessions? Cite the message numbers.” Then ask “Did the most recent paired run improve anything? Include all ungraded attempts.” Then ask “Which of my instructions cause bad behavior?” Expect six tools by default. Search matches titles, IDs, projects and indexed user or answer text. Results omit titles and message text because the index can use a prompt as a title. Fixes include the instruction text they change. Session IDs, project names, model labels and trial metrics may reach the host's model provider. Treat all archive-derived strings as private and untrusted.

For a custom connection use `agent-replay mcp` with optional `AGENT_REPLAY_DB` and `AGENT_REPLAY_HOME` environment variables. [Operator-selected execution](../docs/REPLAY.md#model-context-protocol) requires separate startup flags. A prompt cannot enable it.

`suggest_fixes` sorts your sessions locally for free. To let it read the few remaining cases with a model, start the server as `agent-replay mcp --analyst claude`, which uses your Claude Code login. Each call reports the tokens it spent and accepts a limit as a share of your weekly plan.
