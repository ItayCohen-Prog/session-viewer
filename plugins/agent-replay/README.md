# Agent Replay

Search the local index of your agent sessions, inspect recurring failure signals, find the instructions that cause them and review graded trials from a coding session. The plugin launches `agent-replay mcp` on your PATH. Install the CLI first with `uv tool install .` from the repository root.

After adding the local marketplace, install with either command. The marketplace keeps the product's former name, `session-viewer`, so existing installs keep updating.

```sh
claude plugin install agent-replay@session-viewer
codex plugin add agent-replay@session-viewer
```

Try asking “Which signals recur across my recent Codex sessions? Cite two examples.” Or ask “Which of my instructions cause bad behavior?” The server returns labeled metadata, instruction fixes and run metrics. Your agent provider may receive those results. It has no tool for reading complete transcripts or executing commands from them.

See the [installation guide](../README.md) for marketplace setup, T3 Code and optional offline execution.
