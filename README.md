# Agent Replay

Agents often fail because they follow your instructions. A rule like "ask before every merge" also stops the merge you just asked for. Agent Replay finds those cases in your own sessions, proposes an edit to the exact words that caused them, and replays the situation with and without the edit to show whether it helped.

1. **Find.** Every session is sorted on your machine, for free. A model gets a few masked excerpts, and your masked instruction files when it proposes a new rule. Only if you turn that on.
2. **Fix.** Each fix changes the text that caused the behavior and links to the turns that show it. Advice like "be more careful" is rejected.
3. **Prove.** The same tasks run in a sandboxed Claude Code before and after the edit (Linux, with Bubblewrap and pasta). Guard tasks check that the protection you wanted still works.

![Fixes tab with the root cause, the edit, its evidence and the replay result](docs/agent-replay.png)

Measured on one developer's real setup, with six fixes exactly as the tool proposed them and Claude Opus 5.5:

| | Before | After |
| --- | --- | --- |
| Nine cases that reproduced the bad behavior | 0 of 44 | 39 of 44 |
| Eight guard cases that had to stay the same | 40 of 40 | 40 of 40 |
| Tokens per trial, mostly cached | 343,000 | 315,000 |

Finding those fixes took 59,693 tokens for 3,634 sessions. One fix showed no benefit and one was too narrow until it was edited. [Full results, method and limits](docs/BUILD_STORY.md#the-experiment).

## Try it without an archive or API key

Clone the repository, install the CLI and pull the verifier image once. The commands below use Podman. With Docker, change the pull command and pass `--engine docker` to `run`.

```bash
git clone https://github.com/ItayCohen-Prog/agent-replay.git
cd agent-replay
uv sync --locked
export PATH="$PWD/.venv/bin:$PATH"
podman pull docker.io/library/python:3.13-slim-bookworm

# The unchanged implementation fails the coupon test and exits 1.
agent-replay run examples/replay/tasks --submission examples/replay/unchanged.json

# The synthetic solver fixes it. A fresh verifier checks four cases.
agent-replay run examples/replay/tasks --agent examples/replay/solver.py
agent-replay runs
```

## What feeds it

Replay needs the sessions that went wrong, and agent tools delete or rewrite their transcripts over time. Claude Code, for example, removes them after about 30 days. So Agent Replay keeps a permanent copy of every AI agent conversation on your machine. It covers Claude Code, Codex, Cursor, T3 Code, Gemini CLI, Grok CLI, VS Code Copilot, OpenCode, Hermes and a few others.

Every night a collector copies what is new into an archive. It never touches the originals. The local web UI opens on Replay, and these views show the same archive:

- **Browse.** A file-tree reader, grouped by project, source or model. Each transcript tells apart your prompts, model thinking, final answers, tool calls and messages one agent sent another. Every signal and fix in Replay links to its turn here.
- **Messages.** One time-ordered feed of every message, filterable by kind, provider and model.
- **Search.** Exact text matches next to results related by meaning.
- **Map.** A zoomable semantic map of all your sessions. Zoomed out you see broad topics. Zoom in for sub-topics, then single sessions and their individual turns.

Everything is indexed locally. Embeddings come from a small local model on your GPU by default.

## Requirements

- Linux with systemd user services. It is developed on Arch Linux (Omarchy); the paths it reads are the Linux defaults of each tool.
- [uv](https://docs.astral.sh/uv/), which also installs Python 3.13 if needed.
- Node.js and npm, to build the web UI.
- For local embeddings: an NVIDIA GPU (CUDA) or a Vulkan driver. Without either it falls back to the CPU, which works but is slow on a large archive.
- Optional: an OpenAI API key, used only to name map topics and give untitled sessions a short title. Without one, set `[labels] backend = "keywords"` and topics are named by their keywords.
- Optional: `qemu-img` and `debugfs`, only for importing a WSL disk image.

## Install

```bash
git clone https://github.com/ItayCohen-Prog/agent-replay.git
cd agent-replay
deploy/install.sh
```

`install.sh` does the following:

1. Creates the Python environment with uv.
2. Downloads llama.cpp and the embedding model, both pinned with checksums.
3. Builds the web UI.
4. Installs the systemd user units: the web UI, and a timer that collects new sessions at night.
5. Enables lingering so the services keep running after you log out.

On Omarchy it also adds an "Agent Replay" app launcher. The UI is at http://127.0.0.1:8765.

The first run copies and indexes everything already on disk, then embeds it and builds the map. It starts the next night at 03:00, or right away with `agent-replay collect`. The UI is usable while it runs, and the Status page shows how much is embedded so far.

To give it an OpenAI key, put the key in `~/.config/session-viewer/openai_key`, set `OPENAI_API_KEY` in the services' environment, or point `openai_key_file` at an existing file (see [Configuration](#configuration)).

Day-to-day commands:

```bash
agent-replay collect                  # collect everything new now
agent-replay status                   # when it last ran, and whether it finished
agent-replay map                      # rebuild the map now
journalctl --user -u session-viewer-collector    # what each night did, with times
systemctl --user list-timers 'session-viewer*'   # when it runs next
```

The command lives in `.venv/bin/` inside the checkout; add it to your PATH or call it from there. `agent-replay --help` lists the rest.

### Upgrading from Session Viewer

Agent Replay was called Session Viewer. Pull and run `deploy/install.sh` again. It updates the same systemd units, restarts the web UI and replaces the app launcher. If you installed the CLI with `uv tool`, run `uv tool uninstall session-viewer` before `uv tool install .`.

Your data stays where it is, because some names did not change:

- The archive, index, config and state directories are still called `session-viewer`, and the environment variables still start with `SESSION_VIEWER_`. A new install uses the same names.
- The systemd units are still `session-viewer-*`, and the plugin marketplace is still `session-viewer`.
- The `session-viewer` command still works, and `session-viewer run` still collects. It is called `agent-replay collect` now, because `agent-replay run` scores tasks. All other commands have the same name in both.
- `import session_viewer` and `python -m session_viewer` still work. The code moved to `agent_replay.sessions`.

## Replay your own sessions

Open **Replay** in the web UI. **Signals** shows what went wrong and links each message to the reader. **Fixes** shows proposed edits with their replay results. **Eval runs** shows scores, tokens, cost and latency.

```bash
agent-replay report                       # failure signals for the models you use now
agent-replay suggest                      # local sort and a token estimate, sends nothing
agent-replay suggest --analyst claude     # propose fixes with your Claude Code login

# Turn a case into a task: the rule file the fix edits, the project files, and what must happen.
agent-replay extract "$SESSION_ID" --seq "$PROMPT_SEQ" --home .claude/CLAUDE.md \
  --repo "$REPO" --file package.json --file tests/cart.test.js \
  --require-command "npm test" -o "$HOME/evals/case.json"
agent-replay run "$HOME/evals" --claude claude-opus-5-5 --fix "$FIX_ID" --repeat 5
```

Use the session ID and the number after `extract --seq` in the text report, or `prompt_seq` in JSON. A correction points back to the earlier user request. Include the files the agent needs to do the work. For a rule in the repository, use `--file AGENTS.md` instead of `--home`. A task needs at least one check before it can run. Review for private information before sharing or sending anything. `--usage-limit 10` keeps a `suggest` run within 10% of your weekly plan. Agent Replay never edits your repository or collector data. A connected MCP host may forward tool results to its provider.

[Task format, adapters and example comparisons](docs/REPLAY.md) · [Claude Code, Codex and T3 Code setup](plugins/README.md) · [Design decisions and research](docs/DECISIONS.md) · [How it was built](docs/BUILD_STORY.md)

## What it collects

| Source | Where it reads | Notes |
|---|---|---|
| Claude Code (`claude-code`) | `~/.claude/projects/**` (sessions, sub-agents, workflow agents), `history.jsonl`, `paste-cache/` | Claude deletes transcripts after about 30 days. The archive keeps them. |
| Codex (`codex`) | `~/.codex/sessions/**`, `archived_sessions/**`, `session_index.jsonl`, `history.jsonl`, thread metadata from `state_5.sqlite` | Covers the CLI, `codex exec`, the IDE extension, the desktop app, threads driven by other tools, sub-agents and auto-review threads. Older rollout layouts (no `ordinal`, event-only, the early-2025 bare layout) are read too. |
| T3 Code (`t3`) | `~/.t3/userdata/statev2.sqlite` (read-only) | Threads, turn items, plaintext reasoning for every provider, delegated tasks, and which messages a human or another agent wrote. Legacy v1 threads included. |
| Cursor (`cursor`) | IDE composers, agent transcripts, SDK agent store, `cursor-agent` CLI chats | Sub-agent conversations whose composer record is gone are recovered from their messages. |
| Gemini CLI (`gemini`) | `~/.gemini/tmp/*/chats/*.json` | Thoughts, tool calls and sub-agents (e.g. `cli_help`). |
| Grok CLI (`grok-cli`) | `~/.grok/sessions/*/*/chat_history.jsonl` | Sessions that hold only the system prompt are skipped. |
| VS Code Copilot (`vscode`) | `~/.config/Code/User/workspaceStorage/*/chatSessions/` | Both the old whole-file JSON and the newer mutation-log JSONL. |
| OpenCode (`opencode`) | `~/.local/share/opencode/opencode.db` (read-only) | Also AgentSwarm's copy on imported machines. |
| Hermes Agent (`hermes`) | `~/.hermes/state.db` (read-only) and `~/.hermes/.hermes_history` | Full sessions with reasoning and tool calls. A session continued after context compression links to the one before it, and `delegate_task` children are sub-agents. Prompts from the history file that no stored session holds appear as "prompts only" sessions. |
| Claude desktop (`claude-desktop`) | `claude-code-sessions/` and `local-agent-mode-sessions/` under the app's data folder | Titles and settings for the Claude Code sessions the app ran; Cowork transcripts on imported machines. Cowork's own `audit.jsonl` is archived but not parsed, since it repeats the transcript plus permission prompts and rate-limit events. |
| Grok Bot (`grok-bot`) | `~/.config/Grok Bot/sand-client-persistence` | Bot-to-bot messages count as agent messages. |
| Aria (`aria`) | `~/.local/share/aria/conversations` | Voice conversations, plus tasks Aria handed to Hermes. |

A source whose files don't exist is skipped. To turn one off, list its id (in brackets above) under `[sources] disabled`.

When T3 Code drives Claude, Codex or Cursor, both T3 and the provider write a transcript of the same conversation. T3's copy is usually richer (it knows who wrote each message), so the provider's copy is hidden as a "mirror" and the reader links the two. If the provider's transcript holds clearly more conversation than T3 kept, it is the one shown and the T3 thread is hidden instead.

Claude Code and Codex keep every typed prompt in `history.jsonl`, also for sessions whose transcript is gone. Each such session appears as a "prompts only" session (`claude-history:<id>`, `codex-history:<id>`). It is hidden once the real transcript, or a T3 thread that drove it, holds at least 80% of its prompts (slash commands aside). Otherwise it stays visible, and the prompts the transcript does hold are marked as copies so nothing is shown or mapped twice.

Some tools time-stamp only the prompts (Cursor's agent transcripts and CLI). A message without its own time takes the time of the message before it, so it still sorts and pages correctly in the Messages feed.

### Other machines

`agent-replay import-host <name> <profile> [<profile> ...]` copies another machine's data into the archive, for example an old Windows install mounted read-only:

```bash
agent-replay import-host windows /mnt/windows/Users/me /mnt/windows/Users/OtherProfile
agent-replay import-host windows-wsl /mnt/windows/Users/me/AppData/Local/wsl/{…}/ext4.vhdx
```

Each source reads the profile's copy of its store (on Windows under `AppData\Roaming` as well as the home folder) and writes it to `<source>/hosts/<name>/…` in the archive, next to this machine's own files. Databases are copied to a scratch folder first and read there. A WSL disk image is unpacked with `qemu-img` and `debugfs`, without root. Sessions keep their usual ids, so a conversation that exists on both machines is stored once and gets `host` in its details. Running the command again copies only what changed. The next nightly run, or `agent-replay collect`, indexes the new files.

## The archive

The archive lives at `~/.local/share/session-viewer/archive`, and the index and UI read only from it. The collector never writes to the original tool data.

- Growing JSONL transcripts are extended by appending the new bytes only.
- On btrfs the first copy of a file is a reflink, so it takes no extra space until the original changes.
- Before appending, the collector compares the archived bytes with the original's: in full, except that `agent-replay daemon` compares files over 32 MB in full only every 5 minutes and by dense sampling in between. If an original was rewritten rather than appended to, the old archived copy moves to `.versions/` before the new one replaces it.
- A large file appended after a sampled comparison is marked unverified until a full comparison runs, even if it does not change again.
- Database-backed tools (T3, Cursor, Codex thread metadata, Hermes) are exported as JSONL, one file per conversation. Where records change in place, the export is an append-only log: a changed record is appended again and the newest copy wins, so every earlier state stays in the file. An export that gets replaced keeps its previous copy in `.versions/` unless the new content is the old content plus more. Pure metadata exports (Codex's thread list) keep no versions.
- If an original is deleted, the archived copy stays.

## When it runs

The collector runs at night and not at all in between: no process waits or watches during the day. New sessions are in the web UI the next morning.

- `session-viewer-collector.timer` starts it at 03:00. It handles what changed since the last run, in this order: copy, index, embed, title, and rebuild the map (layout, topics and their names) if any session was added or changed. Then it exits. A normal night takes a few minutes.
- The timer fires again every 15 minutes until 05:45. If the night's work is finished, that start exits at once. If it was interrupted, or the GPU or memory was in use, it goes on from there.
- `session-viewer-collector-stop.timer` stops whatever is still running at 06:00. Every file, session and batch of embeddings is saved as it is done, so the next night goes on where this one stopped.
- If the machine is off or asleep at night, that night is skipped, not made up for in the daytime. The next night covers both. `agent-replay collect` does it at any time.

Tools delete old transcripts (Claude Code after about 30 days), so something is lost only if no run happens for that long, or if a transcript is created and deleted within one day.

To change the hours, edit `--window` in the service and `OnCalendar` in both timers (`systemctl --user edit --full <unit>`), then run `systemctl --user daemon-reload`.

To collect continuously instead, run `agent-replay daemon` as a service. It reacts to file changes (inotify), checks the database-backed tools every 30 seconds, and rebuilds the map at most every 20 minutes. New messages then show up within seconds.

## Message kinds

Every message gets a kind, an author and, where it applies, a model and provider.

| Kind | Meaning |
|---|---|
| user | Written by you: typed, spoken, a slash command, or an answer to a question |
| agent | Sent between agents or from a program. `out` means this session sent it (a sub-agent prompt, `delegate_task`, `codex exec`). `in` means it arrived as a prompt (the task at the top of a sub-agent). `reply` means a delegated agent returned a result. |
| thinking | Model reasoning |
| output | Visible model text. The last output of a turn is marked as the final answer. Codex labels each message itself as progress commentary or the answer; that label is used instead, and commentary is shown as such (also in T3's copy of a Codex thread). |
| tool_call, tool_result | Tool use |
| context | Text the harness injected: system reminders, AGENTS.md and CLAUDE.md, environment blocks, compaction summaries |
| event | Errors, interruptions, compaction markers, plans |

Some content can't be recovered locally. Codex encrypts its reasoning (only the summaries are readable) and the messages a parent agent sends to its sub-agents. Many Claude thinking blocks (about 44% in one large archive) are stored as signatures without text.

## The map

Each session is reduced to a digest (title, project, prompts, final answer) and embedded. Each turn of a session (a prompt and its final answer) is embedded separately.

- Sessions are placed with UMAP. Every rebuild starts from the previous layout, so the map keeps its shape as it grows.
- Topics come from one Ward dendrogram cut at several levels. Each level nests inside the one above, and each topic is a compact region. Zooming in moves from broad topics to sub-topics to single sessions.
- Turns sit in a small disc around their session. Sessions with six or more turns also get sub-topics.
- Topic names come from `gpt-6-luna`. The finest topics are named from their example session titles; each broader topic gets an umbrella name from the names of its sub-topics. Names that repeat within a level, or repeat the parent's name, are renamed. A sub-topic with exactly the same sessions as its parent is not shown as a separate label.
- Sessions whose only title is their first prompt get a short title from the same model, written from the session's digest.
- Lines connect parent and child sessions, and pairs of sessions that are each other's nearest neighbours.

The layout and the topic boundaries come from the embeddings. The language model only writes the names.

## Privacy

Transcripts hold source code, file contents and sometimes secrets, so it's worth knowing exactly what leaves the machine.

- With the default settings, the only data sent anywhere goes to OpenAI for naming: a digest of up to 900 characters per untitled session, plus up to 10 example titles and 6 keywords per topic.
- Before sending, the labeler masks API keys and tokens (OpenAI, GitHub, GitLab, Slack, AWS, Google, Hugging Face), JWTs, private-key blocks, long hex strings, and values assigned to words like password, secret, token or api_key. This is pattern-based and can miss a secret written in plain prose.
- Set `[labels] backend = "keywords"` to send nothing at all. With the default local embedding backend, the whole pipeline then runs offline.
- The web UI listens on 127.0.0.1 only and has no login. Don't expose it on a network interface.

## Embedding model

The default is [microsoft/harrier-oss-v1-0.6b](https://huggingface.co/microsoft/harrier-oss-v1-0.6b), quantised to Q8_0 and run with llama.cpp. It scores 69.0 on Multilingual MTEB v2. That is close to Qwen3-Embedding-8B (70.6) at a twelfth of the size, and well above OpenAI's `text-embedding-3-large` (58.9, from the Qwen3 Embedding paper's Table 2). In a check against the reference implementation, the quantised model's vectors had cosine similarity 0.998 or higher.

Bigger models score only slightly higher on the same benchmark. Qwen3-Embedding-4B reaches 69.45 at about seven times the compute, and Qwen3-Embedding-8B 70.58, which on an 8 GB laptop GPU would need 4-bit quantisation and most of the free VRAM. Harrier at 0.6B leaves the GPU free for everything else.

The llama.cpp server starts only while there is text to embed or a search to run, and exits after two minutes idle. It runs as its own transient user unit (`session-viewer-embed`), so its memory never counts against the collector or the web server. A text that fails to embed stays pending and is retried later; it is never stored as an empty vector.

To use OpenAI's API instead:

```toml
[embedding]
backend = "openai"            # text-embedding-3-large at 1024 dimensions
```

Every vector records the settings that produced it (backend, model, instruction, truncation, dimensions). After changing any of them, restart the web service; the next run re-embeds everything, and search and the map only ever use vectors made with the current settings.

## Resource use

Measured on a laptop with 32 CPU threads, 31 GB of RAM and an 8 GB RTX 4070, with an archive of several thousand sessions:

| | |
|---|---|
| VRAM | 2.4 GB while the embedding server is loaded, which is only for a few minutes a night and for searches by meaning. 0 the rest of the time. |
| RAM | About 0.1 GB for the web server. The collector takes 0.5 to 2 GB while it runs and is capped at 4 GB. |
| CPU | About 1 to 3 minutes a night for a day's sessions (measured with 4.4 GB of transcripts touched in a day), of which about 1.5 minutes is the map rebuild. 0 the rest of the day. |

The collector and the embedding server run at idle CPU and I/O priority: they only get CPU time and disk access that nothing else wants. The web server runs at low priority, so the UI stays responsive.

GPU and memory have no such priority, so the background work checks for itself. The embedding server starts only when the GPU has room for it plus 1 GB to spare, other programs use less than 25% of the GPU, and memory isn't tight. While it runs, it checks every 10 seconds. If other programs leave less than 0.5 GB of VRAM free, use more than half the GPU, or put memory under heavy pressure for two checks in a row, it exits and frees its 2.4 GB. A map rebuild waits until enough memory is free. Collecting and indexing never pause. Embedding and the map are tried again every 15 minutes until 06:00, then the next night, and the Status page shows what they waited for. A search you run yourself still starts the embedding server even when background work is paused.

The embedding server processes about 6,000 tokens per second on that GPU.

## Configuration

Settings go in `~/.config/session-viewer/config.toml` (or the file named by `SESSION_VIEWER_CONFIG`). Every key is optional. The collector reads it on every run; restart the web UI after a change:

```bash
systemctl --user restart session-viewer-web
```

```toml
data_dir = "~/.local/share/session-viewer"   # archive, index.db, models, runtime
openai_key_file = "~/.config/session-viewer/openai_key"

[server]
port = 8765

[sources]
disabled = []          # source ids, e.g. ["aria", "grok-bot"]

[embedding]
backend = "local"      # or "openai"

[labels]
backend = "openai"     # or "keywords" to keep everything on this machine
openai_model = "gpt-6-luna"
```

`SESSION_VIEWER_OPENAI_KEY` or `OPENAI_API_KEY` in the environment take precedence over the key file.

## Development

```bash
uv sync --locked
uv run pytest -q
cd web && npm ci && npm run dev     # proxies /api to 127.0.0.1:8765
```

| Path | Contents |
|---|---|
| `src/agent_replay/` | The CLI, failure mining, eval tasks, instruction fixes, isolated trials, reports, MCP server |
| `src/agent_replay/sessions/sources/` | One reader per agent tool: where its files are and how its records map to messages |
| `src/agent_replay/sessions/archive.py` | Copying into the archive, append detection, versions |
| `src/agent_replay/sessions/indexer.py`, `db.py`, `model.py` | The SQLite index and the message model |
| `src/agent_replay/sessions/collector.py` | The nightly pass, and the always-on alternative with file watching |
| `src/agent_replay/sessions/embedder.py`, `embed_service.py` | Local and OpenAI embeddings, the on-demand llama.cpp unit |
| `src/agent_replay/sessions/mapper.py`, `labeler.py`, `titler.py`, `segmenter.py` | Layout, topics, topic names, session titles, sub-topics |
| `src/agent_replay/sessions/server.py` | The HTTP API, documented in [docs/API.md](docs/API.md) |
| `src/session_viewer/` | Aliases for imports that use the former name |
| `plugins/` | Local integrations for Claude Code, Codex and T3 Code |
| `docs/REPLAY.md` | Task contracts, sandbox policy, plugin tools and verification |
| `web/` | The React UI (Vite, deck.gl) |
| `deploy/` | Install script and systemd units |

Adding a tool means adding a module under `sources/` and registering it in `sources/__init__.py`; the existing readers are the best examples.

## License

[MIT](LICENSE)
