# HTTP API

The web server (`agent-replay serve`, default `http://127.0.0.1:8765`) serves the UI from
`web/dist` and this JSON API. It only reads the index; the collector is the only writer.
Times are Unix seconds (float). Session and message ids are opaque strings; URL-encode them.

## Message kinds

| kind | meaning |
|---|---|
| `user` | written by the human (typed, voice, slash command, answer to a question) |
| `agent` | agent ↔ agent or program → agent. `direction` is `out` (this session sent it to another agent: a sub-agent prompt, `delegate_task`, `codex exec`, `t3_thread_send`), `in` (a prompt or message received from another agent or program: the task prompt at the top of a sub-agent, scheduled prompts, steering from another thread) or `reply` (a result returned to this session by an agent it delegated to: sub-agent hand-backs, task-completion notifications) |
| `thinking` | model reasoning |
| `output` | visible model text. `final: true` marks the turn's answer: the source's own label where it has one (Codex `phase`), else the last output of the turn. `tool: "commentary"` marks progress commentary. |
| `tool_call` / `tool_result` | tool invocations and their results |
| `context` | text injected by the harness (system reminders, AGENTS.md / CLAUDE.md, environment, compaction summaries) |
| `event` | errors, interruptions, compaction markers, plans |

`author_kind` is `human | model | program | tool | system`; `author` is a model id (e.g.
`claude-opus-5-5`, `gpt-6.1-sol`, `grok-4.7`), `human`, or a program name.
`provider` is the model vendor: `anthropic | openai | xai | google | cursor | …`.

## Endpoints

### `GET /api/status`
```json
{"archive_dir": "...", "db_path": "...", "collector": {"state": "idle", "updated_at": 0, "...": "..."},
 "totals": {"sessions": 0, "visible_sessions": 0, "messages": 0, "segments": 0, "embedded": 0, "archive_files": 0, "archive_bytes": 0},
 "sources": [{"id": "claude-code", "label": "Claude Code", "sessions": 0, "files": 0, "bytes": 0, "last_sync": 0}],
 "embedding": {"backend": "local", "model": "harrier-oss-v1-0.6b"},
 "map": {"built_at": 0, "sessions": 0, "topics": 0, "levels": 0}}
```
`totals.messages` counts the messages of visible sessions, without history copied from a parent.

### `GET /api/facets`
Counts over visible sessions/messages, for filter menus. `models` counts sessions by their
main model; `message_models` counts messages per model. Sessions with no known provider are
grouped under `unknown`.
```json
{"sources": [{"id": "codex", "label": "Codex", "count": 0}],
 "providers": [{"id": "anthropic", "label": "Anthropic", "count": 0}],
 "models": [{"id": "claude-opus-5-5", "provider": "anthropic", "count": 0}],
 "harnesses": [{"id": "Claude Code CLI", "count": 0}],
 "projects": [{"id": "/home/user/Work/x", "label": "x", "count": 0}],
 "kinds": [{"id": "user", "label": "User", "count": 0}]}
```

### `GET /api/tree?by=project|source|provider|model|date&hidden=0`
Top level of the browser tree. `date` groups by month (`2026-10`).
```json
{"by": "project", "groups": [{"key": "/home/user/Work/x", "label": "x", "count": 12, "latest": 0}]}
```

### `GET /api/sessions`
Query: `by` + `key` (a tree group), `q` (title/full-text filter), `source`, `provider`,
`model`, `project`, `kind` (sessions containing that kind), `parent` (children of a session),
`roots=1` (only sessions without a visible parent), `hidden=1` (include mirrors),
`sort=updated|started|messages`, `limit` (default 100), `offset`. `q` matches titles, projects and
ids, and also any session whose messages contain the words (full-text index). `provider=unknown`
and `model=unknown` select sessions with no recorded provider or model, as counted in facets.
```json
{"total": 0, "items": [SessionSummary]}
```
`SessionSummary`:
```json
{"id": "claude:…", "source": "claude-code", "harness": "Claude Code CLI", "provider": "anthropic",
 "model": "claude-opus-5-5", "models": ["…"], "providers": ["…"], "title": "…", "project": "/path",
 "project_key": "repo:wakeword", "project_label": "wakeword",
 "git_branch": "main", "started_at": 0, "updated_at": 0, "parent_id": null, "root_id": "…",
 "relation": "subagent|delegated|fork|reviewer|null", "origin": "human|model|program",
 "n_messages": 0, "counts": {"user": 0, "output": 0}, "n_children": 0, "hidden": false}
```

### `GET /api/sessions/{id}`
```json
{"session": SessionSummary + {"extra": {}, "archive_path": "…"},
 "parent": SessionSummary|null, "ancestors": [SessionSummary], "children": [SessionSummary],
 "mirrors": [SessionSummary], "mirror_of": SessionSummary|null,
 "links": [{"src": "…", "dst": "…", "kind": "…"}]}
```

### `GET /api/sessions/{id}/messages`
Query: `kinds=user,agent,…` (default all), `inherited=1` (include history copied from a
parent session), `offset`, `limit` (default 200, max 2000), `around=<message id>` or
`around_seq=<seq>` (return the page, aligned to `limit`, that contains that message or the
first message at or after that sequence number).
```json
{"total": 0, "offset": 0, "items": [Message]}
```
`Message`:
```json
{"id": 123, "uid": "…", "session_id": "…", "seq": 0, "ts": 0, "kind": "output", "final": true,
 "direction": null, "author_kind": "model", "author": "claude-opus-5-5", "recipient": null,
 "provider": "anthropic", "model": "claude-opus-5-5", "tool": null, "link_session": null,
 "text": "…", "text_len": 0, "truncated": false, "inherited": false}
```

### `GET /api/messages/{id}/full`
The complete text when `truncated` is true: `{"text": "…", "complete": true}`. The text is re-read
from the archived record; `complete` is false when only part of it could be recovered.

### `GET /api/messages`
Global feed for "messages by model / provider". Query: `kind`, `provider`, `model`, `source`,
`author_kind`, `q` (full text), `before` + `before_id` (cursor: pass back `next_before` and
`next_before_id`), `limit` (default 100). For agent messages `model` is the sending model.
Feed items carry at most 4,000 characters of text (`truncated: true` beyond that; `text_len` is
the full length, and `/api/messages/{id}/full` returns the rest).
```json
{"items": [Message + {"session_title": "…", "session_source": "…"}], "next_before": 0, "next_before_id": 0}
```

### `GET /api/search?q=…&mode=semantic|text&limit=50`
```json
{"mode": "semantic", "items": [{"session_id": "…", "session_title": "…", "segment_id": 1,
  "segment_idx": 0, "first_seq": 0, "message_id": null, "score": 0.83, "snippet": "…",
  "label": "…", "ts": 0, "kind": "session|turn", "model": "…", "provider": "…", "x": 0, "y": 0}]}
```
Semantic hits are turns (`segment_idx` ≥ 0, open the reader at `first_seq`) or whole sessions
(`segment_idx` = -1). Text hits carry `message_id` and a `snippet` with `[matched]` words.
```json
```

### `GET /api/map`
The semantic map. `x`/`y` are in an arbitrary square world space (roughly 0..1000).
```json
{"built_at": 0, "bounds": [0, 0, 1000, 1000], "levels": 4,
 "sessions": [{"id": "…", "x": 0, "y": 0, "title": "…", "source": "…", "provider": "…",
   "model": "…", "harness": "…", "project": "…", "started_at": 0, "updated_at": 0,
   "n_messages": 0, "parent_id": null, "relation": null, "topic_path": [1, 7, 31]}],
 "topics": [{"id": 1, "level": 0, "parent_id": null, "label": "…", "keywords": ["…"],
   "x": 0, "y": 0, "radius": 0, "size": 0}],
 "edges": [{"src": "…", "dst": "…", "kind": "subagent|delegated|similar"}]}
```
Level 0 topics are the broadest. Sessions are the dots; each one belongs to one topic per level.
A topic with `same_as_parent: true` has exactly its parent's sessions (the cluster does not
split at that level); it has no label of its own. Edge kinds: `subagent`, `delegated`, `fork`,
`reviewer` (parent → child session) and `similar` (mutual nearest neighbours, with `weight`).

### `GET /api/map/segments?session_id=…`
Turns inside sessions, positioned around their session's dot (omit `session_id` for all).
```json
{"segments": [{"id": 1, "session_id": "…", "idx": 0, "x": 0, "y": 0, "label": "…", "ts": 0,
   "subtopic": 0, "first_seq": 0, "last_seq": 0}],
 "subtopics": [{"session_id": "…", "idx": 0, "label": "…", "x": 0, "y": 0, "size": 0}]}
```

## Replay

These GET routes use the same host policy and configured index as the rest of the web server. They never launch an agent, execute a check or modify a config file.

| Route | Response |
| --- | --- |
| `/api/replay/report?source=codex&category=test_failure&recent=500&limit=20&offset=0` | `sessions_scanned`, `sessions_with_failures`, `by_category` (distinct sessions), `hit_counts`, `sources`, ranked `signals` with descriptions, the `models` in scope and why, `matching` and paged `sessions` with up to 12 hits each |
| `/api/replay/hits?session_id=codex%3Afixture-tests&category=test_failure&offset=12&limit=12` | Paged `hits`, filtered `hit_count` and `offset` within one visible session. Omit the category for all signals. `model` and `all_models` set the scope as in the report. The maximum page size is 50. |
| `/api/replay/draft?session_id=codex%3Afixture-tests&seq=2` | A [version 1 draft](REPLAY.md#task-contract) with a masked prompt, no checks or starting files and a no-store cache directive. The editor can receive requests over the task limit for shortening before download |
| `/api/replay/fixes?limit=50` | Saved `fixes` with root cause, edits, `diff`, `status` (`open`, `applied`, `changed` or `file not found`), evidence references, the latest paired `result` and `replaces`, the `id` and `title` of earlier wordings of the same fix. Not cached. |
| `/api/replay/runs?limit=25` | `runs` in reverse start order, without individual trials or task hashes |
| `/api/replay/runs/{run_id}` | One complete structured run, including per-trial outcomes and hashes |

The report applies exact optional `source` and `project` filters before the recent window (1–2,000 sessions). Repeat `model` to choose models or set `all_models=true`. The default is the most used and the newest model of each family. The category narrows the returned evidence while preserving overview totals. Page size is 1–50. Run list size is 1–100. Missing indexes return 503 for archive queries. Unknown or hidden sessions and unknown runs return 404. Invalid ranges and turns return 422. Treat titles, excerpts, prompts and project paths as private.
