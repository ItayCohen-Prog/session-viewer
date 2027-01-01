"""Short titles for sessions that only have their first prompt as a title.

Claude writes an ``ai-title`` and Codex/T3 keep thread names, but `claude -p` workers,
voice conversations and some others start with boilerplate ("## Your role contract…").
For those, a small model reads the session digest and writes a 3-8 word title.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import orjson

from .config import Config
from .labeler import redact

log = logging.getLogger(__name__)

WEAK_TITLE = (
    "(coalesce(json_extract({p}extra, '$._title_rank'), 0) < 2 "
    "OR ({p}title NOT LIKE '% %' AND coalesce(json_extract({p}extra, '$._title_rank'), 0) < 3))"
)
EFFECTIVE_TITLE = (
    f"CASE WHEN {WEAK_TITLE.format(p='s.')} AND s.gen_title IS NOT NULL THEN s.gen_title ELSE s.title END"
)
EFFECTIVE_TITLE_BARE = (
    f"CASE WHEN {WEAK_TITLE.format(p='')} AND gen_title IS NOT NULL THEN gen_title ELSE title END"
)


def _ask(client: httpx.Client, key: str, model: str, batch: list[tuple[str, str]]) -> dict:
    lines = [f"{i}: {redact(text)[:900]}" for i, (_, text) in enumerate(batch)]
    prompt = (
        "Each numbered item is the start of a conversation between a developer and AI agents (prompts, "
        "sometimes the final answer). Write a title of 3 to 8 words for each that says what the "
        "conversation is about (the project and the task), like a good email subject. Ignore boilerplate "
        "such as role contracts, checklists or system instructions and name the actual task. Same "
        "language as the conversation. No quotes, no trailing punctuation.\n"
        'Return only JSON mapping item number to title, e.g. {"0": "Fix Hebrew captions in TikTok edit"}.\n\n'
        + "\n\n".join(lines)
    )
    body = {"model": model, "reasoning": {"effort": "low"}, "text": {"format": {"type": "json_object"}},
            "input": [{"role": "user", "content": prompt}]}
    for attempt in range(4):
        try:
            r = client.post("https://api.openai.com/v1/responses", json=body,
                            headers={"Authorization": f"Bearer {key}"})
            if r.status_code == 200:
                d = r.json()
                text = "".join(c.get("text", "") for o in d.get("output", []) if o.get("type") == "message"
                               for c in o.get("content", []))
                parsed = orjson.loads(text)
                return parsed if isinstance(parsed, dict) else {}
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 ** attempt)
                continue
            log.warning("title request failed %s: %s", r.status_code, r.text[:200])
            return {}
        except (httpx.HTTPError, orjson.JSONDecodeError) as exc:
            log.warning("title request error: %s", exc)
            time.sleep(2 ** attempt)
    return {}


def generate_titles(conn: sqlite3.Connection, cfg: Config, limit: int = 400) -> int:
    if cfg.labels.backend != "openai":
        return 0
    key = cfg.openai_key()
    if not key:
        return 0
    weak = WEAK_TITLE.format(p="s.")
    rows = conn.execute(
        f"""SELECT s.id, g.text FROM sessions s JOIN segments g ON g.session_id = s.id AND g.idx = -1
            WHERE s.hidden = 0 AND s.n_messages > 0 AND s.gen_title IS NULL AND {weak}
            ORDER BY s.updated_at DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    if not rows:
        return 0
    items = [(r[0], r[1] or "") for r in rows]
    batches = [items[i:i + 30] for i in range(0, len(items), 30)]
    with httpx.Client(timeout=120) as client, ThreadPoolExecutor(max_workers=4) as pool:
        answers = list(pool.map(lambda b: _ask(client, key, cfg.labels.openai_model, b), batches))
    done = 0
    conn.execute("BEGIN IMMEDIATE")
    try:
        for batch, ans in zip(batches, answers):
            for i, (sid, _) in enumerate(batch):
                title = " ".join(str(ans.get(str(i)) or "").split()).strip().strip('"')[:120]
                if title:
                    conn.execute("UPDATE sessions SET gen_title=? WHERE id=?", (title, sid))
                    done += 1
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    log.info("titled %d sessions", done)
    return done
