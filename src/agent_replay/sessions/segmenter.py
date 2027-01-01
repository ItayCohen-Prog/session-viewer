"""Split sessions into embeddable units.

* ``idx = -1``: a digest of the whole session (title, prompts, final answer). This is the
  session's position on the map.
* ``idx >= 0``: one unit per turn: the prompt that started it plus the turn's final
  answer. These are the "individual topics" inside a transcript.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading

from .projects import project_group

_TAG_BLOCK = re.compile(
    r"<(system-reminder|local-command-caveat|environment_context|INSTRUCTIONS|permissions instructions|"
    r"t3_code_orchestration_instructions|collaboration_mode)[^>]*>.*?</\1>",
    re.S,
)
_TAG = re.compile(r"</?[a-zA-Z_][\w:-]*(?:\s[^<>]*)?>")
_WS = re.compile(r"[ \t]+")
_BLANKS = re.compile(r"\n{3,}")
_TRIVIAL = re.compile(r"^(y(es)?|no|ok(ay)?|go( on| ahead)?|continue|proceed|do it|sure|thanks?|ty|k|yep|nope|approved?|"
                      r"looks good|lgtm|keep going|next|done|retry|again)[.!\s]*$", re.I)

# Inbound agent messages written by harness machinery rather than a real prompt.
_NON_PROMPT_AUTHORS = {"task-notification", "T3 Code"}

PROMPT_CHARS = 1500
ANSWER_CHARS = 2200
DIGEST_CHARS = 6000


def clean(text: str) -> str:
    text = _TAG_BLOCK.sub(" ", text or "")
    text = _TAG.sub(" ", text)
    text = _WS.sub(" ", text)
    text = _BLANKS.sub("\n\n", text)
    return text.strip()


def short_label(text: str, limit: int = 80) -> str:
    t = " ".join(clean(text).split())
    if not t:
        return ""
    m = re.match(r"(.{20,}?[.!?])(\s|$)", t)
    if m and len(m.group(1)) <= limit:
        return m.group(1)
    return t if len(t) <= limit else t[: limit - 1].rsplit(" ", 1)[0] + "…"


def is_prompt(row) -> bool:
    """Can this indexed turn supply the text of a request?"""
    if row["kind"] not in ("user", "agent") or not (row["text"] or "").strip():
        return False
    if row["kind"] == "user":
        return True
    if row["kind"] != "agent" or row["direction"] != "in" or row["author"] in _NON_PROMPT_AUTHORS:
        return False
    # Codex encrypts sub-agent task messages; an empty envelope is not a prompt.
    return not (row["text"] or "").rstrip().endswith("(message content is encrypted by Codex)")


def _hash(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8", "ignore"), digest_size=16).hexdigest()


def session_units(sess, rows) -> list[dict]:
    """Return segment dicts (idx, first_seq, last_seq, ts, label, text) for a session."""
    turns: list[dict] = []
    cur: dict | None = None
    for r in rows:
        if is_prompt(r):
            text = clean(r["text"])
            if cur is not None and (_TRIVIAL.match(text) or len(text) < 3):
                cur["followups"].append(text)
                cur["last_seq"] = r["seq"]
                continue
            cur = {"prompt": text, "prompt_kind": r["kind"], "first_seq": r["seq"], "last_seq": r["seq"],
                   "ts": r["ts"], "answers": [], "final": None, "followups": [], "out": []}
            turns.append(cur)
            continue
        # An unavailable request still starts a new turn. Do not replace
        # a previous answer with output from a promptless or encrypted run.
        if r["kind"] == "event" or (r["kind"] == "agent" and r["direction"] == "in"):
            cur = None
            continue
        if cur is None:
            cur = {"prompt": "", "prompt_kind": None, "first_seq": r["seq"], "last_seq": r["seq"], "ts": r["ts"],
                   "answers": [], "final": None, "followups": [], "out": []}
            turns.append(cur)
        cur["last_seq"] = r["seq"]
        if r["kind"] == "output":
            cur["answers"].append(r["text"])
            if r["final"]:
                cur["final"] = r["text"]
        elif r["kind"] == "agent" and r["direction"] == "out":
            cur["out"].append(r["text"])

    units = []
    for t in turns:
        answer = t["final"] or (t["answers"][-1] if t["answers"] else "")
        answer = clean(answer)
        if not t["prompt"] and not answer:
            if not t["out"]:
                continue
            answer = clean(t["out"][0])
        parts = []
        if t["prompt"]:
            parts.append(t["prompt"][:PROMPT_CHARS])
        if t["followups"]:
            parts.append(" / ".join(t["followups"])[:200])
        if answer:
            parts.append(answer[:ANSWER_CHARS])
        text = "\n\n".join(parts).strip()
        if len(text) < 12:
            continue
        label = short_label(t["prompt"]) or short_label(answer)
        units.append({"first_seq": t["first_seq"], "last_seq": t["last_seq"], "ts": t["ts"],
                      "label": label, "text": text})

    for i, u in enumerate(units):
        u["idx"] = i

    # Whole-session digest.
    title = sess["title"] or ""
    _, proj = project_group(sess["project"])
    prompts = [t["prompt"] for t in turns if t["prompt"]]
    finals = [clean(t["final"] or (t["answers"][-1] if t["answers"] else "")) for t in turns]
    finals = [f for f in finals if f]
    digest = [f"{title}", f"Project: {proj}"]
    budget = DIGEST_CHARS
    if prompts:
        digest.append(prompts[0][:1500])
        budget -= min(len(prompts[0]), 1500)
        for p in prompts[1:]:
            if budget <= 1200:
                break
            snippet = p[:220]
            digest.append(snippet)
            budget -= len(snippet)
    if finals:
        digest.append(finals[-1][:900])
    digest_text = "\n\n".join(x for x in digest if x).strip()
    if units or len(digest_text) > 40:
        units.append({"idx": -1, "first_seq": rows[0]["seq"] if rows else 0,
                      "last_seq": rows[-1]["seq"] if rows else 0,
                      "ts": sess["started_at"], "label": title[:120], "text": digest_text})
    return units


def build_segments(conn: sqlite3.Connection, limit: int | None = None,
                   stop: threading.Event | None = None) -> int:
    """(Re)build segments for sessions whose content changed. Returns sessions processed."""
    todo = conn.execute(
        "SELECT id, title, project, started_at, hidden, content_version, n_messages FROM sessions "
        "WHERE segmented_version <> content_version"
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    done = 0
    for sess in todo:
        if stop is not None and stop.is_set():
            break
        conn.execute("BEGIN IMMEDIATE")
        try:
            if sess["hidden"] or not sess["n_messages"]:
                ids = [r[0] for r in conn.execute("SELECT id FROM segments WHERE session_id=?", (sess["id"],))]
                if ids:
                    conn.execute(f"DELETE FROM embeddings WHERE segment_id IN ({','.join('?' * len(ids))})", ids)
                    conn.execute("DELETE FROM segments WHERE session_id=?", (sess["id"],))
            else:
                rows = conn.execute(
                    "SELECT seq, ts, kind, final, direction, author, text FROM messages "
                    "WHERE session_id=? AND inherited=0 AND (kind IN ('user','agent','output') "
                    "OR (kind='event' AND tool='missing_prompt')) ORDER BY seq",
                    (sess["id"],),
                ).fetchall()
                units = session_units(sess, rows)
                keep = set()
                for u in units:
                    keep.add(u["idx"])
                    conn.execute(
                        """INSERT INTO segments(session_id, idx, first_seq, last_seq, ts, label, text, text_hash)
                           VALUES (?,?,?,?,?,?,?,?)
                           ON CONFLICT(session_id, idx) DO UPDATE SET first_seq=excluded.first_seq,
                               last_seq=excluded.last_seq, ts=excluded.ts, label=excluded.label,
                               text=excluded.text, text_hash=excluded.text_hash""",
                        (sess["id"], u["idx"], u["first_seq"], u["last_seq"], u["ts"], u["label"], u["text"],
                         _hash(u["text"])),
                    )
                stale = [r[0] for r in conn.execute("SELECT id, idx FROM segments WHERE session_id=?", (sess["id"],))
                         if r[1] not in keep]
                if stale:
                    q = ",".join("?" * len(stale))
                    conn.execute(f"DELETE FROM embeddings WHERE segment_id IN ({q})", stale)
                    conn.execute(f"DELETE FROM map_segments WHERE segment_id IN ({q})", stale)
                    conn.execute(f"DELETE FROM segments WHERE id IN ({q})", stale)
            conn.execute("UPDATE sessions SET segmented_version=? WHERE id=?", (sess["content_version"], sess["id"]))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        done += 1
    return done
