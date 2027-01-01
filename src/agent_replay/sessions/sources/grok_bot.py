"""Grok Bot desktop app: per-bot transcript replicas in ``~/.config/Grok Bot/sand-client-persistence``.

Each ``*.blob`` file is named by the RFC 4648 base32 encoding of its key, e.g.
``sand.client.slice.account.<acct>.transcript.replicas.<agentId>``, and holds
``{"schemaVersion": N, "value": {...}}``. The app rewrites these files in place and keeps
only the newest entries, so the exporter appends every entry it has not seen before to
``grok-bot/<agentId>.jsonl``. The archive keeps entries after the app drops them.

A replica belongs to a bot (direct chat with the human, plus messages to and from other
bots) or to a group room where several bots post.
"""

from __future__ import annotations

import base64
import hashlib

import orjson

from ..model import Msg, json_text, to_text
from .base import ExportContext, ParseJob, Source, home

SRC = "grok-bot"
DIR = home(".config", "Grok Bot", "sand-client-persistence")
MODEL = "grok"  # the app does not say which Grok model a bot runs on
REPLICA = ".transcript.replicas."


def blob_key(stem: str) -> str | None:
    try:
        return base64.b32decode(stem.upper() + "=" * (-len(stem) % 8)).decode()
    except (ValueError, UnicodeDecodeError):
        return None


def entry_key(e: dict) -> str:
    return f"{e.get('id')}@{e.get('timestampMs')}"


def _hash(obj) -> str:
    return hashlib.blake2b(orjson.dumps(obj, option=orjson.OPT_SORT_KEYS), digest_size=10).hexdigest()


class GrokBotSource(Source):
    name = SRC
    label = "Grok Bot"
    parser_version = 1
    incremental = False  # entries can be updated (widget answers); last record per entry wins

    def watch_paths(self):
        return [DIR]

    # -- export ------------------------------------------------------------------------
    def export(self, ctx: ExportContext) -> list[str]:
        if not DIR.is_dir():
            return []
        files = sorted(DIR.glob("*.blob"))
        sig = _hash([(f.name, *_stat(f)) for f in files])
        if ctx.get_cursor(SRC, "sig") == sig and not ctx.full:
            return []
        replicas: dict[str, tuple[str, dict, str]] = {}
        names: dict[str, str] = {}
        roster: dict[str, dict] = {}
        for f in files:
            key = blob_key(f.stem)
            if not key:
                continue
            try:
                value = (orjson.loads(f.read_bytes()) or {}).get("value")
            except (OSError, orjson.JSONDecodeError):
                continue
            if REPLICA in key and isinstance(value, dict):
                agent_id = key.rsplit(".", 1)[1]
                account = key.split(".account.", 1)[1].split(".", 1)[0] if ".account." in key else None
                replicas[agent_id] = (account, value, str(f))
                for e in value.get("entries") or []:
                    for field in ("fromAgent", "toAgent", "author"):
                        a = e.get(field)
                        if isinstance(a, dict) and a.get("id") and a.get("name"):
                            names[a["id"]] = a["name"]
            elif key.endswith(".roster.last-roster") and isinstance(value, dict):
                for row in value.get("rows") or []:
                    if isinstance(row, dict) and row.get("id"):
                        roster[row["id"]] = row
        for aid, row in roster.items():
            if row.get("name"):
                names[aid] = row["name"]
        changed = []
        for aid, (account, value, origin) in replicas.items():
            rel = f"{SRC}/{aid}.jsonl"
            if self._export_agent(ctx, rel, origin, aid, account, value, names, roster.get(aid) or {}):
                changed.append(rel)
        ctx.set_cursor(SRC, "sig", sig)
        return changed

    def _export_agent(self, ctx, rel, origin, aid, account, value, names, row) -> bool:
        ckey = f"agent:{aid}"
        st = orjson.loads(ctx.get_cursor(SRC, ckey) or "{}")
        if not st and ctx.archive.path(rel).exists():
            st = self._state_from_archive(ctx.archive.path(rel))
        seen: dict = st.setdefault("seen", {})
        entries = [e for e in value.get("entries") or [] if isinstance(e, dict) and e.get("id")]
        head = {
            "rec": "agent", "id": aid, "account": account, "name": names.get(aid) or row.get("name"),
            "description": row.get("description"), "title": row.get("title"), "harness": row.get("harness"),
            "origin": row.get("origin"), "created_at": row.get("createdAt"),
            "is_group": bool(row.get("isGroup")) or any("author" in e for e in entries),
            "member_ids": row.get("memberIds") or None,
        }
        out = []
        if _hash(head) != st.get("head"):
            out.append(orjson.dumps(head) + b"\n")
            st["head"] = _hash(head)
        for e in entries:
            if e.get("isStreaming"):
                continue
            k = entry_key(e)
            h = _hash(e)
            if seen.get(k) != h:
                out.append(orjson.dumps({"rec": "entry", "key": k, "e": e}) + b"\n")
                seen[k] = h
        if out:
            # Always append: earlier entries may no longer exist in the app.
            ctx.archive.write_export(SRC, rel, origin, b"".join(out), append=True)
        ctx.set_cursor(SRC, ckey, orjson.dumps(st).decode())
        return bool(out)

    @staticmethod
    def _state_from_archive(path) -> dict:
        st: dict = {"seen": {}}
        for line in path.read_bytes().splitlines():
            try:
                d = orjson.loads(line)
            except orjson.JSONDecodeError:
                continue
            if d.get("rec") == "entry":
                st["seen"][d["key"]] = _hash(d["e"])
            elif d.get("rec") == "agent":
                st["head"] = _hash(d)
        return st

    # -- parse -------------------------------------------------------------------------
    def parse(self, job: ParseJob) -> None:
        aid = job.rel.rsplit("/", 1)[1][: -len(".jsonl")]
        sid = f"{SRC}:{aid}"
        head: dict = {}
        entries: dict[str, tuple[dict, str]] = {}
        for offset, length, d in job.json_lines():
            if d.get("rec") == "agent":
                head = d
            elif d.get("rec") == "entry" and isinstance(d.get("e"), dict):
                entries[d["key"]] = (d["e"], job.ref(offset, length))
        me = head.get("name") or "bot"
        group = bool(head.get("is_group"))
        job.session(
            sid, SRC, title=head.get("name"), title_rank=2,
            harness="Grok Bot (group)" if group else "Grok Bot", provider="xai", origin="human", root_id=sid,
            description=head.get("description"), bot_title=head.get("title") or None, is_group=group,
            bot_harness=head.get("harness"), account=head.get("account"), native_id=aid,
        )
        awaiting: set[str] = set()  # bots this one has messaged and not yet heard back from
        ordered = sorted(entries.items(), key=lambda kv: kv[1][0].get("timestampMs") or 0)
        for key, (e, ref) in ordered:
            ts = (e.get("timestampMs") or 0) / 1000 or None
            base = {"ts": ts, "raw_ref": ref}
            kind = e.get("kind")
            bot = dict(author_kind="model", author=me, model=MODEL)
            if kind == "message":
                text = to_text(e.get("content"))
                if e.get("images"):
                    text = (text + "\n" if text else "") + "[image]" * len(e["images"])
                if not text.strip():
                    continue
                if e.get("role") == "user":
                    frm = e.get("fromAgent")
                    if isinstance(frm, dict) and frm.get("id"):
                        direction = "reply" if frm["id"] in awaiting else "in"
                        awaiting.discard(frm["id"])
                        job.message(sid, Msg("agent", text, key, author_kind="model", author=frm.get("name"),
                                             model=MODEL, direction=direction, recipient=me,
                                             link_session=f"{SRC}:{frm['id']}", **base))
                    else:
                        job.message(sid, Msg("user", text, key, author_kind="human", author="human", **base))
                else:
                    to = e.get("toAgent")
                    if isinstance(to, dict) and to.get("id"):
                        awaiting.add(to["id"])
                        job.message(sid, Msg("agent", text, key, direction="out", recipient=to.get("name") or to["id"],
                                             link_session=f"{SRC}:{to['id']}", **bot, **base))
                    else:
                        job.message(sid, Msg("output", text, key, **bot, **base))
            elif kind == "send-message":
                self._send(job, sid, key, e, aid, me, base)
            elif kind == "event":
                ev = e.get("event") or {}
                label = " ".join(str(x) for x in (ev.get("type"), ev.get("action"),
                                                  ev.get("automationName") or ev.get("name")) if x)
                job.message(sid, Msg("event", label or json_text(ev), key, **base))
            elif kind == "user-attachment":
                job.message(sid, Msg("event", f"Attached file: {e.get('file_name') or e.get('file_path')}", key,
                                     author_kind="human", author="human", tool="attachment", **base))

    @staticmethod
    def _send(job, sid, key, e, aid, me, base) -> None:
        msg = e.get("message") if isinstance(e.get("message"), dict) else {"type": "text", "content": e.get("message")}
        author = e.get("author") if isinstance(e.get("author"), dict) else None
        mtype = msg.get("type")
        if mtype == "text":
            text = to_text(msg.get("content"))
        elif mtype == "widget":
            w = msg.get("widget") or {}
            opts = "\n".join(f"- {o.get('label')}" + (f": {o['description']}" if o.get("description") else "")
                             for o in w.get("options") or [] if isinstance(o, dict))
            text = "\n\n".join(x for x in (w.get("prompt"), w.get("helpText"), opts) if x)
        elif mtype == "email-draft":
            dr = msg.get("draft") or {}
            text = (f"Email draft to {', '.join(dr.get('to') or [])}\nSubject: {dr.get('subject', '')}\n\n"
                    f"{dr.get('body', '')}")
        else:
            text = None
        if text is None:
            if mtype == "connector":
                label = f"Connector {msg.get('connector')}: {msg.get('variant')}"
            elif mtype == "auto-review-approval":
                ap = msg.get("approval") or {}
                label = f"Approval {ap.get('status')}: {ap.get('summary', '')}"
            else:
                label = f"{mtype}: {json_text(msg)}"
            job.message(sid, Msg("event", label, key, tool=mtype, **base))
            return
        if not text.strip():
            return
        if author and author.get("id") and author["id"] != aid:
            # A bot posting in a group room.
            job.message(sid, Msg("agent", text, key, author_kind="model", author=author.get("name"), model=MODEL,
                                 direction="in", link_session=f"{SRC}:{author['id']}", **base))
        else:
            job.message(sid, Msg("output", text, key, author_kind="model", author=me, model=MODEL,
                                 tool=None if mtype == "text" else mtype, **base))
        if e.get("respondedValue"):
            job.message(sid, Msg("user", str(e["respondedValue"]), f"{key}:answer", author_kind="human",
                                 author="human", tool="widget", **base))


def _stat(f):
    try:
        st = f.stat()
        return st.st_size, st.st_mtime_ns
    except OSError:
        return 0, 0
