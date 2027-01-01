"""Read-only JSON API and static UI. See docs/API.md."""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import orjson
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .config import Config
from .db import connect_reader
from .model import KIND_LABELS, KINDS, PROVIDER_LABELS
from .projects import project_group
from .titler import EFFECTIVE_TITLE, EFFECTIVE_TITLE_BARE

WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"
SOURCE_LABELS = {
    "claude-code": "Claude Code", "codex": "Codex", "t3": "T3 Code", "cursor": "Cursor",
    "grok-bot": "Grok Bot", "aria": "Aria", "hermes": "Hermes Agent", "gemini": "Gemini CLI",
    "grok-cli": "Grok CLI", "vscode": "VS Code Copilot", "opencode": "OpenCode", "claude-desktop": "Claude desktop",
}

SESSION_COLS = (
    f"id, source, harness, provider, model, models, providers, {EFFECTIVE_TITLE_BARE} AS title, "
    "project, git_branch, started_at, updated_at, parent_id, root_id, relation, origin, n_messages, counts, hidden"
)
MESSAGE_COLS = (
    "m.id, m.uid, m.session_id, m.seq, m.ts, m.kind, m.final, m.direction, m.author_kind, m.author, "
    "m.recipient, m.provider, m.model, m.tool, m.link_session, m.text, m.text_len, m.inherited"
)


class ORJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        return orjson.dumps(content, option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_NON_STR_KEYS)


def _session_dict(r) -> dict:
    d = dict(r)
    for k in ("models", "providers", "counts"):
        d[k] = orjson.loads(d[k]) if d.get(k) else ([] if k != "counts" else {})
    d["hidden"] = bool(d.get("hidden"))
    d["title"] = d.get("title") or "(untitled)"
    return d


def _message_dict(r) -> dict:
    d = dict(r)
    d["final"] = bool(d["final"])
    d["inherited"] = bool(d["inherited"])
    d["truncated"] = (d.get("text_len") or 0) > len(d.get("text") or "")
    return d


class _Capture:
    """Stands in for the indexer when one archived record is re-parsed for its full text."""

    def __init__(self, cfg: Config):
        from .archive import Archive

        self.messages: list = []
        self.archive = Archive.__new__(Archive)  # path() only; no database
        self.archive.dir = cfg.archive_dir

    def upsert_session(self, *a, **k):
        pass

    def add_link(self, *a, **k):
        pass

    def add_message(self, sid, rel, m):
        self.messages.append(m)


_SOURCES: list | None = None


def _reparse_record(cfg: Config, rel: str, raw: bytes, native_id: str) -> str | None:
    import tempfile

    from .model import strip_binary
    from .sources import all_sources
    from .sources.base import ParseJob

    global _SOURCES
    if _SOURCES is None:
        _SOURCES = all_sources(cfg.disabled_sources)
    src = next((x for x in _SOURCES if x.handles(rel)), None)
    if src is None:
        return None
    cap = _Capture(cfg)
    with tempfile.TemporaryDirectory(prefix="sv-full-") as td:
        p = Path(td) / Path(rel).name
        p.write_bytes(raw.rstrip(b"\n") + b"\n")
        try:
            src.parse(ParseJob(cap, rel, p, 0, {}))
        except Exception:  # noqa: BLE001 - fall back to the generic lookup
            return None
    for m in cap.messages:
        if m.native_id == native_id:
            return strip_binary(m.text or "")
    return None


def _fts_query(q: str) -> str:
    terms = re.findall(r"[\w֐-׿][\w֐-׿.'-]*", q)
    return " ".join(f'"{t}"' for t in terms[:12])


class State:
    """Per-thread read connections plus caches invalidated by data_version."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.local = threading.local()
        self.lock = threading.Lock()
        self.version = None
        self.sessions: dict[str, dict] = {}
        self.children: dict[str, list[str]] = {}
        self.vec_version = None
        self.vec_ids: list[int] = []
        self.vec_mat: np.ndarray | None = None
        self.embedder = None
        self.map_cache: tuple | None = None
        self.seg_cache: tuple | None = None
        self.facets_cache: tuple | None = None

    def conn(self) -> sqlite3.Connection:
        c = getattr(self.local, "conn", None)
        if c is None:
            if not self.cfg.db_path.exists():
                raise HTTPException(503, "index not built yet")
            c = connect_reader(self.cfg.db_path)
            self.local.conn = c
        return c

    def data_version(self) -> tuple:
        c = self.conn()
        row = c.execute(
            "SELECT (SELECT count(*) FROM sessions), (SELECT max(rowid) FROM messages), "
            "(SELECT coalesce(sum(content_version),0) FROM sessions), (SELECT coalesce(sum(hidden),0) FROM sessions), "
            "(SELECT value FROM meta WHERE key='map_built_at'), (SELECT count(*) FROM map_sessions), "
            "(SELECT count(gen_title) FROM sessions)"
        ).fetchone()
        return tuple(row)

    def ensure_sessions(self) -> None:
        v = self.data_version()
        if v == self.version:
            return
        with self.lock:
            if v == self.version:
                return
            c = self.conn()
            rows = c.execute(f"SELECT {SESSION_COLS} FROM sessions WHERE n_messages > 0").fetchall()
            sessions = {}
            for r in rows:
                d = _session_dict(r)
                d["project_key"], d["project_label"] = project_group(d.get("project"), d["source"])
                sessions[d["id"]] = d
            children: dict[str, list[str]] = {}
            for d in sessions.values():
                p = d.get("parent_id")
                if p and p in sessions:
                    children.setdefault(p, []).append(d["id"])
            for d in sessions.values():
                d["n_children"] = sum(1 for c_ in children.get(d["id"], []) if not sessions[c_]["hidden"])
            self.sessions = sessions
            self.children = children
            self.version = v
            self.map_cache = None
            self.seg_cache = None

    def summary(self, sid: str) -> dict | None:
        d = self.sessions.get(sid)
        if d is None:
            return None
        return dict(d)


def _group_key(d: dict, by: str) -> tuple[str, str]:
    if by == "source":
        return d["source"], SOURCE_LABELS.get(d["source"], d["source"])
    if by == "provider":
        p = d.get("provider") or "unknown"
        return p, PROVIDER_LABELS.get(p, p)
    if by == "model":
        m = d.get("model") or "unknown"
        return m, m
    if by == "date":
        ts = d.get("started_at") or d.get("updated_at") or 0
        k = time.strftime("%Y-%m", time.localtime(ts)) if ts else "unknown"
        return k, k
    if by == "harness":
        h = d.get("harness") or "unknown"
        return h, h
    return d["project_key"], d["project_label"]


def create_app(cfg: Config) -> FastAPI:
    st = State(cfg)
    app = FastAPI(title="Agent Replay", default_response_class=ORJSONResponse, docs_url="/api/docs",
                  openapi_url="/api/openapi.json")
    # Only answer requests addressed to this machine (blocks DNS-rebinding pages from reading
    # transcripts through the browser).
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    hosts = {"127.0.0.1", "localhost", "::1", "[::1]", cfg.host}
    if cfg.host in ("0.0.0.0", "::"):
        hosts = {"*"}  # deliberately served to the network
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=sorted(hosts))

    from agent_replay.api import replay_router

    app.include_router(replay_router(cfg.db_path))

    # -- status / facets ---------------------------------------------------------------
    @app.get("/api/status")
    def status():
        st.ensure_sessions()
        c = st.conn()
        meta = {r[0]: r[1] for r in c.execute("SELECT key, value FROM meta")}
        collector = orjson.loads(meta["collector_status"]) if meta.get("collector_status") else {}
        sources = []
        per_src = Counter(d["source"] for d in st.sessions.values() if not d["hidden"])
        for r in c.execute(
            "SELECT source, count(*), max(synced_at), sum(size) FROM archive_files GROUP BY source"
        ):
            sources.append({"id": r[0], "label": SOURCE_LABELS.get(r[0], r[0]), "files": r[1], "last_sync": r[2],
                            "bytes": r[3], "sessions": per_src.get(r[0], 0)})
        totals = {
            "sessions": len(st.sessions),
            "visible_sessions": sum(1 for d in st.sessions.values() if not d["hidden"]),
            "messages": sum(d["n_messages"] or 0 for d in st.sessions.values() if not d["hidden"]),
            "segments": c.execute("SELECT count(*) FROM segments").fetchone()[0],
            "embedded": c.execute("SELECT count(*) FROM embeddings").fetchone()[0],
            "archive_files": sum(s["files"] for s in sources),
            "archive_bytes": sum(s["bytes"] or 0 for s in sources),
        }
        emb = cfg.embedding
        return {
            "archive_dir": str(cfg.archive_dir),
            "db_path": str(cfg.db_path),
            "collector": collector,
            "totals": totals,
            "sources": sources,
            "embedding": {"backend": emb.backend,
                          "model": emb.local_model_name if emb.backend == "local" else emb.openai_model},
            "map": {
                "built_at": float(meta.get("map_built_at") or 0) or None,
                "sessions": c.execute("SELECT count(*) FROM map_sessions").fetchone()[0],
                "topics": c.execute("SELECT count(*) FROM topics").fetchone()[0],
                "levels": c.execute("SELECT coalesce(max(level), -1) + 1 FROM topics").fetchone()[0],
            },
        }

    @app.get("/api/facets")
    def facets():
        st.ensure_sessions()
        if st.facets_cache is not None and st.facets_cache[0] == st.version:
            return st.facets_cache[1]
        out = _facets()
        st.facets_cache = (st.version, out)
        return out

    def _facets():
        vis = [d for d in st.sessions.values() if not d["hidden"]]
        src = Counter(d["source"] for d in vis)
        prov = Counter(d.get("provider") or "unknown" for d in vis)
        models = Counter((d.get("model") or "unknown", d.get("provider")) for d in vis)
        harness = Counter(d.get("harness") or "unknown" for d in vis)
        projects = Counter((d["project_key"], d["project_label"]) for d in vis)
        kinds: Counter = Counter()
        for d in vis:
            kinds.update(d["counts"])
        # Same rows as the message feed: own messages of visible sessions. Counting everything
        # (covering index) and subtracting the hidden mirrors is much faster than a join.
        c = st.conn()
        per_model = Counter({(r[0], r[1]): r[2] for r in c.execute(
            "SELECT model, provider, count(*) FROM messages WHERE model IS NOT NULL AND inherited=0 "
            "GROUP BY model, provider")})
        per_model.subtract({(r[0], r[1]): r[2] for r in c.execute(
            "SELECT m.model, m.provider, count(*) FROM sessions s CROSS JOIN messages m ON m.session_id = s.id "
            "WHERE s.hidden=1 AND m.model IS NOT NULL AND m.inherited=0 GROUP BY 1, 2")})
        msg_models = [
            {"id": m, "provider": p, "count": n} for (m, p), n in per_model.most_common() if n > 0
        ] if len(vis) else []
        return {
            "sources": [{"id": k, "label": SOURCE_LABELS.get(k, k), "count": n} for k, n in src.most_common()],
            "providers": [{"id": k, "label": PROVIDER_LABELS.get(k, k), "count": n} for k, n in prov.most_common()],
            "models": [{"id": m, "provider": p, "count": n} for (m, p), n in models.most_common()],
            "message_models": msg_models,
            "harnesses": [{"id": k, "count": n} for k, n in harness.most_common()],
            "projects": [{"id": k, "label": lbl, "count": n} for (k, lbl), n in projects.most_common()],
            "kinds": [{"id": k, "label": KIND_LABELS[k], "count": kinds.get(k, 0)} for k in KINDS],
        }

    # -- browsing ------------------------------------------------------------------------
    @app.get("/api/tree")
    def tree(by: str = "project", hidden: int = 0):
        st.ensure_sessions()
        groups: dict[str, dict] = {}
        for d in st.sessions.values():
            if d["hidden"] and not hidden:
                continue
            parent = d.get("parent_id")
            if parent and parent in st.sessions and (hidden or not st.sessions[parent]["hidden"]):
                continue  # children are listed under their parent session
            key, label = _group_key(d, by)
            g = groups.setdefault(key, {"key": key, "label": label, "count": 0, "latest": 0})
            g["count"] += 1
            g["latest"] = max(g["latest"], d.get("updated_at") or 0)
        items = sorted(groups.values(), key=lambda g: (-(g["latest"] or 0)) if by != "date" else g["key"],
                       reverse=False)
        if by == "date":
            items.sort(key=lambda g: g["key"], reverse=True)
        return {"by": by, "groups": items}

    @app.get("/api/sessions")
    def sessions(by: str | None = None, key: str | None = None, q: str | None = None,
                 source: str | None = None, provider: str | None = None, model: str | None = None,
                 project: str | None = None, kind: str | None = None, parent: str | None = None,
                 roots: int = 0, hidden: int = 0, sort: str = "updated", limit: int = 100, offset: int = 0):
        st.ensure_sessions()
        out = []
        ql = q.lower() if q else None
        text_hits: set[str] = set()
        if q:
            fq = _fts_query(q)
            if fq:
                text_hits = {r[0] for r in st.conn().execute(
                    "SELECT DISTINCT m.session_id FROM messages_fts f JOIN messages m ON m.id = f.rowid "
                    "WHERE messages_fts MATCH ? LIMIT 3000", (fq,))}
        for d in st.sessions.values():
            if d["hidden"] and not hidden and not parent:
                continue
            if parent is not None:
                if d.get("parent_id") != parent:
                    continue
            elif roots:
                p = d.get("parent_id")
                if p and p in st.sessions and (hidden or not st.sessions[p]["hidden"]):
                    continue
            if by and key is not None and _group_key(d, by)[0] != key:
                continue
            if source and d["source"] != source:
                continue
            # "unknown" is how facets name a session without a recorded provider/model.
            if provider and ((d.get("provider") is not None) if provider == "unknown" else
                             (provider not in (d.get("providers") or []) and d.get("provider") != provider)):
                continue
            if model and ((d.get("model") is not None) if model == "unknown" else
                          (model not in (d.get("models") or []) and d.get("model") != model)):
                continue
            if project and d["project_key"] != project and d.get("project") != project:
                continue
            if kind and not d["counts"].get(kind):
                continue
            if ql and ql not in (d["title"] or "").lower() and ql not in (d.get("project") or "").lower() \
                    and ql not in d["id"].lower() and d["id"] not in text_hits:
                continue
            out.append(d)
        keyf = {
            "started": lambda d: d.get("started_at") or 0,
            "messages": lambda d: d.get("n_messages") or 0,
        }.get(sort, lambda d: d.get("updated_at") or 0)
        out.sort(key=keyf, reverse=True)
        limit = max(1, min(limit, 2000))
        return {"total": len(out), "items": [st.summary(d["id"]) for d in out[offset:offset + limit]]}

    @app.get("/api/sessions/{sid:path}/messages")
    def session_messages(sid: str, kinds: str | None = None, inherited: int = 0, offset: int = 0,
                         limit: int = 200, around: int | None = None, around_seq: int | None = None):
        c = st.conn()
        where = ["m.session_id=?"]
        params: list = [sid]
        if kinds:
            ks = [k for k in kinds.split(",") if k in KINDS]
            if ks:
                where.append(f"m.kind IN ({','.join('?' * len(ks))})")
                params += ks
        if not inherited:
            where.append("m.inherited=0")
        w = " AND ".join(where)
        total = c.execute(f"SELECT count(*) FROM messages m WHERE {w}", params).fetchone()[0]
        limit = max(1, min(limit, 2000))
        anchor_seq = around_seq
        if around is not None:
            row = c.execute("SELECT seq FROM messages WHERE id=?", (around,)).fetchone()
            anchor_seq = row[0] if row else None
        if anchor_seq is not None:
            pos = c.execute(f"SELECT count(*) FROM messages m WHERE {w} AND m.seq < ?", params + [anchor_seq]).fetchone()[0]
            # Return the whole page that contains the anchor, so clients that cache by
            # page (offset // limit) never end up with half-filled pages.
            offset = (pos // limit) * limit
        rows = c.execute(
            f"SELECT {MESSAGE_COLS} FROM messages m WHERE {w} ORDER BY m.seq LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()
        return {"total": total, "offset": offset, "items": [_message_dict(r) for r in rows]}

    @app.get("/api/sessions/{sid:path}")
    def session_detail(sid: str):
        st.ensure_sessions()
        c = st.conn()
        row = c.execute(f"SELECT {SESSION_COLS}, extra, archive_path FROM sessions WHERE id=?", (sid,)).fetchone()
        if row is None:
            raise HTTPException(404, "no such session")
        sess = _session_dict(row)
        sess["extra"] = {k: v for k, v in (orjson.loads(row["extra"]) if row["extra"] else {}).items()
                         if not k.startswith("_")}
        sess["project_key"], sess["project_label"] = project_group(sess.get("project"), sess["source"])
        sess["n_children"] = len(st.children.get(sid, []))
        ancestors = []
        p = sess.get("parent_id")
        seen = {sid}
        while p and p not in seen and len(ancestors) < 20:
            seen.add(p)
            a = st.summary(p)
            if a is None:
                break
            ancestors.insert(0, a)
            p = a.get("parent_id")
        children = [st.summary(x) for x in st.children.get(sid, [])]
        children.sort(key=lambda d: d.get("started_at") or 0)
        links = [dict(r) for r in c.execute(
            "SELECT src, dst, kind, ts FROM links WHERE src=? OR dst=?", (sid, sid))]
        mirrors = [st.summary(l["dst"]) for l in links if l["kind"] == "mirror" and l["src"] == sid]
        mirror_of = next((st.summary(l["src"]) for l in links if l["kind"] == "mirror" and l["dst"] == sid), None)
        return {
            "session": sess,
            "parent": st.summary(sess["parent_id"]) if sess.get("parent_id") else None,
            "ancestors": ancestors,
            "children": [x for x in children if x],
            "mirrors": [x for x in mirrors if x],
            "mirror_of": mirror_of,
            "links": links,
        }

    @app.get("/api/messages/{mid}/full")
    def message_full(mid: int):
        c = st.conn()
        row = c.execute("SELECT text, text_len, raw_ref, uid FROM messages WHERE id=?", (mid,)).fetchone()
        if row is None:
            raise HTTPException(404, "no such message")
        text = row["text"] or ""
        ref = row["raw_ref"]
        if not ref:
            return {"text": text, "complete": len(text) >= (row["text_len"] or 0)}
        rel, off, length = ref.rsplit(":", 2)
        path = (cfg.archive_dir / rel).resolve()
        if not path.is_relative_to(cfg.archive_dir.resolve()) or not path.is_file():
            return {"text": text, "complete": False}
        with open(path, "rb") as f:
            f.seek(int(off))
            raw = f.read(int(length))
        # Best: run the source's own parser on this one archived record and take the message
        # with the same id, exactly as indexed but without the index's length cap.
        full = _reparse_record(cfg, rel, raw, row["uid"].split("#", 1)[1])
        if full is not None:
            return {"text": full, "complete": True}
        try:
            obj = orjson.loads(raw)
        except orjson.JSONDecodeError:
            return {"text": text, "complete": False}
        probe = text[:200]
        best = None

        def walk(o):
            nonlocal best
            if isinstance(o, str):
                if probe and o.startswith(probe[:120]) and (best is None or len(o) > len(best)):
                    best = o
            elif isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(obj)
        if best and len(best) >= (row["text_len"] or 0):
            return {"text": best, "complete": True}
        # Not reconstructable from one record: show the raw record so nothing is withheld.
        return {"text": orjson.dumps(obj, option=orjson.OPT_INDENT_2).decode(), "complete": False, "raw": True}

    @app.get("/api/messages")
    def messages_feed(kind: str | None = None, provider: str | None = None, model: str | None = None,
                      source: str | None = None, author_kind: str | None = None, q: str | None = None,
                      before: float | None = None, before_id: int | None = None, limit: int = 100):
        c = st.conn()
        where = ["m.inherited=0", "s.hidden=0"]
        params: list = []
        if kind:
            ks = [k for k in kind.split(",") if k in KINDS]
            if ks:
                # Without a provider/model filter, walking the time index newest-first is far
                # cheaper than collecting every message of these kinds and sorting them; the
                # unary + keeps SQLite from choosing the kind index.
                col = "m.kind" if (provider or model) else "+m.kind"
                where.append(f"{col} IN ({','.join('?' * len(ks))})")
                params += ks
        if provider == "unknown":
            where.append("m.provider IS NULL")
        elif provider:
            where.append("m.provider=?")
            params.append(provider)
        if model:
            where.append("m.model=?")
            params.append(model)
        if source:
            where.append("s.source=?")
            params.append(source)
        if author_kind:
            where.append("m.author_kind=?")
            params.append(author_kind)
        if before is not None:
            if before_id is not None:
                where.append("(m.ts < ? OR (m.ts = ? AND m.id < ?))")
                params += [before, before, before_id]
            else:
                where.append("m.ts < ?")
                params.append(before)
        where.append("m.ts IS NOT NULL")
        join = ""
        if q:
            fq = _fts_query(q)
            if not fq:
                return {"items": [], "next_before": None}
            join = "JOIN messages_fts f ON f.rowid = m.id"
            where.append("messages_fts MATCH ?")
            params.append(fq)
        limit = max(1, min(limit, 500))
        rows = c.execute(
            f"""SELECT {MESSAGE_COLS}, {EFFECTIVE_TITLE} AS session_title, s.source AS session_source
                FROM messages m {join} JOIN sessions s ON s.id = m.session_id
                WHERE {' AND '.join(where)} ORDER BY m.ts DESC, m.id DESC LIMIT ?""",
            params + [limit],
        ).fetchall()
        items = []
        for r in rows:
            d = _message_dict(r)
            d["session_title"] = r["session_title"] or "(untitled)"
            d["session_source"] = r["session_source"]
            if len(d["text"] or "") > 4000:
                d["text"] = d["text"][:4000]
                d["truncated"] = True
            items.append(d)
        full = len(items) == limit
        return {"items": items, "next_before": items[-1]["ts"] if full else None,
                "next_before_id": items[-1]["id"] if full else None}

    # -- search --------------------------------------------------------------------------
    def _vectors():
        c = st.conn()
        from .embedder import embedding_tag, load_vectors

        tag = embedding_tag(cfg)
        v = c.execute("SELECT count(*), max(rowid) FROM embeddings WHERE model=?", (tag,)).fetchone()
        key = (v[0], v[1], st.version, tag)
        if st.vec_version != key:
            ids, mat = load_vectors(c, tag)
            st.vec_ids, st.vec_mat, st.vec_version = ids, mat.astype(np.float16) if len(ids) else None, key
        return st.vec_ids, st.vec_mat

    def _embed_query(q: str) -> np.ndarray:
        if st.embedder is None:
            from .embedder import make_embedder

            st.embedder = make_embedder(cfg)
        return st.embedder.embed_query(q)

    @app.get("/api/search")
    def search(q: str, mode: str = "semantic", limit: int = 50):
        st.ensure_sessions()
        c = st.conn()
        limit = max(1, min(limit, 200))
        if mode == "text":
            fq = _fts_query(q)
            if not fq:
                return {"mode": mode, "items": []}
            # Conversation first: what people and models said outranks raw tool traffic.
            rows = []
            for kinds_sql in ("('user','output','agent','thinking')", "('tool_call','event')"):
                rows += c.execute(
                    f"""SELECT m.id, m.session_id, m.kind, m.ts, m.model, m.provider,
                              snippet(messages_fts, 0, '[', ']', '…', 24) AS snip, bm25(messages_fts) AS score
                       FROM messages_fts JOIN messages m ON m.id = messages_fts.rowid
                       WHERE messages_fts MATCH ? AND m.inherited=0 AND m.kind IN {kinds_sql}
                       ORDER BY score LIMIT ?""",
                    (fq, limit * 2),
                ).fetchall()
            items = []
            for r in rows:
                s = st.sessions.get(r["session_id"])
                if s is None or s["hidden"]:
                    continue
                items.append({"session_id": r["session_id"], "session_title": s["title"], "message_id": r["id"],
                              "segment_id": None, "score": -r["score"], "snippet": r["snip"], "label": None,
                              "ts": r["ts"], "kind": r["kind"], "model": r["model"], "provider": r["provider"]})
                if len(items) >= limit:
                    break
            return {"mode": mode, "items": items}
        ids, mat = _vectors()
        if not ids:
            return {"mode": mode, "items": [], "note": "embeddings not built yet"}
        try:
            qv = _embed_query(q).astype(np.float32)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"embedding backend unavailable: {exc}") from exc
        scores = (mat @ qv.astype(np.float16)).astype(np.float32)
        top = np.argsort(-scores)[: limit * 8]
        chosen = [ids[i] for i in top]
        q_marks = ",".join("?" * len(chosen))
        segs = {r["id"]: r for r in c.execute(
            f"SELECT g.id, g.session_id, g.idx, g.label, g.text, g.ts, g.first_seq, ms.x, ms.y "
            f"FROM segments g LEFT JOIN map_segments ms ON ms.segment_id = g.id WHERE g.id IN ({q_marks})", chosen)}
        # Rerank: cosine similarity, nudged up when the query's words actually occur in the
        # text and down for near-empty texts (one-line pings), which otherwise float to the
        # top for short queries.
        terms = {t for t in re.findall(r"[\w\u0590-\u05FF]{3,}", q.lower())}
        adjusted = {}
        for i in top:
            g = segs.get(ids[i])
            if g is None:
                continue
            text = (g["text"] or "").lower()
            s = float(scores[i])
            if terms:
                s += 0.02 * sum(1 for t in terms if t in text) / len(terms)
            n = len(text)
            if n < 500:
                s -= 0.05 * (1 - n / 500)
            adjusted[i] = s
        top = sorted(adjusted, key=lambda i: -adjusted[i])
        items = []
        per_session: Counter = Counter()
        for i in top:
            sid_ = ids[i]
            g = segs.get(sid_)
            if g is None:
                continue
            s = st.sessions.get(g["session_id"])
            if s is None or s["hidden"]:
                continue
            if per_session[g["session_id"]] >= 3:
                continue
            per_session[g["session_id"]] += 1
            x, y = g["x"], g["y"]
            if g["idx"] == -1 or x is None:
                pos = c.execute("SELECT x, y FROM map_sessions WHERE session_id=?", (g["session_id"],)).fetchone()
                if pos:
                    x, y = pos
            items.append({"session_id": g["session_id"], "session_title": s["title"], "segment_id": g["id"],
                          "segment_idx": g["idx"], "first_seq": g["first_seq"], "message_id": None,
                          "score": round(adjusted[i], 4), "snippet": (g["text"] or "")[:300],
                          "label": g["label"] if g["idx"] >= 0 else s["title"], "ts": g["ts"],
                          "kind": "session" if g["idx"] == -1 else "turn", "model": s.get("model"),
                          "provider": s.get("provider"), "x": x, "y": y})
            if len(items) >= limit:
                break
        return {"mode": mode, "items": items}

    # -- map -----------------------------------------------------------------------------
    @app.get("/api/map")
    def map_data():
        st.ensure_sessions()
        if st.map_cache is not None:
            return Response(st.map_cache[1], media_type="application/json")
        c = st.conn()
        rows = c.execute("SELECT session_id, x, y, topic_path FROM map_sessions").fetchall()
        sessions = []
        for r in rows:
            s = st.sessions.get(r["session_id"])
            if s is None or s["hidden"]:
                continue
            sessions.append({
                "id": s["id"], "x": r["x"], "y": r["y"], "title": s["title"], "source": s["source"],
                "provider": s.get("provider"), "model": s.get("model"), "harness": s.get("harness"),
                "project": s.get("project_label"), "started_at": s.get("started_at"),
                "updated_at": s.get("updated_at"), "n_messages": s.get("n_messages"),
                "parent_id": s.get("parent_id"), "relation": s.get("relation"),
                "topic_path": orjson.loads(r["topic_path"]) if r["topic_path"] else [],
            })
        topics = []
        for r in c.execute("SELECT id, level, parent_id, label, keywords, x, y, radius, size, "
                           "coalesce(same_as_parent, 0) AS same_as_parent FROM topics ORDER BY level, id"):
            d = dict(r)
            d["keywords"] = orjson.loads(d["keywords"]) if d["keywords"] else []
            d["same_as_parent"] = bool(d["same_as_parent"])
            topics.append(d)
        on_map = {s["id"] for s in sessions}
        edges = [{"src": r[0], "dst": r[1], "kind": r[2], "weight": r[3]} for r in c.execute(
            "SELECT src, dst, kind, weight FROM map_edges") if r[0] in on_map and r[1] in on_map]
        if sessions:
            xs = [s["x"] for s in sessions]
            ys = [s["y"] for s in sessions]
            bounds = [min(xs), min(ys), max(xs), max(ys)]
        else:
            bounds = [0, 0, 1000, 1000]
        meta = c.execute("SELECT value FROM meta WHERE key='map_built_at'").fetchone()
        from .embedder import embedding_tag

        map_tag = c.execute("SELECT value FROM meta WHERE key='map_tag'").fetchone()
        stale = bool(sessions) and (map_tag is None or map_tag[0] != embedding_tag(cfg))
        payload = orjson.dumps({
            "built_at": float(meta[0]) if meta else None, "bounds": bounds,
            # Built from vectors of other embedding settings; rebuilt once re-embedding ends.
            "stale": stale,
            "levels": (max((t["level"] for t in topics), default=-1) + 1),
            "sessions": sessions, "topics": topics, "edges": edges,
        })
        st.map_cache = (st.version, payload)
        return Response(payload, media_type="application/json")

    @app.get("/api/map/segments")
    def map_segments(session_id: str | None = None):
        st.ensure_sessions()
        c = st.conn()
        if session_id is None and st.seg_cache is not None:
            return Response(st.seg_cache[1], media_type="application/json")
        where, params = ("WHERE ms.session_id=?", (session_id,)) if session_id else ("", ())
        segs = [dict(r) for r in c.execute(
            f"""SELECT g.id, ms.session_id, g.idx, ms.x, ms.y, g.label, g.ts, ms.subtopic, g.first_seq, g.last_seq
                FROM map_segments ms JOIN segments g ON g.id = ms.segment_id {where}""", params)]
        segs = [s for s in segs if s["session_id"] in st.sessions and not st.sessions[s["session_id"]]["hidden"]]
        subs = [dict(r) for r in c.execute(
            f"SELECT session_id, idx, label, x, y, size FROM session_subtopics "
            f"{'WHERE session_id=?' if session_id else ''}", params)]
        payload = orjson.dumps({"segments": segs, "subtopics": subs})
        if session_id is None:
            st.seg_cache = (st.version, payload)
        return Response(payload, media_type="application/json")

    # -- static UI -------------------------------------------------------------------------
    if WEB_DIST.exists():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets", check_dir=False), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        target = (WEB_DIST / path).resolve()
        if path and target.is_file() and target.is_relative_to(WEB_DIST.resolve()):
            return FileResponse(target)
        index = WEB_DIST / "index.html"
        if index.exists():
            return FileResponse(index, headers={"Cache-Control": "no-cache"})
        return Response("<h1>Agent Replay</h1><p>UI not built yet (cd web && npm run build).</p>",
                        media_type="text/html")

    return app
