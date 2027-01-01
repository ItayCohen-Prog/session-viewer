"""Topic names: c-TF-IDF keywords always, plus short names from a small LLM when enabled."""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import time
from pathlib import Path

import httpx
import orjson

from .config import Config

log = logging.getLogger(__name__)

_SECRET = re.compile(
    r"(sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|glpat-[A-Za-z0-9_-]{16,}|"
    r"xox[abpr]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|hf_[A-Za-z0-9]{30,}|npm_[A-Za-z0-9]{30,}|"
    r"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}|[A-Za-z0-9+/]{40,}={0,2})"
)
STOP = set("""
a about above after again against all also am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers him
his how i if in into is it its itself just let me more most my no nor not now of off on once only or other our out
over own please same she should so some such than that the their them then there these they this those through to
too under until up very was we were what when where which while who why will with would you your yours yes ok okay
also use using used make made need want like get got go going one two new file files code run running check see
look sure thing things way well right still really just now lets let's dont don't im i'm it's thats that's can't
cant will would should could task tasks sub agent agents subagent review reviewer act following thread user model
session project work working done read write test tests tested pr prs repo commit branch head round reviews
instructions instruction context message messages output result results summary report final answer step steps
https http www com github md json txt py ts js tsx home worktrees t3 t3code tmp
""".split()) | {Path.home().name.lower()}


_ASSIGNED_SECRET = re.compile(
    r"(?i)\b(password|passwd|passphrase|pwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key|"
    r"client[_-]?secret|auth(?:orization)?|bearer|cookie|session[_-]?id)\b(\s*[:=]\s*|\s+is\s+)"
    r"((?:(?:Bearer|Basic|Token)\s+)?(?:\"[^\"]{4,}\"|'[^']{4,}'|[^\s,;]{6,}))"
)
_PEM = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)
_HEX = re.compile(r"\b[0-9a-fA-F]{32,}\b")


def redact(text: str) -> str:
    """Remove likely secrets before text leaves the machine (titles and topic names)."""
    text = _PEM.sub("[redacted key]", text)
    text = _ASSIGNED_SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}[redacted]", text)
    text = _SECRET.sub("[redacted]", text)
    return _HEX.sub("[redacted]", text)


def ctfidf_keywords(docs: list[str], top: int = 6) -> list[list[str]]:
    """Class-based TF-IDF: one doc per cluster → distinctive words for each cluster."""
    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer

    if not docs:
        return []
    import warnings

    warnings.filterwarnings("ignore", message="Your stop_words may be inconsistent")
    try:
        vec = CountVectorizer(token_pattern=r"(?u)\b[^\W\d_][^\W\d_-]*(?:-[^\W\d_]+)*\b", lowercase=True,
                              stop_words=list(STOP), max_features=40000, ngram_range=(1, 2), min_df=1)
        m = vec.fit_transform(docs)
    except ValueError:
        return [[] for _ in docs]
    tf = m.multiply(1 / np.maximum(m.sum(axis=1), 1)).tocsr()
    avg = m.sum(axis=0).A1 / max(len(docs), 1)
    idf = np.log(1 + (avg.mean() / np.maximum(avg, 1e-9)))
    scores = tf.multiply(idf).tocsr()
    vocab = np.array(vec.get_feature_names_out())
    out = []
    for i in range(scores.shape[0]):
        row = scores.getrow(i)
        if row.nnz == 0:
            out.append([])
            continue
        idx = row.indices[np.argsort(-row.data)][: top * 3]
        words: list[str] = []
        for w in vocab[idx]:
            if len(w) < 3 or any(w in x or x in w for x in words):
                continue
            words.append(w)
            if len(words) >= top:
                break
        out.append(words)
    return out


class Labeler:
    def __init__(self, cfg: Config, conn: sqlite3.Connection):
        self.cfg = cfg
        self.conn = conn
        self.key = cfg.openai_key() if cfg.labels.backend == "openai" else None
        self.client = httpx.Client(timeout=120) if self.key else None
        self.calls = 0

    def close(self) -> None:
        if self.client:
            self.client.close()

    @staticmethod
    def signature(level: int, member_ids: list[str]) -> str:
        h = hashlib.blake2b(digest_size=12)
        h.update(f"v2:{level}".encode())
        for m in sorted(member_ids):
            h.update(m.encode())
        return h.hexdigest()

    def cached(self, sig: str) -> str | None:
        row = self.conn.execute("SELECT label FROM label_cache WHERE signature=?", (sig,)).fetchone()
        return row[0] if row else None

    def store(self, sig: str, label: str) -> None:
        self.conn.execute(
            "INSERT INTO label_cache(signature, label, created_at) VALUES (?,?,?) "
            "ON CONFLICT(signature) DO UPDATE SET label=excluded.label, created_at=excluded.created_at",
            (sig, label, time.time()),
        )

    def label_groups(self, groups: list[dict], kind: str) -> dict:
        """groups: [{id, sig, titles: [..], keywords: [..], parent: str|None}] → {id: label}.

        ``kind`` is "topic" (a cluster of whole sessions) or "subtopic" (turns inside one session).
        """
        result: dict = {}
        todo = []
        for g in groups:
            hit = self.cached(g["sig"])
            if hit:
                result[g["id"]] = hit
            else:
                todo.append(g)
        if not todo:
            return result
        if self.client is None:
            for g in todo:
                result[g["id"]] = fallback_label(g)
            return result
        from concurrent.futures import ThreadPoolExecutor

        batches = [todo[i:i + 25] for i in range(0, len(todo), 25)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            answers = list(pool.map(lambda b: self._ask(b, kind), batches))
        for batch, labels in zip(batches, answers):
            for g in batch:
                lab = (labels.get(str(g["id"])) or "").strip().strip('"')
                if not lab:
                    lab = fallback_label(g)
                else:
                    self.store(g["sig"], lab)
                result[g["id"]] = lab
        return result

    def _ask(self, batch: list[dict], kind: str) -> dict:
        lines = []
        for g in batch:
            titles = "; ".join(redact(t)[:140] for t in g["titles"][:10])
            kw = redact(", ".join(g["keywords"][:6]))
            kids = g.get("children") or []
            inside = f' (inside "{redact(g["parent"])}")' if g.get("parent") else ""
            if kids:
                sub = redact("; ".join(f"{name} ({n})" for name, n in kids))
                lines.append(f'{g["id"]}{inside}: contains sub-topics [{sub}] | example sessions: {titles}')
            else:
                lines.append(f'{g["id"]}{inside}: keywords [{kw}] | example sessions: {titles}')
        if kind == "topic":
            ask = ("Each numbered group below is a cluster of AI coding-agent sessions (conversations between a "
                   "developer and AI agents). Name each group in 2 to 5 words. If a group lists sub-topics, give "
                   "an umbrella name that covers all of them (broader than any single sub-topic and different "
                   "from each sub-topic's name), usually the product, project or area they share. Otherwise name "
                   "the specific shared task or subject. Use concrete nouns. No quotes, no trailing punctuation.")
        elif kind == "narrower":
            ask = ("Each numbered group below is a sub-topic of the parent topic shown in parentheses, and it "
                   "currently has the same name as that parent. Name what this sub-topic specifically covers, in "
                   "2 to 6 words: narrower than the parent and different from it (a specific feature, ticket, "
                   "component or task from its example sessions). No quotes.")
        elif kind == "distinct":
            shared = redact(batch[0].get("shared", ""))
            ask = (f'All numbered groups below were named "{shared}". Rename each one in 2 to 6 words so that '
                   "every group gets a different name that says what makes it different from the others "
                   "(the specific feature, ticket, PR, component or task in its example sessions). No quotes.")
        else:
            ask = ("Each numbered group below is a set of turns inside one AI agent session. Name what each group "
                   "of turns is about in 2 to 6 words. Concrete, no quotes.")
        prompt = ask + '\nReturn only JSON mapping group number to name, e.g. {"12": "Hebrew TTS model research"}.\n\n' \
            + "\n".join(lines)
        body = {
            "model": self.cfg.labels.openai_model,
            "reasoning": {"effort": "low"},
            "text": {"format": {"type": "json_object"}},
            "input": [{"role": "user", "content": prompt}],
        }
        for attempt in range(4):
            try:
                r = self.client.post("https://api.openai.com/v1/responses", json=body,
                                     headers={"Authorization": f"Bearer {self.key}"})
                self.calls += 1
                if r.status_code == 200:
                    d = r.json()
                    text = "".join(c.get("text", "") for o in d.get("output", []) if o.get("type") == "message"
                                   for c in o.get("content", []))
                    parsed = orjson.loads(text)
                    return {str(k): str(v) for k, v in parsed.items()} if isinstance(parsed, dict) else {}
                if r.status_code in (429, 500, 502, 503):
                    time.sleep(2 ** attempt)
                    continue
                log.warning("label request failed %s: %s", r.status_code, r.text[:200])
                return {}
            except (httpx.HTTPError, orjson.JSONDecodeError) as exc:
                log.warning("label request error: %s", exc)
                time.sleep(2 ** attempt)
        return {}


def fallback_label(g: dict) -> str:
    kw = g.get("keywords") or []
    if kw:
        return " · ".join(kw[:3])
    t = (g.get("titles") or [""])[0]
    return t[:40] or "Misc"
