"""Embedding backends (local llama.cpp or OpenAI) and the pending-work loop."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
import time

import httpx
import numpy as np

from . import embed_service, pressure
from .config import Config

log = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    pass


class EmbeddingPaused(EmbeddingError):
    """Other programs need the GPU or memory; embedding resumes once they don't."""

    sessions_done = 0  # sessions embed_pending finished before the pause


def embedding_tag(cfg: Config) -> str:
    """Identity of everything that shapes a vector. Stored with each embedding; when it
    changes (other model, instruction, truncation or dimensions) everything is re-embedded
    and vectors from the old setting are never mixed with new ones."""
    e = cfg.embedding
    if e.backend == "openai":
        return f"openai:{e.openai_model}:{e.openai_dimensions}"
    h = hashlib.blake2b(f"{e.instruction}|{e.max_input_tokens}".encode(), digest_size=4).hexdigest()
    return f"local:{e.local_model_name}:{e.local_model_file}:{h}"


class Embedder:
    name = "base"
    model = "none"
    # Background work waits for a quiet machine; a search someone is waiting on doesn't.
    background = False

    def __init__(self, cfg: Config):
        self.tag = embedding_tag(cfg)

    def embed_partial(self, texts: list[str]) -> list[np.ndarray | None]:
        """Vectors for each text, or None where embedding failed (left for a later retry)."""
        raise NotImplementedError

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.embed_partial(texts)
        if any(v is None for v in vecs):
            raise EmbeddingError("some texts could not be embedded")
        return np.stack(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    def close(self) -> None:
        pass


def _valid(v: list[float] | None) -> np.ndarray | None:
    """Normalise a vector; reject anything empty, non-finite or degenerate."""
    if not v:
        return None
    a = np.asarray(v, dtype=np.float32)
    if a.ndim != 1 or not np.all(np.isfinite(a)):
        return None
    n = float(np.linalg.norm(a))
    if n < 1e-6:
        return None
    return a / n


class LocalEmbedder(Embedder):
    """Harrier (Qwen3 architecture) on llama.cpp with last-token pooling."""

    name = "local"

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        self.cfg = cfg
        self.model = cfg.embedding.local_model_name
        self.instruction = cfg.embedding.instruction
        # ~3 characters per token for code-heavy text keeps inputs under the batch size.
        self.max_chars = cfg.embedding.max_input_tokens * 3
        self.client = httpx.Client(timeout=300)

    def _post(self, inputs: list[str]) -> list[list[float]]:
        r = self.client.post(embed_service.base_url(self.cfg) + "/v1/embeddings", json={"input": inputs})
        if r.status_code != 200:
            raise EmbeddingError(f"embedding server {r.status_code}: {r.text[:300]}")
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    def _not_running(self, what: str) -> EmbeddingError:
        reason = embed_service.last_error(self.cfg)
        if embed_service.is_pause(reason):
            return EmbeddingPaused(reason.removeprefix(embed_service.PAUSED))
        return EmbeddingError(f"local embedding server {what}" + (f": {reason}" if reason else ""))

    def embed_partial(self, texts: list[str]) -> list[np.ndarray | None]:
        if not embed_service.healthy(self.cfg):
            blocker = pressure.gpu_blocker(starting=True) if self.background else None
            if blocker:
                raise EmbeddingPaused(blocker)
            if not embed_service.ensure_running(self.cfg):
                raise self._not_running("did not start")
        prepared = [self.instruction + t[: self.max_chars] for t in texts]
        out: list[np.ndarray | None] = [None] * len(prepared)
        batch = 16
        for i in range(0, len(prepared), batch):
            chunk = prepared[i:i + batch]
            embed_service.touch(self.cfg)
            try:
                for j, v in enumerate(self._post(chunk)):
                    out[i + j] = _valid(v)
                continue
            except (EmbeddingError, httpx.HTTPError):
                if not embed_service.healthy(self.cfg):
                    raise self._not_running("stopped") from None  # e.g. it gave the GPU back
            # One input was too long for the batch (or the server hiccuped): retry one by
            # one, shrinking an input that keeps failing.
            for j, text in enumerate(chunk):
                t = text
                for _ in range(4):
                    try:
                        out[i + j] = _valid(self._post([t])[0])
                        break
                    except (EmbeddingError, httpx.HTTPError):
                        t = t[: len(t) * 2 // 3]
        return out

    def close(self) -> None:
        self.client.close()


class OpenAIEmbedder(Embedder):
    name = "openai"

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        key = cfg.openai_key()
        if not key:
            raise EmbeddingError("no OpenAI API key (set OPENAI_API_KEY or openai_key_file)")
        self.model = cfg.embedding.openai_model
        self.dimensions = cfg.embedding.openai_dimensions
        self.client = httpx.Client(timeout=120, headers={"Authorization": f"Bearer {key}"})
        self.max_chars = 24_000

    def embed_partial(self, texts: list[str]) -> list[np.ndarray | None]:
        out: list[np.ndarray | None] = []
        for i in range(0, len(texts), 64):
            chunk = [t[: self.max_chars] or " " for t in texts[i:i + 64]]
            r = None
            for attempt in range(5):
                try:
                    r = self.client.post(
                        "https://api.openai.com/v1/embeddings",
                        json={"model": self.model, "input": chunk, "dimensions": self.dimensions},
                    )
                except httpx.HTTPError:
                    r = None
                if r is not None and r.status_code == 200:
                    break
                if r is not None and r.status_code not in (429, 500, 502, 503):
                    log.warning("OpenAI embeddings %s: %s", r.status_code, r.text[:300])
                    break
                time.sleep(2 ** attempt)
            if r is None or r.status_code != 200:
                out.extend([None] * len(chunk))
                continue
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            out.extend(_valid(d["embedding"]) for d in data)
        return out

    def close(self) -> None:
        self.client.close()


def make_embedder(cfg: Config) -> Embedder:
    if cfg.embedding.backend == "openai":
        return OpenAIEmbedder(cfg)
    return LocalEmbedder(cfg)


def model_tag(emb: Embedder) -> str:
    return emb.tag


def embed_pending(
    conn: sqlite3.Connection,
    emb: Embedder,
    quiet_seconds: float = 90,
    stop: threading.Event | None = None,
    batch: int = 64,
    max_rows: int | None = None,
) -> int:
    """Embed segments whose text or embedding settings changed. Returns sessions touched.

    A session that is still being written is embedded once it has been quiet for
    ``quiet_seconds``, so a live conversation isn't re-embedded on every new line. Texts
    that fail to embed stay pending and are retried on a later run.
    """
    tag = model_tag(emb)
    now = time.time()
    rows = conn.execute(
        """SELECT g.id, g.text, g.text_hash, g.session_id FROM segments g
           JOIN sessions s ON s.id = g.session_id
           LEFT JOIN embeddings e ON e.segment_id = g.id
           WHERE (e.segment_id IS NULL OR e.text_hash <> g.text_hash OR e.model <> ?)
             AND coalesce(s.updated_at, 0) < ?
           ORDER BY g.idx = -1 DESC, s.updated_at DESC"""
        + (f" LIMIT {int(max_rows)}" if max_rows else ""),
        (tag, now - quiet_seconds),
    ).fetchall()
    if not rows:
        return 0
    sessions: set[str] = set()
    failed = 0
    dim = None
    for i in range(0, len(rows), batch):
        if stop is not None and stop.is_set():
            break
        chunk = rows[i:i + batch]
        try:
            vecs = emb.embed_partial([r["text"] for r in chunk])
        except EmbeddingPaused as exc:
            exc.sessions_done = len(sessions)  # earlier batches are committed; count them
            raise
        conn.execute("BEGIN IMMEDIATE")
        for r, v in zip(chunk, vecs):
            if v is None or (dim is not None and v.shape[0] != dim):
                failed += 1
                continue
            dim = v.shape[0]
            v16 = v.astype(np.float16)
            conn.execute(
                "INSERT INTO embeddings(segment_id, model, text_hash, dim, vec) VALUES (?,?,?,?,?) "
                "ON CONFLICT(segment_id) DO UPDATE SET model=excluded.model, text_hash=excluded.text_hash, "
                "dim=excluded.dim, vec=excluded.vec",
                (r["id"], tag, r["text_hash"], int(v16.shape[0]), v16.tobytes()),
            )
            sessions.add(r["session_id"])
        conn.execute("COMMIT")
        if i and i % (batch * 20) == 0:
            log.info("embedded %d/%d segments", i, len(rows))
    if failed:
        log.warning("%d segments could not be embedded; they stay pending", failed)
    return len(sessions)


def load_vectors(conn: sqlite3.Connection, tag: str) -> tuple[list[int], np.ndarray]:
    """All vectors made with the current embedding settings."""
    rows = conn.execute("SELECT segment_id, dim, vec FROM embeddings WHERE model=?", (tag,)).fetchall()
    if not rows:
        return [], np.zeros((0, 0), dtype=np.float32)
    dim = max(set(r[1] for r in rows), key=[r[1] for r in rows].count)
    rows = [r for r in rows if r[1] == dim]
    ids = [r[0] for r in rows]
    mat = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float16).reshape(len(rows), dim)
    return ids, mat.astype(np.float32)
