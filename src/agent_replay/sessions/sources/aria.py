"""Aria, the voice assistant: ``~/.local/share/aria/conversations/*.jsonl``.

Each line is a fragment of live transcription (a few words) with ``role``, ``text``,
``event_id`` (``<conversationId>:event_…``) and a timestamp. Contiguous fragments of the
same speaker are joined into one utterance. Older files hold whole utterances without
an ``event_id``.

Work Aria hands to Hermes lives in ``hermes-work-state.json``, which is rewritten in
place. The exporter appends every new snapshot version to ``aria/hermes-work.jsonl`` and
records which conversation it came from; that conversation's parse merges the requests
into its timeline. Unmatched work goes to the ``aria:hermes-work`` session.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import orjson

from ..archive import MirrorRoot
from ..model import Msg, parse_ts
from .base import ExportContext, ParseJob, Source, home

SRC = "aria"
DATA = home(".local", "share", "aria")
CONVERSATIONS = DATA / "conversations"
HERMES_STATE = DATA / "hermes-work-state.json"
HERMES_REL = f"{SRC}/hermes-work.jsonl"
HERMES_SESSION = f"{SRC}:hermes-work"
HERMES_RESULTS = DATA / "hermes-work-state.json.results"  # brotli-compressed answers
RESULTS_REL = f"{SRC}/hermes-results"
RESULT_MAP_REL = f"{SRC}/hermes-results.json"  # WorkId → result file name
GAP_SECONDS = 8.0  # a pause this long between fragments starts a new utterance
STATES = {1: "queued", 2: "finished", 3: "stopped", 4: "failed", 5: "detached"}
_CONV_RE = re.compile(r"([0-9a-f]{32})$")
_WAKE_RE = re.compile(r"^\W*(?:\[[^\]]*\]\W*)*(?:(?:hey|hi|hello|ok|okay|yo)\W+)*(?:ar[iy]a|ari)\b\W*", re.I)


def conversation_id(stem: str) -> str:
    m = _CONV_RE.search(stem)
    return m.group(1) if m else stem


def _hash(obj) -> str:
    return hashlib.blake2b(orjson.dumps(obj, option=orjson.OPT_SORT_KEYS), digest_size=10).hexdigest()


class AriaSource(Source):
    name = SRC
    label = "Aria"
    parser_version = 2
    incremental = False  # fragments join across appends; files are small

    def mirror_roots(self) -> list[MirrorRoot]:
        return [
            MirrorRoot(SRC, CONVERSATIONS, f"{SRC}/conversations", include=lambda rel: rel.endswith(".jsonl")),
            MirrorRoot(SRC, HERMES_RESULTS, RESULTS_REL, include=lambda rel: rel.endswith(".br")),
        ]

    def watch_paths(self) -> list[Path]:
        return [CONVERSATIONS, HERMES_STATE, HERMES_RESULTS]

    def handles(self, rel: str) -> bool:
        return rel.startswith(SRC + "/") and rel.endswith(".jsonl")

    # -- export: Hermes work -----------------------------------------------------------
    def export(self, ctx: ExportContext) -> list[str]:
        try:
            st_ = HERMES_STATE.stat()
        except OSError:
            return []
        sig = f"{st_.st_size}:{st_.st_mtime_ns}"
        changed = self._export_result_map(ctx, sig)
        if ctx.get_cursor(SRC, "hermes_sig") == sig and not ctx.full:
            return changed
        try:
            state = orjson.loads(HERMES_STATE.read_bytes())
        except (OSError, orjson.JSONDecodeError):
            return changed
        cur = orjson.loads(ctx.get_cursor(SRC, "hermes") or "{}")
        if not cur and ctx.archive.path(HERMES_REL).exists():
            cur = self._state_from_archive(ctx.archive.path(HERMES_REL))
        seen: dict = cur.setdefault("seen", {})
        convs: dict = cur.setdefault("conv", {})
        ranges = None
        out, touched = [], set()
        for snap in state.get("Snapshots") or []:
            wid = snap.get("WorkId") if isinstance(snap, dict) else None
            if not wid:
                continue
            h = _hash(snap)
            if seen.get(wid) == h:
                continue
            if wid not in convs:
                if ranges is None:
                    ranges = self._conversation_ranges()
                convs[wid] = self._match_conversation(snap, ranges)
            seen[wid] = h
            conv = convs[wid]
            out.append(orjson.dumps({"rec": "work", "conv": conv, "selected_session": state.get("SelectedSessionId"),
                                     "result_file": (state.get("ResultFiles") or {}).get(wid), "s": snap}) + b"\n")
            if conv:
                touched.add(conv)
        if out:
            ctx.archive.write_export(SRC, HERMES_REL, str(HERMES_STATE), b"".join(out), append=True)
            # Conversations that gained Hermes work are parsed again so the requests join their timeline.
            for conv in touched:
                ctx.conn.execute(
                    "UPDATE archive_files SET index_generation = index_generation + 1 "
                    "WHERE source=? AND path LIKE ? ESCAPE '\\'",
                    (SRC, f"{SRC}/conversations/%{conv}.jsonl"),
                )
        ctx.set_cursor(SRC, "hermes", orjson.dumps(cur).decode())
        ctx.set_cursor(SRC, "hermes_sig", sig)
        return changed + ([HERMES_REL] if out else [])

    def _export_result_map(self, ctx: ExportContext, sig: str) -> list[str]:
        """Archive WorkId → answer-file names, keeping every mapping ever seen."""
        if ctx.get_cursor(SRC, "results_sig") == sig and ctx.archive.path(RESULT_MAP_REL).exists() and not ctx.full:
            return []
        try:
            results = orjson.loads(HERMES_STATE.read_bytes()).get("ResultFiles") or {}
        except (OSError, orjson.JSONDecodeError, AttributeError):
            return []
        ctx.set_cursor(SRC, "results_sig", sig)
        if not isinstance(results, dict) or not results:
            return []
        known = {}
        if ctx.archive.path(RESULT_MAP_REL).exists():
            try:
                known = orjson.loads(ctx.archive.path(RESULT_MAP_REL).read_bytes())
            except orjson.JSONDecodeError:
                known = {}
        merged = {**known, **results}
        if merged == known:
            return []
        ctx.archive.write_export(SRC, RESULT_MAP_REL, str(HERMES_STATE),
                                 orjson.dumps(merged, option=orjson.OPT_SORT_KEYS), append=False)
        # Conversations (and the unmatched-work session) pick up the new answers.
        ctx.conn.execute(
            "UPDATE archive_files SET index_generation = index_generation + 1 "
            "WHERE source=? AND (path LIKE ? OR path=?)",
            (SRC, f"{SRC}/conversations/%", HERMES_REL),
        )
        return [RESULT_MAP_REL]

    @staticmethod
    def _state_from_archive(path: Path) -> dict:
        cur: dict = {"seen": {}, "conv": {}}
        for line in path.read_bytes().splitlines():
            try:
                d = orjson.loads(line)
            except orjson.JSONDecodeError:
                continue
            wid = (d.get("s") or {}).get("WorkId")
            if wid:
                cur["seen"][wid] = _hash(d["s"])
                cur["conv"][wid] = d.get("conv")
        return cur

    @staticmethod
    def _conversation_ranges() -> list[tuple[float, float, str]]:
        out = []
        for f in CONVERSATIONS.glob("*.jsonl"):
            try:
                lines = f.read_bytes().splitlines()
            except OSError:
                continue
            stamps = []
            for line in (lines[:1] + lines[-1:]) if lines else []:
                try:
                    stamps.append(parse_ts(orjson.loads(line).get("timestamp")))
                except orjson.JSONDecodeError:
                    continue
            stamps = [s for s in stamps if s]
            if stamps:
                out.append((min(stamps), max(stamps), conversation_id(f.stem)))
        return sorted(out)

    @staticmethod
    def _match_conversation(snap: dict, ranges) -> str | None:
        ctx = snap.get("Context")
        if isinstance(ctx, str) and ctx.startswith("{"):
            try:
                hist = orjson.loads(ctx).get("history") or []
            except orjson.JSONDecodeError:
                hist = []
            for item in hist:
                hid = (item or {}).get("Id") or ""
                if ":" in hid:
                    cid = hid.split(":", 1)[0]
                    if any(c == cid for _, _, c in ranges):
                        return cid
                    break
        started = parse_ts(snap.get("StartedAtUtc"))
        if started is None:
            return None
        hits = [c for lo, hi, c in ranges if lo - 5 <= started <= hi + 120]
        return hits[-1] if hits else None

    # -- parse -------------------------------------------------------------------------
    def parse(self, job: ParseJob) -> None:
        if job.rel == HERMES_REL:
            self._parse_hermes(job)
        elif job.rel.startswith(f"{SRC}/conversations/"):
            self._parse_conversation(job)

    def _parse_conversation(self, job: ParseJob) -> None:
        stem = job.rel.rsplit("/", 1)[1][: -len(".jsonl")]
        conv = conversation_id(stem)
        sid = f"{SRC}:{conv}"
        job.session(sid, SRC, harness="Aria (voice)", origin="human", provider="openai", root_id=sid,
                    archive_path=job.rel, conversation_file=stem, native_id=conv)
        items: list[tuple[float | None, int, Msg]] = []
        group = None

        def flush():
            if group is None:
                return
            text = "".join(group["texts"]).strip()
            if text:
                ref = job.ref(group["offset"], group["end"] - group["offset"])
                if group["role"] == "user":
                    m = Msg("user", text, group["nid"], ts=group["ts"], author_kind="human", author="human (voice)",
                            raw_ref=ref)
                else:
                    m = Msg("output", text, group["nid"], ts=group["ts"], author_kind="model", author="Aria",
                            provider="openai", raw_ref=ref)
                items.append((group["ts"], len(items), m))

        last_ts = None
        for offset, length, d in job.json_lines():
            role = d.get("role")
            if role not in ("user", "assistant"):
                continue
            ts = parse_ts(d.get("timestamp"))
            eid = d.get("event_id")
            joinable = (
                group is not None and eid and group["eid"] and group["role"] == role
                and (ts is None or last_ts is None or ts - last_ts <= GAP_SECONDS)
            )
            if joinable:
                group["texts"].append(d.get("text") or "")
                group["end"] = offset + length
            else:
                flush()
                group = {"role": role, "texts": [d.get("text") or ""], "nid": eid or f"o{offset}", "eid": bool(eid),
                         "ts": ts, "offset": offset, "end": offset + length}
            if ts is not None:
                last_ts = ts
        flush()
        for m in self._hermes_messages(job, conv):
            items.append((m.ts, len(items), m))
        title = next((m.text for _, _, m in items if m.kind == "user" and len(_WAKE_RE.sub("", m.text).split()) >= 3),
                     None)
        if title:
            job.session(sid, SRC, title=title, title_rank=1)
        for _, _, m in sorted(items, key=lambda x: (x[0] is None, x[0] or 0, x[1])):
            job.message(sid, m)

    def _hermes_messages(self, job: ParseJob, conv: str) -> list[Msg]:
        path = job.indexer.archive.path(HERMES_REL)
        if not path.exists():
            return []
        works: dict[str, tuple[dict, str]] = {}
        offset = 0
        for line in path.read_bytes().split(b"\n"):
            length = len(line)
            if line.strip():
                try:
                    d = orjson.loads(line)
                except orjson.JSONDecodeError:
                    d = None
                if isinstance(d, dict) and d.get("conv") == conv and (d.get("s") or {}).get("WorkId"):
                    works[d["s"]["WorkId"]] = (d, f"{HERMES_REL}:{offset}:{length}")
            offset += length + 1
        out: list[Msg] = []
        answers = _ResultReader(job.indexer.archive)
        for d, ref in works.values():
            out += work_messages(d["s"], ref, answers.text(d["s"]["WorkId"]))
        return out

    def _parse_hermes(self, job: ParseJob) -> None:
        works: dict[str, tuple[dict, str]] = {}
        for offset, length, d in job.json_lines():
            s = d.get("s") or {}
            if s.get("WorkId") and not d.get("conv"):
                works[s["WorkId"]] = (s, job.ref(offset, length))
        if not works:
            return
        job.session(HERMES_SESSION, SRC, title="Aria → Hermes delegated work", title_rank=2,
                    harness="Aria (voice)", origin="model", provider="openai", root_id=HERMES_SESSION)
        msgs = []
        answers = _ResultReader(job.indexer.archive)
        for s, ref in works.values():
            msgs += work_messages(s, ref, answers.text(s["WorkId"]))
        for m in sorted(msgs, key=lambda m: m.ts or 0):
            job.message(HERMES_SESSION, m)


class _ResultReader:
    """Hermes answers, read from the archived brotli files."""

    def __init__(self, archive):
        self.archive = archive
        path = archive.path(RESULT_MAP_REL)
        try:
            self.files = orjson.loads(path.read_bytes()) if path.exists() else {}
        except orjson.JSONDecodeError:
            self.files = {}

    def text(self, work_id: str) -> str:
        name = self.files.get(work_id)
        if not name or "/" in name:
            return ""
        path = self.archive.path(f"{RESULTS_REL}/{name}")
        if not path.is_file():
            return ""
        try:
            import brotli

            return brotli.decompress(path.read_bytes()).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - a damaged file must not break the conversation
            return ""


def work_messages(s: dict, ref: str, answer: str = "") -> list[Msg]:
    """One Hermes work item: Aria's request (agent out) and Hermes's answer or how it ended."""
    wid = s["WorkId"]
    started = parse_ts(s.get("StartedAtUtc"))
    out = [Msg("agent", s.get("Request") or "", f"hermes:{wid}", ts=started, author_kind="model", author="Aria",
               provider="openai", recipient="Hermes", direction="out", tool="hermes", raw_ref=ref)]
    ended = parse_ts(s.get("CompletedAtUtc") or s.get("UpdatedAtUtc"))
    result = s.get("Result") or answer or ""
    if result.strip():
        out.append(Msg("agent", result, f"hermes:{wid}:result", ts=ended, author_kind="model", author="Hermes",
                       direction="reply", tool="hermes", raw_ref=ref))
    elif s.get("State") in STATES and s.get("State") != 1:
        label = STATES[s["State"]]
        out.append(Msg("event", f"Hermes work {label}: {s.get('LastAction') or ''}".strip(), f"hermes:{wid}:end",
                       ts=ended, author_kind="program", author="Hermes", tool="hermes", raw_ref=ref))
    return out
