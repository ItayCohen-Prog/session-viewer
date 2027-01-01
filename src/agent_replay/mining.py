"""Observable signals in indexed events. A hit is not a verdict on task success."""

from __future__ import annotations

import re
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field, replace

from .index import Index, diagnostic_text, excerpt, model_names
from .models import Selection
from .sessions.segmenter import is_prompt
from .taxonomy import FailureCategory as Category

_API = re.compile(
    r"\bAPI error\b|\brate limit(?:ed| exceeded)|\bstatus(?: code)? [45]\d\d\b|^(?:runtime\.)?error(?:$|:)",
    re.I,
)
_ABORT = re.compile(
    r"Turn aborted|Request interrupted|^run_interrupt_(?:request|result)\b"
    r"|(?:Turn ended \(|^Run )(?:failed|error|cancel|interrupted|declined|aborted|expired|timed_out)",
    re.I,
)
# Only clear corrections. The suggest command casts a wider net because a model reads each case.
_CORRECTION = re.compile(
    r"\b(?:that(?:'s| is) wrong|not what i (?:asked|meant|wanted)|i (?:already |just )?(?:told|asked) you|"
    r"i already (?:said|approved|answered)|why (?:are|did|do) you (?:\w+ )?(?:ask|stop)\w*|stop asking|"
    r"you (?:missed|forgot|ignored|broke)|try again|incorrect|do(?:es)? not work|do(?:es)?n'?t work|"
    r"still (?:broken|failing|wrong)|undo that)\b|\bwrong[,.]",
    re.I,
)
_TEST = re.compile(
    r"\bAssertionError\b|\b[1-9]\d* (?:tests? )?failed\b"
    r"|^(?:\[(?:error|failed|cancelled|canceled|exit -?\d+)\][ \t]+)?"
    r"(?:FAILED\s+\S+::|FAIL\s+\S+\.(?:test|spec)\.|FAILED \((?:failures|errors)=[1-9]|--- FAIL:|test result: FAILED)",
    re.I | re.M,
)
_PERMISSION = ("permission denied", "operation not permitted", "eacces", "not authorized")
_MISSING = ("does not exist", "no such file", "enoent", "file not found", "cannot find", "not found:")
_TOOL_MARKERS = ("exit", "error", "traceback", "npm ", "command failed", "[fail", "[cancel")
_TOOL = re.compile(
    r"^\[(?:exit -?[1-9]\d*|error|failed|cancelled|canceled)\]|^(?:error:(?!\s*\(none\))|traceback \(most recent call last\)|npm (?:ERR!|error)\b|command failed)"
    r"|\b(?:exited with (?:status|code)|exit[_ ]?code|exit status)[\"':= ]+-?[1-9]\d*\b",
    re.I | re.M,
)


_TRIGGERS = {
    Category.API_ERROR: _API,
    Category.TURN_ABORTED: _ABORT,
    Category.TEST_FAILURE: _TEST,
    Category.TOOL_ERROR: _TOOL,
    Category.CONTEXT_PRESSURE: re.compile(
        r"(?:conversation|context) compacted|^(?:context-)?compaction", re.I
    ),
    Category.PERMISSION_DENIED: re.compile("|".join(_PERMISSION), re.I),
    Category.MISSING_PATH: re.compile("|".join(_MISSING), re.I),
    Category.USER_CORRECTION: _CORRECTION,
}


def _snippet(masked: str, category: Category) -> str:
    # Locate the trigger on the masked text. Raw offsets can shift during redaction.
    trigger = _TRIGGERS[category].search(masked)
    start = max(0, trigger.start() - 48) if trigger and len(masked) > 240 else 0
    clean = ("…" if start else "") + " ".join(masked[start:].split())
    return (clean if len(clean) <= 240 else clean[:239] + "…") or "Tool reported an error"


@dataclass(frozen=True)
class FailureHit:
    session_id: str
    category: Category
    evidence: str
    seq: int
    kind: str
    prompt_seq: int | None
    model: str | None = None


@dataclass
class SessionFailures:
    session_id: str
    title: str
    source: str
    hits: list[FailureHit] = field(default_factory=list)
    project: str = ""


@dataclass
class FailureReport:
    sessions_scanned: int
    sessions_with_failures: int
    by_category: dict[str, int]
    sessions: list[SessionFailures]
    hit_counts: dict[str, int] = field(default_factory=dict)
    selection: Selection | None = None
    hits_out_of_scope: int = 0

    def summary(self) -> dict:
        return dict(
            sessions_scanned=self.sessions_scanned,
            sessions_with_failures=self.sessions_with_failures,
            by_category=self.by_category,
            hit_counts=self.hit_counts,
            hits_out_of_scope=self.hits_out_of_scope,
            models=self.selection.describe() if self.selection else None,
        )

    def load_evidence(
        self,
        index: Index,
        *,
        limit: int | None = None,
        offset: int = 0,
        category: Category | None = None,
        hits_per_session: int | None = None,
    ) -> None:
        """Resolve excerpts for the visible page only, inside the original read transaction."""
        sessions = self.sessions
        if category:
            sessions = [s for s in sessions if any(h.category == category for h in s.hits)]
        for session in sessions[offset : offset + limit if limit is not None else None]:
            session.hits = _with_evidence(index, session.hits, category, hits_per_session)

    def page(self, limit: int, offset: int = 0, category: Category | None = None) -> dict:
        sessions = self.sessions
        if category:
            sessions = [s for s in sessions if any(h.category == category for h in s.hits)]
        items = []
        for session in sessions[offset : offset + limit]:
            hits = [h for h in session.hits if not category or h.category == category]
            items.append(
                dict(
                    session_id=session.session_id,
                    title=session.title,
                    source=session.source,
                    project=session.project,
                    hits=[asdict(h) for h in hits[:12]],
                    hit_count=len(hits),
                )
            )
        return {**self.summary(), "sessions": items, "matching": len(sessions)}


def _with_evidence(index, hits, category=None, limit=None):
    # Cache entries contain signal locations only. Do not mutate shared hit lists.
    result = list(hits)
    messages = {}
    models = {}
    for i, hit in enumerate(hits):
        if category and hit.category != category:
            continue
        if limit is not None:
            if not limit:
                break
            limit -= 1
        if hit.prompt_seq is not None and hit.prompt_seq not in models:
            models[hit.prompt_seq] = index.turn_model(hit.session_id, hit.prompt_seq)
        hit = replace(hit, model=models.get(hit.prompt_seq))
        if hit.evidence:
            result[i] = hit
            continue
        if hit.seq not in messages:
            messages[hit.seq] = index.masked_message(hit.session_id, hit.seq, hit.kind)
        result[i] = replace(hit, evidence=_snippet(messages[hit.seq], hit.category))
    return result


# The client handles these itself, so no answer follows. Custom commands do get one.
CLIENT_COMMAND = re.compile(
    r"\s*(?:<command-name>\s*)?/(?:clear|config|context|cost|effort|exit|fast|help|login|logout|mcp|memory|model"
    r"|new|permissions|quit|resume|status|theme|usage)(?=\s|<|$)"
)


def _scan(index: Index, row) -> list[FailureHit]:
    session_id = row["id"]
    records_answers = not row["prompts_only"]
    hits = []
    prompt = None
    answered = False
    for row in index.messages(session_id):
        kind, text, seq = row["kind"], row["text"] or "", row["seq"]
        categories = []
        if kind == "tool_result":
            text = diagnostic_text(text, row["tool"])
        lower = text.lower()
        if kind in ("user", "agent"):
            if kind == "user" and CLIENT_COMMAND.match(text):
                continue
            if not is_prompt(row):
                prompt, answered = None, False
                continue
            # A correction is evidence about the preceding attempt.
            if kind == "user" and prompt is not None and _CORRECTION.search(text):
                hits.append(FailureHit(session_id, Category.USER_CORRECTION, "", seq, kind, prompt))
            prompt, prompt_kind, answered = seq, kind, False
        elif kind == "output" and row["final"]:
            answered = True
        elif kind == "event":
            # Keep typed provider events detectable even with custom display titles.
            event = row["tool"]
            if event == "missing_prompt":
                prompt, answered = None, False
            if event in {"runtime.error", "error"} or _API.search(text):
                categories.append(Category.API_ERROR)
            if event in {"run_interrupt_request", "run_interrupt_result", "run_status"} or _ABORT.search(
                text
            ):
                # Older indexes can still mark progress before a stop as
                # final. A later answer in the same turn can supersede it.
                answered = False
                categories.append(Category.TURN_ABORTED)
            if (
                event in {"compaction", "context-compaction"}
                or lower.partition(":")[0] in {"compaction", "context-compaction"}
                or "conversation compacted" in lower
                or "context compacted" in lower
            ):
                categories.append(Category.CONTEXT_PRESSURE)
        elif kind == "tool_result":
            # Most tool output is successful. Avoid regex passes over large clean logs.
            if ("fail" in lower or "assertionerror" in lower) and _TEST.search(text):
                categories.append(Category.TEST_FAILURE)
            if any(term in lower for term in _PERMISSION):
                categories.append(Category.PERMISSION_DENIED)
            if any(term in lower for term in _MISSING):
                categories.append(Category.MISSING_PATH)
            if row["tool"] == "error" or (
                any(term in lower for term in _TOOL_MARKERS) and _TOOL.search(text)
            ):
                categories.append(Category.TOOL_ERROR)
        if categories:
            hits.extend(FailureHit(session_id, cat, "", seq, kind, prompt) for cat in categories)
    if records_answers and prompt is not None and not answered:
        hits.append(
            FailureHit(
                session_id,
                Category.INCOMPLETE,
                "No final answer after the last prompt",
                prompt,
                prompt_kind,
                prompt,
            )
        )
    return hits


def mine_session(index: Index, session_id: str, *, evidence: bool = True) -> list[FailureHit]:
    row = index.session(session_id)
    if row is None:
        raise KeyError(session_id)
    hits = _scan(index, row)
    return _with_evidence(index, hits) if evidence else hits


class SignalCache:
    """A bounded cache for long-lived clients. No index handles or transcript files."""

    def __init__(self):
        from threading import Lock

        self.lock = Lock()
        self.entries = OrderedDict()

    def hits(self, index, row):
        stat = index.path.stat()
        key = (
            stat.st_dev,
            stat.st_ino,
            row["id"],
            row["content_version"],
            row["updated_at"],
            row["n_messages"],
            row["prompts_only"],
        )
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return self.entries[key]
        hits = _scan(index, row)
        if len(hits) <= 100:
            with self.lock:
                self.entries[key] = hits
                if len(self.entries) > 2048:
                    self.entries.popitem(last=False)
        return hits


def _in_scope(index: Index, row, hits: list[FailureHit], selection: Selection | None):
    """A session can switch models. Count only the turns that a model in scope answered."""
    if not selection or not hits or all(map(selection.includes, model_names(row) or [None])):
        return hits
    turns = {h.prompt_seq for h in hits if h.prompt_seq is not None}
    kept = {seq for seq in turns if selection.includes(index.turn_model(row["id"], seq))}
    return [h for h in hits if h.prompt_seq in kept]


def session_page(
    index: Index,
    cache: SignalCache,
    session_id: str,
    category: Category | None,
    offset: int,
    limit: int,
    selection: Selection | None = None,
) -> dict:
    row = index.session(session_id)
    if row is None:
        raise KeyError(session_id)
    hits = _in_scope(index, row, cache.hits(index, row), selection)
    if category:
        hits = [hit for hit in hits if hit.category == category]
    page = _with_evidence(index, hits[offset : offset + limit])
    return {"hits": [asdict(hit) for hit in page], "hit_count": len(hits), "offset": offset}


def mine_index(
    index: Index,
    *,
    source=None,
    project=None,
    category=None,
    limit=None,
    cache: SignalCache | None = None,
    evidence: bool = True,
    selection: Selection | None = None,
) -> FailureReport:
    rows = index.visible_sessions(source, project, limit, selection)
    sessions = []
    affected, totals = Counter(), Counter()
    left_out = 0
    for row in rows:
        hits = cache.hits(index, row) if cache else _scan(index, row)
        if category:
            hits = [h for h in hits if h.category == category]
        found, hits = len(hits), _in_scope(index, row, hits, selection)
        left_out += found - len(hits)
        if hits:
            counts = Counter(h.category.value for h in hits)
            affected.update(counts.keys())
            totals.update(counts)
            sessions.append(
                SessionFailures(
                    row["id"],
                    excerpt(row["title"]) or "(untitled)",
                    row["source"],
                    hits,
                    excerpt(row["project"]),
                )
            )
    sessions.sort(key=lambda s: -len(s.hits))
    report = FailureReport(
        len(rows),
        len(sessions),
        dict(affected.most_common()),
        sessions,
        dict(totals),
        selection,
        left_out,
    )
    if evidence:
        report.load_evidence(index)
    return report
