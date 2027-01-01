"""Tiers one and two of diagnosis. Everything here is local, deterministic and free of model calls.

Tier one scores each turn from cheap signals: the user's reaction, instructions the agent cited and
tool behaviour. Tier two removes copies of the same turn, attaches the instruction paragraphs that
were in effect and groups similar incidents, so later analysis reads a few cases instead of an archive.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from urllib.parse import parse_qs

from .analysis.step_02_measure.repeats import Repeat, coverage, measure
from .index import Index, model_names
from .mining import _API, _TEST, _TOOL, _TOOL_MARKERS, CLIENT_COMMAND
from .models import DAY, Selection
from .sessions.segmenter import is_prompt

# A follow-up is evidence of a problem when it corrects, rejects, repeats or escalates.
_PUSHBACK = re.compile(
    r"\b(?:not what i (?:asked|wanted|meant)|i (?:already )?(?:told|said|asked) (?:you|that|to)|that(?:'?s| is) (?:wrong|not)|"
    r"why (?:did|do|are|would|have|is|were|didn'?t|don'?t) (?:you|we|it|your|he|this|that)|you (?:didn'?t|did not|missed|forgot|ignored|broke|"
    r"keep|kept|were supposed|should(?:n'?t| not| have))|(?:stop|quit) (?:\w+ing|it|that|doing)|undo|revert|roll ?back|bring (?:it )?back|"
    r"try again|still (?:broken|failing|not|wrong|doesn'?t|the same)|doesn'?t work|does not work|incorrect|"
    r"wrong|instead of|no need (?:to|for)|don'?t (?:need|ask|want|do|add|run|use)|too (?:long|slow|much)|so long|"
    r"for no reason|unnecessary|without asking|keeps? (?:asking|doing)|hallucinat\w+)\b|^\s*(?:no|nope|stop|wait)\b"
    r"|^\s*(?:לא|למה|תפסיק|עצור)(?:\s|$)",
    re.I,
)
_HARSH = re.compile(
    r"\b(?:fuck\w*|wtf|shit\w*|stupid|ridiculous|idiot|useless|damn|dumb|horrible|annoying)\b", re.I
)
_SOURCE = (
    r"(?:(?:AGENTS|CLAUDE|GEMINI)\.md|cursor rules?|"
    r"(?:the |this |its |[\w-]+['’]s )?(?:project|repo(?:sitory)?|workspace)(?:['’]s)? (?:\w+ )?(?:rules?|instructions?|policy)|"
    r"your (?:own |earlier |original |previous |global |standing |working |project )*(?:rules?|instructions?))"
)
# The agent itself says that an instruction made it stop, ask or do extra work.
_SOURCE_NAME = re.compile(_SOURCE, re.I)
_DEMAND = re.compile(
    r"\b(?:requires?|asks?|says?|calls? for|needs?|prohibits?|forbids?|reserves?|tells?|wants?|bans?|limits?|"
    r"warns?|counts?|rules? out|does(?:n'?t| not) allow|requirements?|authorizes?)\b",
    re.I,
)
_DEFERENCE = re.compile(r"\b(?:per|because of|under|following|as) (?:the |my )?$", re.I)
_ASKING = re.compile(
    r"\b(?:may i|should i|shall i|can i|do you (?:want|approve)|want me to|(?:need|requires?|wait(?:ing)? for) (?:your|an? explicit|fresh|a separate|the user'?s) "
    r"(?:\w+ )?(?:go|go-ahead|approval|permission|decision|ok|okay|yes|confirmation)|before i (?:start|proceed|continue))\b",
    re.I,
)
_GRANT = re.compile(
    r"^\W*(?:yes|yep|yeah|ok(?:ay)?|sure|approved?|allow\w*|go(?: ahead)?|do it|you (?:can|may)|proceed|continue|open|include|correct|run|restore|ship)\b",
    re.I,
)
# The user says the agent should not have needed them.
_NEEDLESS = re.compile(
    r"\b(?:(?:stop|quit|no need for|why (?:are|do|did|would|even)(?: you| we)?(?: even| keep)?) (?:ask(?:ing)?|confirming)\b|"
    r"(?:don'?t|do not|never|no need to|not need to) (?:have to |need to |keep )?ask\b|"
    r"why (?:do|would) you need (?:me|my)|without (?:asking|my (?:approval|permission))|"
    r"you(?:'re| are)? (?:can|may|free to|allowed to) (?:\w+ ){0,4}(?:freely|whatever|anything|on your own|yourself)|"
    r"you (?:already )?(?:have|had|got) (?:my |full |the )?(?:approval|permission|authori[sz]ation|full control|go[- ]ahead)|"
    r"(?:has|have) my (?:approval|permission)|i (?:already|just) (?:approved|allowed|authori[sz]ed|said yes)|yolo)",
    re.I,
)
_UNDO = re.compile(r"\bgit (?:revert|restore|reset|checkout --)\b", re.I)
_WEIGHTS = {
    "pushback": 2.0,
    "harsh": 1.5,
    "shouting": 1.0,
    "needless_question": 3.0,
    "repeated_request": 2.0,
    "interrupted": 1.5,
    "abandoned": 0.5,
    "instruction_cited": 1.0,
    "instruction_gate": 3.0,
    "tool_loop": 1.5,
    "tool_errors": 0.5,
    "failing_tests": 0.5,
    "reverted_edits": 1.0,
}
THRESHOLD = 2.0
UNCITED_FLOOR = 2.0
_QUOTE = re.compile(
    r"\[Assistant quote\]\(t3-citation:[^)]*\)|\[assistant-quote-\d+\]|<assistant_citations>.*?(?:</assistant_citations>|\Z)"
    r"|!?\[[^\]]*\]\(t3-context:[^)]*\)",
    re.S,
)
_NOT_HUMAN = re.compile(
    r"^\s*(?:\[T3 Code:|\[SYSTEM|<task-notification|Delegated task|Coordinator update|From \w+'s review thread)"
)
_WORD = re.compile(r"[^\W_]{3,}")


@dataclass
class Incident:
    session_id: str
    prompt_seq: int
    model: str | None
    project: str
    when: float
    signals: dict[str, int]
    request: str
    answer: str
    feedback: str = ""
    feedback_seq: int | None = None
    cited: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    copies: int = 1
    rules: list[Rule] = field(default_factory=list)
    # Everything loaded in the session, for a preference that no rule covers yet.
    loaded: list[Rule] = field(default_factory=list)
    repeats: list[Repeat] = field(default_factory=list)

    @property
    def measured_impact(self) -> float:
        return max((repeat.priority for repeat in self.repeats), default=0)

    @property
    def score(self) -> float:
        # Repeats of one signal add little. Different kinds of evidence add up.
        impact = self.measured_impact
        return impact + sum(
            _WEIGHTS[k] * (1 + math.log2(n) / 2)
            for k, n in self.signals.items()
            if k != "tool_loop" or not impact
        )

    @property
    def blames_instructions(self) -> bool:
        return bool({"instruction_cited", "instruction_gate"} & self.signals.keys())

    @property
    def noticed(self) -> bool:
        """Someone reacted, or the agent named an instruction. Tool noise alone is a weak lead."""
        quiet = {"tool_loop", "tool_errors", "failing_tests", "reverted_edits", "abandoned"}
        return bool(self.signals.keys() - quiet)

    def facet(self) -> str:
        """The text that describes what went wrong, used only for local similarity."""
        return " ".join([*self.cited, *self.cited, self.feedback[:400], self.answer[-300:]])


@dataclass(frozen=True)
class Rule:
    """One instruction paragraph that was loaded in the session."""

    path: str
    text: str
    heading: str = ""

    @property
    def key(self) -> str:
        return hashlib.sha256(" ".join(self.text.split()).encode()).hexdigest()[:12]


def _shouting(text: str) -> bool:
    words = [w for w in re.findall(r"[A-Za-z]{3,}", text)]
    return len(words) >= 4 and sum(w.isupper() for w in words) / len(words) >= 0.7


def _grams(text: str) -> set[str]:
    clean = " ".join(text.lower().split())[:600]
    return {clean[i : i + 4] for i in range(len(clean) - 3)}


def _similar(a: str, b: str) -> bool:
    x, y = _grams(a), _grams(b)
    return min(len(x), len(y)) >= 16 and len(x & y) / len(x | y) >= 0.45


def _json_string(value: str) -> str:
    try:
        return json.loads(value, strict=False)
    except ValueError:
        return value[1:-1]


def _comment(quote: re.Match) -> str:
    """Drop quoted assistant text but keep what the user wrote about it."""
    text = quote.group()
    if text.startswith("<"):
        found = re.findall(r'"comment": ("(?:[^"\\]|\\.)*")', text)
        return " ".join(_json_string(value) for value in found)
    return " ".join(parse_qs(text.partition("?")[2].removesuffix(")")).get("comment", []))


def _question_reply(text: str) -> str:
    """T3 stores an answered question as JSON. Recover the question and the reply."""
    if not text.lstrip().startswith("{") or "questionTextById" not in text:
        return _QUOTE.sub(_comment, text).strip()
    try:
        data = json.loads(text)
        parts = [str(q) for q in data["questionTextById"].values()]
        answers = data.get("answers") or {}
        parts += [
            a if isinstance(a, str) else json.dumps(a, ensure_ascii=False) for a in answers.values()
        ]
        return " ".join(parts)
    except (ValueError, AttributeError, KeyError):
        return text


def citations(text: str) -> list[str]:
    """Sentences where the agent gives an instruction file as the reason for what it did."""
    found: list[str] = []
    for match in _SOURCE_NAME.finditer(text[:20_000]):
        left = max(text.rfind(mark, 0, match.start()) for mark in (". ", "? ", "! ", "\n")) + 1
        ends = [text.find(mark, match.end()) for mark in (". ", "? ", "! ", "\n")]
        right = min((e for e in ends if e >= 0), default=len(text))
        demand = _DEMAND.search(text[match.end() : min(right, match.end() + 90)])
        if demand or _DEFERENCE.search(text[max(left, match.start() - 24) : match.start()]):
            sentence = " ".join(
                text[max(left, match.start() - 240) : min(right + 1, match.end() + 260)].split()
            )
            if not any(sentence[:60] == other[:60] for other in found):
                found.append(sentence)
    return found


class _Turn:
    def __init__(self, row, earlier):
        self.seq, self.when = row["seq"], row["ts"]
        self.text = _question_reply(row["text"] or "")
        self.human = row["kind"] == "user" and not _NOT_HUMAN.search(self.text)
        self.earlier = earlier
        self.model = None
        self.signals = Counter()
        self.answer, self.final = "", False
        self.cited: list[str] = []
        self.errors: list[str] = []
        self.rows = []

    def cite(self, text: str):
        self.cited.extend(c for c in citations(text) if c not in self.cited)

    def add(self, row):
        self.rows.append(row)
        kind, text = row["kind"], row["text"] or ""
        if row["model"] and row["model"] != "<synthetic>":
            self.model = row["model"]
        if kind == "output":
            self.answer, self.final = text, bool(row["final"])
            self.cite(text)
        elif kind == "thinking":
            self.cite(text)
        elif kind == "tool_call":
            self.signals["reverted_edits"] += bool(_UNDO.search(text))
        elif kind == "tool_result":
            lower = text.lower()
            failed_test = ("fail" in lower or "assertionerror" in lower) and _TEST.search(text)
            if failed_test or (any(mark in lower for mark in _TOOL_MARKERS) and _TOOL.search(text)):
                self.signals["failing_tests" if failed_test else "tool_errors"] += 1
                self.errors.append(text)
        elif kind == "event" and (
            row["tool"] in {"run_interrupt_request", "run_interrupt_result"}
            or re.search(r"interrupted|aborted", text[:200], re.I)
        ):
            self.signals["interrupted"] += 1
        elif kind == "event" and _API.search(text[:400]):
            self.errors.append(text)

    def close(self, following: _Turn | None) -> tuple[str, int | None]:
        # One failed command is ordinary work. Many without recovery are a lead.
        if self.signals["tool_errors"] < 4:
            del self.signals["tool_errors"]
        feedback, seq = "", None
        if following is None:
            self.signals["abandoned"] += not self.final
        elif following.human:
            feedback, seq = following.text, following.seq
            head = feedback[:1200]
            self.signals["pushback"] += bool(_PUSHBACK.search(head))
            self.signals["harsh"] += bool(_HARSH.search(head))
            self.signals["needless_question"] += bool(_NEEDLESS.search(head))
            self.signals["shouting"] += _shouting(head)
            self.signals["repeated_request"] += any(
                _similar(feedback, text) for text in [self.text, *self.earlier[-3:]]
            )
            # A host can fold the agent's question into the user's reply.
            quoted = citations(head)
            if quoted and _ASKING.search(head):
                self.cited = quoted + self.cited
                self.signals["instruction_gate"] += 1
        if self.cited:
            self.signals["instruction_cited"] += 1
            asked = any(_ASKING.search(c) for c in self.cited) or _ASKING.search(self.answer[-800:])
            if asked and feedback and _GRANT.search(feedback):
                self.signals["instruction_gate"] += 1
        self.signals = +self.signals
        return feedback, seq


def _rows(index: Index, session_id: str):
    # Long results matter only at their edges. Never load whole logs.
    return index.conn.execute(
        "SELECT uid, raw_ref, seq, ts, kind, final, tool, direction, author, model, text_len, CASE "
        "WHEN kind='tool_result' AND length(text)>3000 THEN substr(text,1,1500)||char(10)||substr(text,-1500) "
        "ELSE text END AS text "
        "FROM messages WHERE session_id=? AND inherited=0 AND (kind IN "
        "('user','output','thinking','tool_call','tool_result','event') OR (kind='agent' AND direction='in')) "
        "ORDER BY seq, id",
        (session_id,),
    )


def cursor_cli_call_ids(index: Index):
    """Recover pairing from existing Cursor CLI archives without reindexing them."""

    @lru_cache(maxsize=2)
    def record(ref):
        return index.raw_record(ref, max_bytes=2_000_000)

    def identifier(row):
        ref = row["raw_ref"]
        if not ref:
            return None
        data = record(ref)
        parts = data.get("content") if isinstance(data, dict) else None
        ordinal = row["uid"].rsplit(":", 1)[-1]
        if isinstance(parts, list) and ordinal.isascii() and ordinal.isdecimal() and len(ordinal) < 8:
            offset = int(ordinal)
            if offset < len(parts) and isinstance(part := parts[offset], dict):
                if part.get("type") == row["kind"].replace("_", "-"):
                    value = part.get("toolCallId")
                    return value if isinstance(value, str) and value else None
        return None

    return identifier


def scan_session(
    index: Index,
    session,
    selection: Selection,
    *,
    repeat_locations: list[tuple[str, int, Repeat]] | None = None,
    skipped_inputs: Counter | None = None,
) -> list[Incident]:
    turns: list[_Turn] = []
    earlier: list[str] = []
    for row in _rows(index, session["id"]):
        if row["kind"] == "user" and CLIENT_COMMAND.match(row["text"] or ""):
            continue
        if is_prompt(row):
            turns.append(_Turn(row, list(earlier)))
            if turns[-1].human:
                earlier.append(turns[-1].text)
        elif turns:
            turns[-1].add(row)
        elif skipped_inputs is not None and row["kind"] == "tool_call":
            skipped_inputs["outside_turn"] += 1
    found = []
    archived_id = cursor_cli_call_ids(index) if session["harness"] == "Cursor Agent CLI" else None
    for i, turn in enumerate(turns):
        model = turn.model or (session["model"] if len(model_names(session)) <= 1 else None)
        if not selection.includes(model):
            continue
        feedback, seq = turn.close(turns[i + 1] if i + 1 < len(turns) else None)
        correction = bool(
            {"pushback", "harsh", "shouting", "needless_question", "repeated_request"}
            & turn.signals.keys()
        )
        following = turns[i + 1] if i + 1 < len(turns) else None
        repeats = measure(
            turn.rows,
            feedback_at=following.when if following and correction else None,
            skipped=skipped_inputs,
            archived_id=archived_id,
        )
        if repeat_locations is not None:
            repeat_locations.extend((session["id"], turn.seq, repeat) for repeat in repeats)
        if harmful := sum(r.impact == "harmful" for r in repeats):
            turn.signals["tool_loop"] = harmful
        elif turn.signals["tool_errors"] and any(r.impact == "unknown" for r in repeats):
            # The archive may record an error burst without enough IDs to pair its results.
            turn.signals["tool_loop"] = 1
        incident = Incident(
            session["id"],
            turn.seq,
            model,
            session["project"] or "",
            turn.when or session["updated_at"] or 0,
            dict(turn.signals),
            turn.text,
            turn.answer,
            feedback,
            seq,
            turn.cited[:4],
            turn.errors[-2:],
            repeats=repeats,
        )
        if incident.score >= THRESHOLD:
            found.append(incident)
    return found


def _same_event(a: Incident, b: Incident) -> bool:
    """Tell a copied turn from a user who had to say the same thing again.

    Two of three must match: the request, a long answer and the time. Another host can wrap the request in
    text of its own, or put a notice in its place. The caller compares the feedback. In a real archive,
    every copy with a short answer was made within an hour.
    """
    answers = [_flat(i.answer[-200:]) for i in (a, b)]
    first, second = sorted((_flat(i.request) for i in (a, b)), key=len)
    wrapped = first[:200] in second or first[-200:] in second
    apart = abs(a.when - b.when) if a.session_id != b.session_id else math.inf
    # An agent can close every answer with the same line, so the answer alone proves nothing.
    if answers[0] == answers[1] and len(answers[0]) >= 80 and (wrapped or apart < 3600):
        return True
    return apart <= 120 and wrapped or apart <= 3600 and len(first) >= 80 and first[:500] == second[:500]


def _flat(text: str) -> str:
    return " ".join(text.lower().split())


def dedupe(incidents: list[Incident]) -> list[Incident]:
    """Forks, resumed threads and mirrored hosts copy turns. Count each event once."""
    unique: dict[str, list[Incident]] = defaultdict(list)
    for item in sorted(incidents, key=lambda i: (-i.score, i.when, i.session_id)):
        basis = f"{item.feedback[:300]}\0{item.answer[-200:]}" if item.feedback else item.request[:500]
        events = unique[_flat(basis)]
        if known := next((e for e in events if _same_event(e, item)), None):
            known.copies += 1
        else:
            events.append(item)
    return [event for events in unique.values() for event in events]


# A path with spaces counts only when it ends like an instruction file, because prose can look alike.
_CLAUDE_FILE = re.compile(
    r"^(?:Contents of (/\S+?|/[^\n]+?\.mdc?)(?: \([^\n]*\))?:?|# (/[^\n]+?\.mdc?))[ \t]*$", re.M
)
_INSTRUCTIONS = re.compile(r"/(?:AGENTS(?:\.override)?|CLAUDE(?:\.local)?|GEMINI)\.md$|/\.claude/rules/")
_CURSOR_FILE = re.compile(
    r'<always_applied_workspace_rule name="([^"\n]+)">(.*?)</always_applied_workspace_rule>', re.S
)
_CODEX_FILE = re.compile(
    r"# AGENTS\.md instructions(?: for ([^\n<>]+))?\s*<INSTRUCTIONS>(.*?)(?:</INSTRUCTIONS>|\Z)", re.S
)


def instruction_files(context: str) -> dict[str, str]:
    """Recover the instruction files a host injected, with the paths it reported."""
    files = {}
    marks = list(_CLAUDE_FILE.finditer(context))
    for i, mark in enumerate(marks):
        body = context[mark.end() : marks[i + 1].start() if i + 1 < len(marks) else len(context)]
        path = mark.group(1) or mark.group(2)
        # Claude Code lists its own notes the same way. They are not instructions the user wrote.
        if "/memory/" not in path or _INSTRUCTIONS.search(path):
            files[path] = body.partition("</system-reminder>")[0].strip()
    for mark in _CODEX_FILE.finditer(context):
        directory = (mark.group(1) or "").strip()
        parts = re.split(r"\n+--- project-doc ---\n+", mark.group(2))
        # Codex joins the personal file and the project's under one header.
        if len(parts) > 1 or not directory:
            files["~/.codex/AGENTS.md"] = parts.pop(0).strip()
        if parts:
            files[f"{directory or '.'}/AGENTS.md"] = "\n\n".join(part.strip() for part in parts)
    files.update((name, body.strip()) for name, body in _CURSOR_FILE.findall(context))
    return files


def paragraphs(path: str, text: str) -> list[Rule]:
    """Split a file into rules that can be cited and edited verbatim."""
    rules, heading, block = [], "", []

    def flush():
        body = "\n".join(block).strip("\n")
        if len(_WORD.findall(body)) >= 4 and not body.lstrip().startswith("|"):
            rules.append(Rule(path, body, heading))
        block.clear()

    for line in text.splitlines():
        if line.startswith("#"):
            flush()
            heading = line.strip("# ").strip()
        elif not line.strip():
            flush()
        else:
            if re.match(r"(?:[-*+]|\d+[.)]) ", line):
                flush()
            block.append(line)
    flush()
    return rules


def _instructions(index: Index, session_id: str, cache: dict) -> list[Rule]:
    if session_id in cache:
        return cache[session_id]
    ids = [session_id]
    extra, project = index.conn.execute(
        "SELECT extra, project FROM sessions WHERE id=?", (session_id,)
    ).fetchone()
    try:
        ids += [s for s in json.loads(extra or "{}").get("native_sessions") or [] if isinstance(s, str)]
    except (ValueError, AttributeError):
        pass
    files: dict[str, str] = {}
    for sid in ids:
        for row in index.conn.execute(
            "SELECT text, text_len, raw_ref FROM messages WHERE session_id=? AND kind='context' AND "
            "(instr(text,'Contents of /')>0 OR instr(text,'<INSTRUCTIONS>')>0 OR tool='instructions' "
            "OR instr(text,'<always_applied_workspace_rule ')>0) ORDER BY seq LIMIT 6",
            (sid,),
        ):
            for path, body in instruction_files(index.full_text(row)).items():
                if not path.startswith(("/", "~")) and (project or "").startswith("/"):
                    path = os.path.normpath(os.path.join(project, path))
                files.setdefault(path, body)
    cache[session_id] = [rule for path, body in files.items() for rule in paragraphs(path, body)]
    return cache[session_id]


def terms(text: str) -> Counter:
    """Count word stems for local matching."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    # A light suffix strip lets "requires approval" meet "approve before" without a language model.
    return Counter(
        re.sub(r"(?:ing|ed|es|s|al|e)$", "", w)[:12]
        for w in map(str.lower, _WORD.findall(text))
        if w not in ENGLISH_STOP_WORDS
    )


def match_rules(incident: Incident, rules: list[Rule], limit: int = 4) -> list[Rule]:
    """Rank the loaded rules by rare words they share with what the agent said and the user answered."""
    if not rules:
        return []
    bags = [terms(f"{r.heading} {r.text}") for r in rules]
    spread = Counter(term for bag in bags for term in bag)
    named = " ".join(incident.cited)
    cited = terms(_SOURCE_NAME.sub(" ", named))
    project = bool(re.search(r"project|repo|['’]s AGENTS", named, re.I))
    other = terms(f"{incident.feedback[:600]} {incident.answer[-800:]}")
    scored = []
    for rule, bag in zip(rules, bags, strict=True):
        rare = {t: math.log(1 + len(rules) / spread[t]) for t in bag}
        value = sum((3 * (t in cited) + (t in other)) * w for t, w in rare.items())
        value /= math.sqrt(8 + sum(bag.values()))
        # A cited project rule rarely lives in the personal file.
        personal = re.search(r"/\.\w+/", rule.path) and "/worktrees/" not in rule.path
        scored.append((value * (0.5 if project and personal else 1), rule))
    scored.sort(key=lambda pair: -pair[0])
    # Without a citation, ordinary vocabulary overlaps by chance. Ask for a clearer match.
    floor = max(scored[0][0] * 0.45, 1.0 if cited else UNCITED_FLOOR)
    return [rule for value, rule in scored[:limit] if value >= floor]


@dataclass
class Cluster:
    incidents: list[Incident]
    rank: float = 0.0

    @property
    def sessions(self) -> int:
        return len({i.session_id for i in self.incidents})

    @property
    def signals(self) -> dict[str, int]:
        return dict(Counter(k for i in self.incidents for k in i.signals).most_common())

    @property
    def key(self) -> str:
        first = min(self.incidents, key=lambda i: (i.when, i.session_id, i.prompt_seq))
        return hashlib.sha256(f"{first.session_id}:{first.prompt_seq}".encode()).hexdigest()[:10]

    def representatives(self, limit: int = 3) -> list[Incident]:
        """Prefer strong, recent cases from different sessions."""
        chosen, seen = [], set()
        for item in sorted(self.incidents, key=lambda i: (-i.score, -i.when)):
            if item.session_id not in seen or len(self.incidents) <= limit:
                seen.add(item.session_id)
                chosen.append(item)
            if len(chosen) == limit:
                break
        return chosen


def cluster(incidents: list[Incident], distance: float = 0.72) -> list[Cluster]:
    """Group incidents that share a governing rule or describe the same problem."""
    import numpy as np
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not incidents:
        return []
    groups: dict[object, list[Incident]] = defaultdict(list)
    loose = []
    for item in incidents:
        # The cited rule is the best available hint about a shared cause.
        if item.blames_instructions and item.rules:
            groups[item.rules[0].key].append(item)
        else:
            loose.append(item)
    if len(loose) > 1:
        texts = [i.facet() or i.request for i in loose]
        vectors = TfidfVectorizer(
            sublinear_tf=True, max_features=20_000, stop_words="english"
        ).fit_transform([t if terms(t) else "unknown request" for t in texts])
        # The rows have length one, so this is the cosine distance, without a dense text matrix.
        apart = 1 - (vectors @ vectors.T).toarray().astype(np.float32)
        np.fill_diagonal(apart, 0)
        tree = linkage(np.maximum(squareform(apart, checks=False), 0), "average")
        labels = fcluster(tree, distance, "distance")
        for item, label in zip(loose, labels, strict=True):
            groups[int(label)].append(item)
    elif loose:
        groups[0] = loose
    latest = max(i.when for i in incidents)
    clusters = []
    for members in groups.values():
        found = Cluster(members)
        # The model filter already keeps this recent, and an old complaint about a live rule still counts.
        best = sorted((i.score * 0.5 ** ((latest - i.when) / (90 * DAY)) for i in members), reverse=True)
        blamed = sum(i.blames_instructions and bool(i.rules) for i in members) / len(members)
        supported = 0.25 + 0.75 * sum(i.noticed or i.measured_impact > 0 for i in members) / len(members)
        spread = math.log2(1 + found.sessions)
        found.rank = round(sum(best[:3]) / min(3, len(best)) * spread * (1 + blamed) * supported, 3)
        clusters.append(found)
    return sorted(clusters, key=lambda c: (-c.rank, c.key))


@dataclass
class Triage:
    sessions: int
    turns_flagged: int
    incidents: list[Incident]
    clusters: list[Cluster]
    selection: Selection
    repeated_calls: dict

    def funnel(self) -> dict:
        return {
            "sessions_scanned_locally": self.sessions,
            "turns_flagged": self.turns_flagged,
            "unique_incidents": len(self.incidents),
            "clusters": len(self.clusters),
            "incidents_without_readable_rules": sum(not i.loaded for i in self.incidents),
            "repeated_calls": self.repeated_calls,
        }


def triage(index: Index, selection: Selection, *, source=None, project=None, recent=None) -> Triage:
    sessions = index.visible_sessions(source, project, recent, selection)
    return triage_sessions(index, selection, sessions)


def triage_sessions(index: Index, selection: Selection, sessions: list) -> Triage:
    repeat_locations: list[tuple[str, int, Repeat]] = []
    skipped_inputs: Counter = Counter()
    flagged = [
        i
        for s in sessions
        for i in scan_session(
            index, s, selection, repeat_locations=repeat_locations, skipped_inputs=skipped_inputs
        )
    ]
    incidents = dedupe(flagged)
    cache: dict[str, list[Rule]] = {}
    for item in incidents:
        item.loaded = _instructions(index, item.session_id, cache)
        item.rules = match_rules(item, item.loaded)
    return Triage(
        len(sessions),
        len(flagged),
        incidents,
        cluster(incidents),
        selection,
        coverage(repeat_locations, skipped_inputs),
    )
