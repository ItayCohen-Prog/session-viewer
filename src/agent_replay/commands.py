"""List the commands a shell line runs, so a check can tell running a command from mentioning it."""

from __future__ import annotations

import re
from os.path import basename

import tree_sitter_bash
from tree_sitter import Language, Node, Parser

_BASH = Language(tree_sitter_bash.language())
_SHELLS = {"bash", "sh", "zsh", "dash", "ksh", "fish"}
# Programs that run another program, with the options that take a separate value.
_WRAPPERS = {
    "busybox": "",
    "chronic": "",
    "command": "",
    "doas": "-C -u",
    "coproc": "",
    "env": "-u --unset -C --chdir -S --split-string",
    "exec": "-a",
    "flock": "-w --timeout -E --conflict-exit-code",
    "ionice": "-c -n -p",
    "nice": "-n --adjustment",
    "nohup": "",
    "parallel": "-j --jobs -a --arg-file -C --colsep",
    "setsid": "",
    "strace": "-e -o -p -s -u -P -O -S -a",
    "stdbuf": "-i -o -e",
    "sudo": "-u --user -g --group -h --host -p --prompt -C -D --chdir -T -R",
    "time": "-f --format -o --output",
    "watch": "-n --interval",
    "timeout": "-s --signal -k --kill-after",
    "xargs": "-I -n -P -L -d -s -a -E --max-args --max-procs --delimiter --arg-file",
}
# A long script written as bash -c "$(cat <<'EOF' … EOF)".
_INLINE = re.compile(r"\A\s*\$\(\s*cat\s*<<-?\s*(['\"]?)(\w+)\1\n(.*?)\n\s*\2\s*\)\s*\Z", re.S)
_VARIABLE = re.compile(r"\$\{?(\w+)\}?")
_RUNNER = re.compile(
    r"(?:(?:uv|poetry|pipenv|pdm|hatch|rye) run|npx|bunx|(?:npm|pnpm|yarn|bundle|mise) exec|direnv exec \S+|op run)(?: -\S+)*(?= [^-])"
)
_OPAQUE = {"raw_string", "ansi_c_string", "comment", "heredoc_start", "heredoc_end"}
_PASSIVE_REDIRECT = re.compile(
    r"""(?:\d*(?:>&|<&)\s*(?:\d+|-)|(?:\d*(?:>>?|<)|&>>?)\s*['"]?/dev/null['"]?)"""
)


def _text(node: Node) -> str:
    return (node.text or b"").decode(errors="replace")


def _value(node: Node) -> str:
    """What the program receives for one word, with quotes and escapes removed."""
    text = _text(node)
    if node.type in {"raw_string", "ansi_c_string"}:
        return text[text.index("'") + 1 : -1]
    if node.type == "string":
        return re.sub(r'\\(["\\$`])', r"\1", text[1:-1].replace("\\\n", ""))
    if node.type in {"concatenation", "command_name"}:
        return "".join(_value(child) for child in node.children)
    if node.type in {"word", "number"}:
        return re.sub(r"\\(.)", r"\1", text, flags=re.S)
    return text


def _unwrap(words: list[str]) -> tuple[list[str], list[str]]:
    """Drop wrappers such as `timeout 60`. Also return scripts given as text, as in env -S."""
    scripts = []
    while words and (name := basename(words[0])) in _WRAPPERS:
        valued, rest = _WRAPPERS[name].split(), words[1:]
        if name == "command" and rest and re.fullmatch(r"-\w*[vV]\w*", rest[0]):
            break  # command -v only looks a program up.
        while rest and (
            rest[0].startswith("-") or name in {"env", "sudo"} and re.match(r"\w+=", rest[0])
        ):
            flag = rest.pop(0)
            if flag == "--":
                break
            # Short options can be joined (sudo -nu me) or hold their value (env -S"npm test").
            short = next((f"-{c}" for c in flag[1:] if f"-{c}" in valued), "")
            short = "" if flag.startswith("--") else short
            value = flag.partition(short[1:])[2] if short else ""
            if not value and rest and (short or flag in valued):
                value = rest.pop(0)
            if name == "env" and (short == "-S" or flag.startswith("--split-string")):
                scripts.append(value or flag.partition("=")[2])
        # The grammar reads the brace in `time { … }` as an argument.
        skip = name in {"timeout", "flock"} or name == "time" and rest[:1] == ["{"]
        words = rest[1:] if skip else rest
        if name == "flock" and words[:1] == ["-c"]:
            scripts, words = scripts + words[1:2], []
    return words, scripts


def _scripts(words: list[str]) -> list[str]:
    """Shell code that a program receives as an argument."""
    program, rest = basename(words[0]), words[1:]
    if program == "eval":
        return [_INLINE.sub(r"\3", " ".join(rest))]
    if program == "trap":
        return rest[:1] if len(rest) > 1 and rest[0] != "-" else []
    if program in {"su", "runuser", "script"}:
        return [rest[i + 1] for i, w in enumerate(rest[:-1]) if re.fullmatch(r"-\w*c|--command", w)]
    if program == "tmux":
        return [word for word in rest if " " in word]
    if program in _SHELLS:
        while rest and rest[0].startswith(("-", "+")):
            flag = rest.pop(0)
            if flag[-1] in "oO" and rest:
                rest.pop(0)  # bash -euo pipefail
            if re.fullmatch(r"-\w*c\w*", flag):
                rest = rest[1:] if rest[:1] == ["--"] else rest
                return [_INLINE.sub(r"\3", code) for code in rest[:1]]
    return []


def _expand(words: list[str]) -> tuple[list[str], list[str]]:
    """The commands that one list of words runs, and the shell code it passes on."""
    words, scripts = _unwrap(words)
    if not words:
        return [], scripts
    words[0] = basename(words[0])
    ran = [" ".join(words)]
    scripts += _scripts(words)
    if runner := _RUNNER.match(ran[0]):
        # uv run pytest also runs pytest. Keep both, because a check can name either.
        skip = len(runner[0].split())
        more, code = _expand(words[skip:])
        ran, scripts = ran + more, scripts + code
    for i, word in enumerate(words):
        if words[0] == "find" and word in {"-exec", "-execdir", "-ok", "-okdir"}:
            inner = words[i + 1 :]
            ends = [inner.index(end) for end in (";", "+") if end in inner]
            more, code = _expand(inner[: min(ends)] if ends else inner)
            ran, scripts = ran + more, scripts + code
    return ran, scripts


def _reads_stdin(words: list[str]) -> bool:
    flags_only = all(re.fullmatch(r"-[a-z]*|-", w) and "c" not in w for w in words[1:])
    return basename(words[0]) in _SHELLS and ("-s" in words or flags_only)


def _redirected(node: Node) -> list[str]:
    """The heredoc or herestring text given to a command."""
    found = []
    for child in [*node.children, *(node.parent.children if node.parent else [])]:
        if child.type == "heredoc_redirect":
            found += [_text(part) for part in child.children if part.type == "heredoc_body"]
        elif child.type == "herestring_redirect":
            found += [_value(part) for part in child.children if part.is_named]
    return found


def _stdin(node: Node, words_of: dict[int, list[str]]) -> list[str]:
    """Text a shell reads from its own redirect, or from cat, echo or printf before a pipe."""
    found = _redirected(node)
    step = node.parent if node.parent and node.parent.type == "redirected_statement" else node
    while (pipe := step.parent) and pipe.type == "pipeline" and pipe.named_children[0] == step:
        step = pipe
    if not pipe:
        return found
    if pipe.type == "pipeline":
        source = pipe.named_children[pipe.named_children.index(step) - 1]
    elif pipe.type == "heredoc_redirect" and pipe.parent:
        source = pipe.parent  # The grammar hangs the rest of the pipe on the heredoc.
    else:
        return found
    if source.type == "redirected_statement":
        source = source.child_by_field_name("body") or source
    words = words_of.get(source.id) or [""]
    if words == ["cat"]:
        found += _redirected(source)
    elif words[0] in {"echo", "printf"}:
        text = " ".join(w for w in words[1:] if not re.fullmatch(r"-[neE]+", w))
        found.append(text.replace("\\n", "\n"))
    return found


def _observational_syntax(root: Node) -> bool:
    """Keep descriptor routing and discarded output, with no other redirects or shell expansions."""
    if root.has_error:
        return False
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "file_redirect":
            if not _PASSIVE_REDIRECT.fullmatch(_text(node)):
                return False
        elif (
            "redirect" in node.type
            and node.type != "redirected_statement"
            or node.type in {"&", "command_substitution", "process_substitution", "arithmetic_expansion"}
        ):
            return False
        else:
            stack.extend(node.children)
    return True


def simple_commands(line: str, depth: int = 0, *, observational: bool = False) -> list[str]:
    """Return each command as its words joined by single spaces.

    Quoted text, comments, heredocs and functions nobody calls are data, unless a shell runs them.
    """
    if depth > 4:
        return []
    root = Parser(_BASH).parse(line.encode(errors="replace")).root_node
    if observational and not _observational_syntax(root):
        return []
    nodes, functions, words_of, variables = [], {}, {}, {}
    stack: list[tuple[Node, str]] = [(root, "")]
    while stack:
        node, owner = stack.pop()
        if node.type in _OPAQUE:
            continue
        if node.type == "function_definition" and (name := node.child_by_field_name("name")):
            owner = _text(name)
            functions.setdefault(owner, [])
        if node.type == "command":
            words_of[node.id] = [
                _value(child)
                for child in node.children
                if child.is_named
                and child.type != "variable_assignment"
                and "redirect" not in child.type
            ]
            nodes.append((node, owner))
        elif node.type == "variable_assignment" and (value := node.child_by_field_name("value")):
            variables[_text(node).partition("=")[0]] = _value(value)
        stack += [(child, owner) for child in reversed(node.children)]
    found: list[str] = []
    for words in words_of.values():
        # CLI="gh pr"; $CLI merge 41
        if words and (name := _VARIABLE.fullmatch(words[0])) and name[1] in variables:
            words[:1] = variables[name[1]].split() or [""]
        if words and basename((_unwrap(words)[0] or [""])[0]) in _SHELLS | {"eval"}:
            # script="npm test"; bash -c "$script"
            words[1:] = [_VARIABLE.sub(lambda m: variables.get(m[1], m[0]), w) for w in words[1:]]
    for node, owner in nodes:
        ran = functions[owner] if owner else found
        words = words_of[node.id]
        commands, scripts = _expand(words)
        unwrapped, _ = _unwrap(words)
        if observational and unwrapped and basename(unwrapped[0]) in _SHELLS and _scripts(unwrapped):
            # The explicit script below provides the actions for a shell -c invocation.
            commands = commands[1:]
        ran += commands
        if commands and _reads_stdin(unwrapped):
            scripts += _stdin(node, words_of)
        for script in scripts:
            nested = simple_commands(script, depth + 1, observational=observational)
            if observational and not nested:
                return []
            ran += nested
    pending = list(functions)
    while called := [f for f in pending if any(c.split(" ", 1)[0] == f for c in found)]:
        for name in called:
            pending.remove(name)
            found += functions[name]
    return list(dict.fromkeys(found))
