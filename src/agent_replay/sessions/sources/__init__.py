"""Registry of transcript sources."""

from __future__ import annotations

from .base import Source


def all_sources(disabled: list[str] | None = None) -> list[Source]:
    from .claude import ClaudeSource
    from .codex import CodexSource

    sources: list[Source] = [ClaudeSource(), CodexSource()]
    for loader in (_t3, _cursor, _grok_bot, _aria, *_EXTRA):
        src = loader()
        if src is not None:
            sources.append(src)
    disabled = set(disabled or [])
    return [s for s in sources if s.name not in disabled]


def _t3():
    try:
        from .t3 import T3Source
    except ImportError:
        return None
    return T3Source()


def _cursor():
    try:
        from .cursor import CursorSource
    except ImportError:
        return None
    return CursorSource()


def _grok_bot():
    try:
        from .grok_bot import GrokBotSource
    except ImportError:
        return None
    return GrokBotSource()


def _aria():
    try:
        from .aria import AriaSource
    except ImportError:
        return None
    return AriaSource()


def _loader(module: str, cls: str):
    def load():
        import importlib

        try:
            return getattr(importlib.import_module(f".{module}", __name__), cls)()
        except ImportError:
            return None

    return load


_EXTRA = (
    _loader("claude_desktop", "ClaudeDesktopSource"),
    _loader("gemini", "GeminiSource"),
    _loader("grok_cli", "GrokCliSource"),
    _loader("vscode", "VSCodeSource"),
    _loader("opencode", "OpenCodeSource"),
    _loader("hermes", "HermesSource"),
)


__all__ = ["Source", "all_sources"]
