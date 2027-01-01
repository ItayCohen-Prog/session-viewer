"""The commands that collect, index, map and serve the archive, for ``agent_replay.cli``."""

from __future__ import annotations

import argparse
import fcntl
import logging
import os
import sys
import time
from datetime import datetime, timedelta

from .config import Config, load_config


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpcore", "numba", "umap", "watchfiles"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _only_collector(cfg: Config):
    """A lock held for the life of the process, or None if another one is collecting. Two at
    once could append the same bytes to an archived file."""
    run = cfg.data_dir / "run"
    run.mkdir(parents=True, exist_ok=True)
    fh = open(run / "collector.lock", "a")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        print("another agent-replay process is collecting already", file=sys.stderr)
        return None
    return fh


def window_at(spec: str, now: float) -> tuple[float, float] | None:
    """Start and end of the daily window ("03:00-06:00") that ``now`` falls in, or None."""
    first, last = (datetime.strptime(t.strip(), "%H:%M").time() for t in spec.split("-"))
    today = datetime.fromtimestamp(now).date()
    for day in (today, today - timedelta(days=1)):  # a window can run past midnight
        start = datetime.combine(day, first)
        end = datetime.combine(day if last > first else day + timedelta(days=1), last)
        if start.timestamp() <= now < end.timestamp():
            return start.timestamp(), end.timestamp()
    return None


def cmd_run(args) -> int:
    from .db import connect_reader, get_meta, set_meta

    cfg = load_config()
    window = None
    if args.window:
        # The timer also fires when the machine wakes up after the window, and every few
        # minutes inside it: do nothing outside it or once tonight's work is finished.
        window = window_at(args.window, time.time())
        if window is None:
            print(f"outside {args.window}; nothing to do now")
            return 0
        if cfg.db_path.exists():
            conn = connect_reader(cfg.db_path)
            try:
                if float(get_meta(conn, "window_done", "0")) >= window[0]:
                    return 0
            finally:
                conn.close()
    lock = _only_collector(cfg)
    if lock is None:
        return 0 if window else 1
    # Read when numba and OpenMP load, for the map.
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("NUMBA_NUM_THREADS", "4")
    from .collector import Collector

    col = Collector(cfg)
    if col.run_once(until=window[1] if window else None) and window:
        set_meta(col.conn, "window_done", str(window[0]))
    return 0


def cmd_sync(args) -> int:
    from .collector import Collector

    cfg = load_config()
    lock = _only_collector(cfg)
    if lock is None:
        return 1
    col = Collector(cfg)
    t0 = time.time()
    changed = col.sync_archive(full=args.full)
    t1 = time.time()
    n = col.index()
    t2 = time.time()
    print(f"archive: {len(changed)} files changed in {t1 - t0:.1f}s; indexed {n} files in {t2 - t1:.1f}s")
    if args.embed:
        col.segment()
        col.embed(force_now=True)
    if args.map:
        col.build_map(force=True)
    return 0


def cmd_daemon(args) -> int:
    from .collector import Collector

    cfg = load_config()
    lock = _only_collector(cfg)
    if lock is None:
        return 1
    Collector(cfg).run_forever()
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from .server import create_app

    cfg = load_config()
    uvicorn.run(create_app(cfg), host=args.host or cfg.host, port=args.port or cfg.port,
                log_level="warning", access_log=False)
    return 0


def cmd_status(args) -> int:
    import orjson

    from .config import STATE_DIR

    path = STATE_DIR / "status.json"
    if path.exists():
        print(orjson.dumps(orjson.loads(path.read_bytes()), option=orjson.OPT_INDENT_2).decode())
    else:
        print("collector has not written a status file yet")
    return 0


def cmd_map(args) -> int:
    from .collector import Collector

    cfg = load_config()
    lock = _only_collector(cfg)
    if lock is None:
        return 1
    col = Collector(cfg)
    col.segment()
    if not args.no_embed:
        col.embed(force_now=True)
    col.build_map(force=True)
    return 0


def cmd_import_host(args) -> int:
    from pathlib import Path

    from .importer import import_host

    cfg = load_config()
    only = set(args.only.split(",")) if args.only else None
    totals = import_host(cfg, args.host, [Path(p) for p in args.profiles], only=only, full=args.full)
    for name, n in sorted(totals.items()):
        print(f"{name}: {n} files changed")
    print("The next nightly run indexes the new files; `agent-replay collect` does it now.")
    return 0


def cmd_setup(args) -> int:
    from .setup import setup

    return setup(load_config(), force=args.force)


def add_commands(sub, *, former_run: bool) -> None:
    """Add the archive commands. ``former_run`` also names ``collect`` by its old name, ``run``."""
    p = sub.add_parser("collect", aliases=["run"] if former_run else [],
                       help="collect everything new once: archive, index, embed, map")
    p.add_argument("--window", metavar="HH:MM-HH:MM",
                   help="do nothing outside these hours, or when a run in them has finished everything")
    p.set_defaults(func=cmd_run, archive=True)

    p = sub.add_parser("sync", help="copy new transcripts into the archive and index them once")
    p.add_argument("--full", action="store_true", help="re-export database sources from scratch")
    p.add_argument("--embed", action="store_true", help="also embed new text")
    p.add_argument("--map", action="store_true", help="also rebuild the semantic map")
    p.set_defaults(func=cmd_sync, archive=True)

    p = sub.add_parser("daemon", help="collect continuously instead of once a night")
    p.set_defaults(func=cmd_daemon, archive=True)

    p = sub.add_parser("serve", help="run the web UI")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.set_defaults(func=cmd_serve, archive=True)

    p = sub.add_parser("status", help="print collector status")
    p.set_defaults(func=cmd_status, archive=True)

    p = sub.add_parser("setup", help="download llama.cpp and the embedding model")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_setup, archive=True)

    p = sub.add_parser("import-host", help="copy another machine's transcripts into the archive")
    p.add_argument("host", help="name for the machine, e.g. windows")
    p.add_argument("profiles", nargs="+", help="user profile directories (or a WSL ext4.vhdx)")
    p.add_argument("--only", help="comma-separated source names")
    p.add_argument("--full", action="store_true", help="re-export databases even if unchanged")
    p.set_defaults(func=cmd_import_host, archive=True)

    p = sub.add_parser("map", help="embed pending text and rebuild the semantic map now")
    p.add_argument("--no-embed", action="store_true")
    p.set_defaults(func=cmd_map, archive=True)


def main(argv: list[str] | None = None) -> int:
    """The former ``session-viewer`` command: all of ``agent-replay``, where ``run`` collects."""
    from agent_replay.cli import main as agent_replay

    return agent_replay(argv, former=True)


if __name__ == "__main__":
    sys.exit(main())
