"""On-demand llama.cpp embedding server.

Both the collector and the web server need embeddings, but the GPU should only hold the
model while it is in use. Whichever process needs it first starts this supervisor
(``python -m agent_replay.sessions.embed_service``). It takes an exclusive lock, runs
``llama-server`` and stops it (and itself) once no client has touched the ``last-used``
file for ``idle_shutdown_seconds``, or as soon as other programs need the GPU or memory.
"""

from __future__ import annotations

import fcntl
import glob
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from . import pressure
from .config import Config, load_config

LOCK_NAME = "embed-service.lock"
UNIT = "session-viewer-embed"  # former product name; the installed stop service names this unit
TOUCH_NAME = "embed-service.last-used"
ERROR_NAME = "embed-service.last-error"
PAUSED = "paused: "  # prefix of a last-error that means "busy machine, try later"
PRESSURE_CHECK_SECONDS = 10


def _paths(cfg: Config) -> tuple[Path, Path]:
    run = cfg.data_dir / "run"
    run.mkdir(parents=True, exist_ok=True)
    return run / LOCK_NAME, run / TOUCH_NAME


def find_llama_server(cfg: Config) -> tuple[Path, str] | None:
    """Return (llama-server path, LD_LIBRARY_PATH) for the newest bundled build."""
    builds = sorted(glob.glob(str(cfg.runtime_dir / "llama.cpp" / "llama-b*" / "llama-server")))
    if not builds:
        return None
    exe = Path(builds[-1])
    libs = [str(exe.parent)] + sorted(glob.glob(str(cfg.runtime_dir / "llama.cpp" / "cudart-*")))
    return exe, ":".join(libs)


def base_url(cfg: Config) -> str:
    return f"http://127.0.0.1:{cfg.embedding.local_port}"


def healthy(cfg: Config, timeout: float = 1.0) -> bool:
    try:
        return httpx.get(base_url(cfg) + "/health", timeout=timeout).status_code == 200
    except httpx.HTTPError:
        return False


def touch(cfg: Config) -> None:
    _, t = _paths(cfg)
    t.touch()


def _error_file(cfg: Config) -> Path:
    return _paths(cfg)[0].parent / ERROR_NAME


def last_error(cfg: Config, since: float = 0.0) -> str | None:
    """Why the last llama-server run failed, if it failed at or after ``since``."""
    f = _error_file(cfg)
    try:
        if f.stat().st_mtime < since:
            return None
        return f.read_text().strip() or None
    except OSError:
        return None


def is_pause(reason: str | None) -> bool:
    return bool(reason) and reason.startswith(PAUSED)


def _lowest_priority() -> None:
    """Run only on CPU time nothing else wants."""
    try:
        os.nice(19)
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    except OSError:
        pass


def _failure_reason(lines: list[str], returncode: int) -> str:
    text = "\n".join(lines)
    if "out of memory" in text:
        return PAUSED + "the GPU ran out of memory (other programs are using it)"
    if lines:
        return lines[-1][:300]
    return f"llama-server exited with code {returncode}"


def _spawn(cfg: Config) -> None:
    """Start the supervisor in its own systemd scope when possible.

    The model server holds ~2.4 GB of host memory (CUDA runtime + weights) while it runs.
    Starting it as a transient user unit keeps that out of the collector's and web
    server's cgroups and memory limits; it exits by itself when idle.
    """
    cmd = [sys.executable, "-m", "agent_replay.sessions.embed_service"]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if shutil.which("systemd-run") and os.environ.get("XDG_RUNTIME_DIR"):
        r = subprocess.run(
            ["systemd-run", "--user", "--quiet", "--collect", f"--unit={UNIT}",
             # Only llama-server runs at idle CPU priority (see _lowest_priority): this
             # supervisor must still get scheduled on a busy machine to give the GPU back.
             "--property=Nice=19", "--property=IOSchedulingClass=idle",
             "--property=MemoryHigh=4G", "--property=MemoryMax=6G",
             "--setenv=PYTHONUNBUFFERED=1",
             *([f"--setenv=SESSION_VIEWER_CONFIG={os.environ['SESSION_VIEWER_CONFIG']}"]
               if os.environ.get("SESSION_VIEWER_CONFIG") else []),
             *cmd],
            stdin=subprocess.DEVNULL, capture_output=True, env=env, timeout=20,
        )
        if r.returncode == 0 or b"already" in r.stderr:
            return
    subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=open(cfg.data_dir / "run" / "embed-service.log", "ab"),
        start_new_session=True, env=env, preexec_fn=lambda: os.nice(19),
    )


def ensure_running(cfg: Config, wait: float = 60.0) -> bool:
    """Start the supervisor if needed and wait until the server answers."""
    started = time.time()  # before spawning: a supervisor may fail before _spawn returns
    touch(cfg)
    if healthy(cfg):
        return True
    lock, _ = _paths(cfg)
    # If nobody holds the lock, start a detached supervisor.
    with open(lock, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
            _spawn(cfg)
        except BlockingIOError:
            pass  # already starting or running
    deadline = time.time() + wait
    while time.time() < deadline:
        if healthy(cfg):
            touch(cfg)
            return True
        if last_error(cfg, since=started):
            return False  # the server already exited; no point waiting it out
        time.sleep(0.5)
    return False


def serve(cfg: Config) -> int:
    lock, touch_file = _paths(cfg)
    fh = open(lock, "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0  # another supervisor owns the server
    found = find_llama_server(cfg)
    model = cfg.models_dir / cfg.embedding.local_model_file
    error_file = _error_file(cfg)
    if found is None or not model.exists():
        msg = f"llama-server or model missing (run `agent-replay setup`): {found} {model}"
        print(msg, file=sys.stderr)
        error_file.write_text(msg + "\n")
        return 2
    exe, libs = found
    ctx = cfg.embedding.max_input_tokens * 2
    cmd = [
        str(exe), "-m", str(model), "--embedding", "--pooling", "last",
        "-ngl", "99", "-c", str(ctx), "--parallel", "2",
        "-b", str(cfg.embedding.max_input_tokens), "-ub", str(cfg.embedding.max_input_tokens),
        "-fa", "on", "--host", "127.0.0.1", "--port", str(cfg.embedding.local_port),
        "--no-webui", "-lv", "1",
    ]
    env = {**os.environ, "LD_LIBRARY_PATH": libs}
    error_file.unlink(missing_ok=True)
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, preexec_fn=_lowest_priority)
    # Pass llama-server's log through to ours (the journal) and keep its error lines,
    # so a failed start can be reported to the clients waiting for it.
    errors: list[str] = []

    def _relay() -> None:
        for raw in proc.stderr:
            sys.stderr.buffer.write(raw)
            sys.stderr.flush()
            line = raw.decode(errors="replace").strip()
            if " E " in line:
                errors.append(line.split(" E ", 1)[1].strip())
                del errors[:-20]

    relay = threading.Thread(target=_relay, daemon=True)
    relay.start()
    stopping = False

    def _stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    touch_file.touch()
    yielded = None
    busy_checks = 0
    last_check = time.time()
    try:
        while not stopping and proc.poll() is None:
            time.sleep(2)
            idle = time.time() - touch_file.stat().st_mtime
            if idle > cfg.embedding.idle_shutdown_seconds:
                break
            if time.time() - last_check >= PRESSURE_CHECK_SECONDS:
                last_check = time.time()
                reason = pressure.gpu_blocker(starting=False, own_pids={proc.pid})
                busy_checks = busy_checks + 1 if reason else 0
                if busy_checks >= 2:  # busy for a while, not one spike
                    yielded = reason
                    break
    finally:
        crashed = proc.poll() is not None and proc.returncode != 0
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
    relay.join(5)
    if crashed:
        error_file.write_text(_failure_reason(errors, proc.returncode) + "\n")
    elif yielded:
        print(f"stopping: {yielded}", file=sys.stderr)
        error_file.write_text(PAUSED + yielded + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(serve(load_config()))
