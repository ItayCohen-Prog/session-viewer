"""Is the machine busy with other programs?

Background work (the local embedding server, map rebuilds) runs only when the machine
has room for it, and gives the room back when other programs want it. CPU and disk
yield on their own (the services run at idle scheduling priority); the GPU and memory
are checked here. Starting needs more headroom than staying, so the work doesn't flap
on and off around one threshold.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

# The embedding server holds about 2.4 GB of VRAM once loaded.
SERVER_VRAM_MIB = 2500
START_VRAM_HEADROOM_MIB = 1024  # free VRAM to leave others when starting
STAY_VRAM_FREE_MIB = 512        # others have filled the card: give ours back
START_GPU_BUSY_PCT = 25         # GPU compute used by other programs
STAY_GPU_BUSY_PCT = 50
START_MEM_AVAILABLE_MIB = 4096
START_MEM_PRESSURE = 5.0        # % of the last 10 s some task waited on memory
STAY_MEM_PRESSURE = 20.0


def _nvidia_smi(*args: str) -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def gpu_free_mib() -> int | None:
    out = _nvidia_smi("--query-gpu=memory.free", "--format=csv,noheader,nounits")
    try:
        return int(out.split()[0]) if out else None
    except (ValueError, IndexError):
        return None


def gpu_busy_pct(exclude: set[int] = frozenset()) -> int | None:
    """GPU compute (SM) share used by processes other than ``exclude``."""
    out = _nvidia_smi("pmon", "-c", "1", "-s", "u")
    if out is None:
        return None
    total = 0
    for line in out.splitlines():
        cols = line.split()
        if not cols or line.startswith("#") or len(cols) < 4:
            continue
        try:
            pid = int(cols[1])
        except ValueError:
            continue
        if pid not in exclude and cols[3].isdigit():
            total += int(cols[3])
    return total


def memory_pressure(path: Path = Path("/proc/pressure/memory")) -> float | None:
    try:
        for line in path.read_text().splitlines():
            if line.startswith("some "):
                return float(line.split("avg10=")[1].split()[0])
    except (OSError, IndexError, ValueError):
        pass
    return None


def memory_available_mib(path: Path = Path("/proc/meminfo")) -> int | None:
    try:
        for line in path.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, IndexError, ValueError):
        pass
    return None


def memory_blocker(starting: bool = True) -> str | None:
    """Why memory-hungry background work should wait (or stop), or None."""
    psi = memory_pressure()
    limit = START_MEM_PRESSURE if starting else STAY_MEM_PRESSURE
    if psi is not None and psi >= limit:
        return f"memory is under pressure ({psi:.0f}% stalled)"
    if starting:
        avail = memory_available_mib()
        if avail is not None and avail < START_MEM_AVAILABLE_MIB:
            return f"only {avail / 1024:.1f} GB of memory available"
    return None


def gpu_blocker(starting: bool = True, own_pids: set[int] = frozenset()) -> str | None:
    """Why the embedding server should not start (or should stop), or None."""
    free = gpu_free_mib()
    if free is not None:
        need = SERVER_VRAM_MIB + START_VRAM_HEADROOM_MIB if starting else STAY_VRAM_FREE_MIB
        if free < need:
            return f"other programs are using the GPU memory ({free / 1024:.1f} GB free)"
    busy = gpu_busy_pct(own_pids)
    if busy is not None and busy >= (START_GPU_BUSY_PCT if starting else STAY_GPU_BUSY_PCT):
        return f"other programs are using the GPU ({busy}% busy)"
    return memory_blocker(starting)
