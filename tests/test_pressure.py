from agent_replay.sessions import pressure

PMON = """# gpu         pid   type     sm    mem    enc    dec    jpg    ofa    command
# Idx           #    C/G      %      %      %      %      %      %    name
    0       1763     G      3      1      -      -      -      -    Hyprland
    0       2236   C+G      -      -      -      -      -      -    voxtype
    0       4242     C     70     20      -      -      -      -    game
    0       9999     C     10      3      -      -      -      -    llama-server
"""


def _gpu(monkeypatch, free: int, pmon: str = PMON):
    def fake(*args):
        return pmon if args[0] == "pmon" else f"{free}\n"
    monkeypatch.setattr(pressure, "_nvidia_smi", fake)
    monkeypatch.setattr(pressure, "memory_blocker", lambda starting=True: None)


def test_gpu_busy_counts_other_programs_only(monkeypatch):
    _gpu(monkeypatch, 6000)
    assert pressure.gpu_busy_pct({9999}) == 73
    assert pressure.gpu_busy_pct() == 83


def test_starting_needs_more_room_than_staying(monkeypatch):
    idle = PMON.replace("     70     20", "      -      -")
    _gpu(monkeypatch, 3000, idle)  # fits a running server, not a new one plus headroom
    assert "GPU memory" in pressure.gpu_blocker(starting=True)
    assert pressure.gpu_blocker(starting=False) is None
    _gpu(monkeypatch, 400, idle)
    assert "GPU memory" in pressure.gpu_blocker(starting=False)
    _gpu(monkeypatch, 6000, idle)
    assert pressure.gpu_blocker(starting=True) is None


def test_a_busy_gpu_blocks_even_with_free_memory(monkeypatch):
    _gpu(monkeypatch, 6000)
    assert "73% busy" in pressure.gpu_blocker(starting=False, own_pids={9999})


def test_no_nvidia_gpu_means_no_gpu_checks(monkeypatch):
    monkeypatch.setattr(pressure.shutil, "which", lambda name: None)
    monkeypatch.setattr(pressure, "memory_blocker", lambda starting=True: None)
    assert pressure.gpu_free_mib() is None and pressure.gpu_blocker() is None


def test_memory_pressure_and_available(tmp_path, monkeypatch):
    psi = tmp_path / "psi"
    psi.write_text("some avg10=12.50 avg60=3.00 avg300=1.00 total=1\nfull avg10=1.00 avg60=0 avg300=0 total=1\n")
    info = tmp_path / "meminfo"
    info.write_text("MemTotal: 32000000 kB\nMemAvailable:  2097152 kB\n")
    assert pressure.memory_pressure(psi) == 12.5
    assert pressure.memory_available_mib(info) == 2048
    monkeypatch.setattr(pressure, "memory_pressure", lambda: 12.5)
    monkeypatch.setattr(pressure, "memory_available_mib", lambda: 8000)
    assert "pressure" in pressure.memory_blocker(starting=True)
    assert pressure.memory_blocker(starting=False) is None  # not bad enough to stop
    monkeypatch.setattr(pressure, "memory_pressure", lambda: 0.0)
    monkeypatch.setattr(pressure, "memory_available_mib", lambda: 2048)
    assert "2.0 GB" in pressure.memory_blocker(starting=True)
