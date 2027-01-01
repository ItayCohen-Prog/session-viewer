import os
import socket
import threading
import time

from agent_replay.sessions import embed_service
from agent_replay.sessions.config import Config


def _cfg(tmp_path, server_script: str) -> Config:
    cfg = Config(data_dir=tmp_path, archive_dir=tmp_path / "archive", openai_key_file=None)
    with socket.socket() as s:  # a port nothing answers on
        s.bind(("127.0.0.1", 0))
        cfg.embedding.local_port = s.getsockname()[1]
    exe = cfg.runtime_dir / "llama.cpp" / "llama-b1" / "llama-server"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n" + server_script)
    exe.chmod(0o755)
    cfg.models_dir.mkdir()
    (cfg.models_dir / cfg.embedding.local_model_file).touch()
    return cfg


def _serve(cfg, monkeypatch):
    monkeypatch.setattr(embed_service.signal, "signal", lambda *a: None)  # keep pytest's handlers
    return embed_service.serve(cfg)


def test_a_failed_start_records_why(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, (
        "echo '0.02.594 I loading model' >&2\n"
        "echo '0.02.594 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1227.06 MiB"
        " on device 0: cudaMalloc failed: out of memory' >&2\n"
        "echo '0.02.597 E srv  llama_server: exiting due to model loading error' >&2\n"
        "exit 1\n"
    ))
    _serve(cfg, monkeypatch)
    reason = embed_service.last_error(cfg)
    assert reason == "paused: the GPU ran out of memory (other programs are using it)"
    assert embed_service.is_pause(reason)
    assert embed_service.last_error(cfg, since=time.time() + 60) is None  # older than asked


def test_other_failures_report_the_last_error_line(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, "echo '0.01 E srv  load_model: failed to load model' >&2\nexit 1\n")
    _serve(cfg, monkeypatch)
    assert embed_service.last_error(cfg) == "srv  load_model: failed to load model"


def test_an_idle_shutdown_is_not_an_error(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, "exec sleep 30\n")
    cfg.embedding.idle_shutdown_seconds = 0
    embed_service._error_file(cfg).write_text("stale\n")
    _serve(cfg, monkeypatch)
    assert embed_service.last_error(cfg) is None  # cleared at start, nothing new written


def test_ensure_running_stops_waiting_once_the_server_has_failed(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, "exit 1\n")
    embed_service._error_file(cfg).write_text("old failure\n")
    old = time.time() - 600
    os.utime(embed_service._error_file(cfg), (old, old))

    def fake_spawn(cfg):
        def fail_soon():
            time.sleep(1)
            embed_service._error_file(cfg).write_text("GPU out of memory\n")
        threading.Thread(target=fail_soon, daemon=True).start()

    monkeypatch.setattr(embed_service, "_spawn", fake_spawn)
    t0 = time.time()
    assert embed_service.ensure_running(cfg, wait=30) is False
    assert time.time() - t0 < 10  # not the full wait, and the old failure didn't end it at once
    assert time.time() - t0 >= 1


def test_the_server_gives_the_gpu_back_when_others_need_it(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, "exec sleep 60\n")
    monkeypatch.setattr(embed_service, "PRESSURE_CHECK_SECONDS", 0)
    seen = []

    def blocker(starting, own_pids):
        seen.append((starting, own_pids))
        return "other programs are using the GPU (90% busy)"

    monkeypatch.setattr(embed_service.pressure, "gpu_blocker", blocker)
    t0 = time.time()
    _serve(cfg, monkeypatch)
    assert time.time() - t0 < 15  # stopped after two busy checks, not the idle timeout
    assert len(seen) == 2 and seen[0][0] is False and seen[0][1]  # judged without our own use
    reason = embed_service.last_error(cfg)
    assert reason == "paused: other programs are using the GPU (90% busy)"
    assert embed_service.is_pause(reason)


def test_one_busy_spike_does_not_stop_the_server(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, "exec sleep 60\n")
    cfg.embedding.idle_shutdown_seconds = 7
    monkeypatch.setattr(embed_service, "PRESSURE_CHECK_SECONDS", 0)
    answers = iter(["busy", None, "busy", None, "busy", None])
    monkeypatch.setattr(embed_service.pressure, "gpu_blocker", lambda **k: next(answers, None))
    _serve(cfg, monkeypatch)
    assert embed_service.last_error(cfg) is None  # left by the idle timeout instead


def test_a_failure_before_spawn_returns_still_counts(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, "exit 1\n")
    monkeypatch.setattr(embed_service, "_spawn",
                        lambda cfg: embed_service._error_file(cfg).write_text("GPU out of memory\n"))
    t0 = time.time()
    assert embed_service.ensure_running(cfg, wait=30) is False
    assert time.time() - t0 < 5
