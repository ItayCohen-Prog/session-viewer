"""Agent Replay was called Session Viewer. Existing installs still use the old names."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agent_replay import cli
from agent_replay.sessions import cli as archive

ROOT = Path(__file__).resolve().parents[1]
UNITS = {
    "session-viewer-collector.service",
    "session-viewer-collector.timer",
    "session-viewer-collector-stop.service",
    "session-viewer-collector-stop.timer",
    "session-viewer-web.service",
}


def python(home, *args):
    env = {"HOME": str(home), "PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(
        [sys.executable, *args], cwd=home, env=env, capture_output=True, text=True, timeout=60
    )


@pytest.mark.parametrize("name", ["agent-replay", "session-viewer"])
def test_both_commands_are_installed(name):
    command = shutil.which(name)
    assert command, "install the package and put its console scripts on PATH"
    shown = subprocess.run([command, "--help"], capture_output=True, text=True, timeout=60)
    assert shown.returncode == 0 and shown.stdout.startswith(f"usage: {name} ")
    for word in ("suggest", "collect", "serve", "import-host"):
        assert word in shown.stdout


def test_run_keeps_its_meaning_under_each_name():
    former, current = cli.parser(former=True), cli.parser()
    for args in (["run", "--window", "03:00-06:00"], ["-v", "run"], ["collect"]):
        assert former.parse_args(args).func is archive.cmd_run
    assert current.parse_args(["collect", "--window", "03:00-06:00"]).func is archive.cmd_run
    assert current.parse_args(["run", "tasks", "--claude", "model"]).func is cli.run
    for name in ("sync", "daemon", "serve", "status", "setup", "map", "report", "runs", "mcp"):
        assert former.parse_args([name]).func is current.parse_args([name]).func


def test_archive_commands_start_before_numpy_loads(tmp_path):
    # collect limits the math threads through the environment, which numpy reads when it loads.
    code = "import sys, agent_replay.cli; print({'numpy', 'sklearn', 'numba'} & set(sys.modules))"
    assert python(tmp_path, "-c", code).stdout == "set()\n"


def test_former_modules_are_the_current_ones(tmp_path):
    code = """
import session_viewer.sources.claude as old
from session_viewer.config import Config
import agent_replay.sessions.sources.claude as new
from agent_replay.sessions import config, sources
assert old is new and sources.claude is new and Config is config.Config
assert new.__name__ == new.__spec__.name == "agent_replay.sessions.sources.claude"
try:
    import session_viewer.missing
except ModuleNotFoundError:
    print("ok")
"""
    done = python(tmp_path, "-c", code)
    assert done.stdout == "ok\n", done.stderr


@pytest.mark.parametrize("module", ["session_viewer", "session_viewer.cli", "agent_replay"])
def test_modules_run_as_commands(tmp_path, module):
    done = python(tmp_path, "-m", module, "status")
    assert (done.returncode, done.stdout) == (0, "collector has not written a status file yet\n")
    assert not done.stderr


def test_a_running_old_web_server_can_start_the_embedding_module(tmp_path):
    (tmp_path / ".local/share/session-viewer/run").mkdir(parents=True)
    done = python(tmp_path, "-m", "session_viewer.embed_service")
    assert done.returncode == 2 and "model missing (run `agent-replay setup`)" in done.stderr


def test_existing_data_and_settings_are_found(tmp_path):
    settings = tmp_path / ".config/session-viewer/config.toml"
    settings.parent.mkdir(parents=True)
    settings.write_text("[server]\nport = 9000\n")
    code = """
from agent_replay.index import default_db_path
from agent_replay.sessions.config import STATE_DIR, load_config
cfg = load_config()
print(cfg.port, cfg.db_path, default_db_path(), cfg.openai_key_file, STATE_DIR, sep="\\n")
"""
    assert python(tmp_path, "-c", code).stdout.splitlines() == [
        "9000",
        str(tmp_path / ".local/share/session-viewer/index.db"),
        str(tmp_path / ".local/share/session-viewer/index.db"),
        str(tmp_path / ".config/session-viewer/openai_key"),
        str(tmp_path / ".local/state/session-viewer"),
    ]


def test_installed_plugins_keep_their_marketplace():
    for folder in (".claude-plugin", ".agents/plugins"):
        manifest = json.loads((ROOT / folder / "marketplace.json").read_text())
        assert manifest["name"] == "session-viewer"
        assert [p["name"] for p in manifest["plugins"]] == ["agent-replay"]


@pytest.fixture
def install(tmp_path):
    """Run install.sh on a copy of deploy/, with every program that reaches the system replaced."""
    root, home, fakes = tmp_path / "repo", tmp_path / "home", tmp_path / "fakes"
    shutil.copytree(ROOT / "deploy", root / "deploy")
    log = tmp_path / "log"
    names = ["uv", "npm", "systemctl", "loginctl", "omarchy-webapp-install", "omarchy-webapp-remove"]
    for path in [*(fakes / n for n in names), root / ".venv/bin/agent-replay"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'#!/bin/sh\necho "{path.name} $*" >> "{log}"\n')
        path.chmod(0o755)

    def run():
        log.unlink(missing_ok=True)
        env = {"HOME": str(home), "USER": "someone", "PATH": f"{fakes}:/usr/bin:/bin"}
        subprocess.run(
            [root / "deploy/install.sh"], env=env, check=True, capture_output=True, timeout=30
        )
        return log.read_text().splitlines()

    return root, home, run


def test_install_updates_the_units_of_an_existing_install(install):
    root, home, run = install
    units = home / ".config/systemd/user"
    guard = units / "session-viewer-game-guard.service"
    drop_in = units / "session-viewer-web.service.d/mine.conf"
    drop_in.parent.mkdir(parents=True)
    drop_in.write_text("[Service]\nNice=10\n")
    guard.write_text("[Unit]\n")
    (units / "session-viewer-web.service").write_text("ExecStart=/old/session-viewer serve\n")
    calls = run()
    # The game guard freezes the collector by its unit name. A second set would collect twice.
    assert {p.name for p in units.iterdir()} == UNITS | {guard.name, drop_in.parent.name}
    assert guard.read_text() == "[Unit]\n" and "Nice=10" in drop_in.read_text()
    assert "systemctl --user restart session-viewer-web.service" in calls
    started = []
    for name in sorted(UNITS):
        text = (units / name).read_text()
        assert "@VENV@" not in text and "Agent Replay" in text
        for line in text.splitlines():
            if line.startswith(f"ExecStart={root}/.venv/bin/"):
                command, *args = line.rpartition(".venv/bin/")[2].split()
                assert command == "agent-replay"
                started.append(cli.parser().parse_args(args).func)
    assert started == [archive.cmd_run, archive.cmd_serve]


def test_install_replaces_only_its_own_old_launcher(install):
    _, home, run = install
    added = "omarchy-webapp-install Agent Replay http://127.0.0.1:8765 "
    removed = "omarchy-webapp-remove Session Viewer"
    assert any(c.startswith(added) and c.endswith("/deploy/agent-replay.png") for c in run())
    old = home / ".local/share/applications/Session Viewer.desktop"
    old.parent.mkdir(parents=True)
    old.write_text('Exec=omarchy-launch-webapp "https://example.com"\n')
    assert removed not in run()
    old.write_text('Exec=omarchy-launch-webapp "http://127.0.0.1:8765"\n')
    assert removed in run()
