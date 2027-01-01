#!/bin/bash
# Install Agent Replay for the current user: Python env, embedding runtime + model,
# web UI build, systemd user services and a desktop launcher.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

uv sync --frozen 2>/dev/null || uv sync
VENV="$ROOT/.venv"
"$VENV/bin/agent-replay" setup

if [[ -f web/package.json ]]; then
  (cd web && npm ci --no-audit --no-fund && npm run build)
fi

UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"
# The units keep the former product name. Installing again then updates an existing install
# instead of starting a second collector, and drop-ins and scripts that name them still work.
for unit in session-viewer-collector.service session-viewer-collector.timer \
            session-viewer-collector-stop.service session-viewer-collector-stop.timer \
            session-viewer-web.service; do
  sed "s#@VENV@#$VENV#g" "deploy/$unit" > "$UNIT_DIR/$unit"
done
systemctl --user daemon-reload
# Earlier versions started the collector at login; now only the timer starts it.
systemctl --user disable --now session-viewer-collector.service 2>/dev/null || true
systemctl --user enable --now session-viewer-collector.timer session-viewer-collector-stop.timer session-viewer-web.service
# An upgrade replaces the files of a web server that may still be running the old ones.
systemctl --user restart session-viewer-web.service

# Keep user services running without an open login session.
loginctl show-user "$USER" -p Linger | grep -q yes || loginctl enable-linger "$USER" || true

if command -v omarchy-webapp-install >/dev/null && [[ -f deploy/agent-replay.png ]]; then
  omarchy-webapp-install "Agent Replay" "http://127.0.0.1:8765" "$ROOT/deploy/agent-replay.png" >/dev/null
  # Replace the launcher that versions before the rename installed.
  if grep -qsF "http://127.0.0.1:8765" "$HOME/.local/share/applications/Session Viewer.desktop"; then
    OMARCHY_REMOVE_NOTIFY=false omarchy-webapp-remove "Session Viewer" >/dev/null || true
  fi
fi
echo "Agent Replay is running at http://127.0.0.1:8765"
echo "New sessions are collected every night between 03:00 and 06:00. To collect now: $VENV/bin/agent-replay collect"
