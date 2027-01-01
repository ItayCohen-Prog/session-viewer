"""Paths and user configuration.

Configuration lives in ``~/.config/session-viewer/config.toml``. Every key is
optional; the defaults below describe a working install.

The directories and ``SESSION_VIEWER_*`` variables keep the product's former name, so an
existing archive, index and configuration stay where they are.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HOME = Path.home()


def _xdg(var: str, default: str) -> Path:
    return Path(os.environ.get(var) or (HOME / default))


CONFIG_DIR = _xdg("XDG_CONFIG_HOME", ".config") / "session-viewer"
CONFIG_FILE = CONFIG_DIR / "config.toml"
DEFAULT_DATA_DIR = _xdg("XDG_DATA_HOME", ".local/share") / "session-viewer"
STATE_DIR = _xdg("XDG_STATE_HOME", ".local/state") / "session-viewer"


def _expand(p: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(p))))


@dataclass
class EmbeddingConfig:
    # "local" runs llama.cpp on this machine; "openai" calls the OpenAI API.
    backend: str = "local"
    local_model_file: str = "harrier-oss-v1-0.6b.q8_0.gguf"
    local_model_name: str = "harrier-oss-v1-0.6b"
    local_port: int = 18912
    # Harrier is instruction-tuned: both stored texts and search queries use this
    # symmetric instruction so one vector per text serves the map and search.
    instruction: str = (
        "Instruct: Identify the main topic of the given AI assistant conversation excerpt\nQuery: "
    )
    max_input_tokens: int = 2048
    idle_shutdown_seconds: int = 120
    openai_model: str = "text-embedding-3-large"
    openai_dimensions: int = 1024


@dataclass
class LabelConfig:
    # "openai" names topics with a small model; "keywords" uses c-TF-IDF terms only.
    backend: str = "openai"
    openai_model: str = "gpt-6-luna"


@dataclass
class Config:
    data_dir: Path = DEFAULT_DATA_DIR
    archive_dir: Path = DEFAULT_DATA_DIR / "archive"
    host: str = "127.0.0.1"
    port: int = 8765
    openai_key_file: Path | None = CONFIG_DIR / "openai_key"
    disabled_sources: list[str] = field(default_factory=list)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "index.db"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir / "runtime"

    def openai_key(self) -> str | None:
        key = os.environ.get("SESSION_VIEWER_OPENAI_KEY") or os.environ.get("OPENAI_API_KEY")
        if key:
            return key.strip()
        if self.openai_key_file and self.openai_key_file.is_file():
            text = self.openai_key_file.read_text().strip()
            return text or None
        return None


def load_config(path: Path | None = None) -> Config:
    path = path or Path(os.environ.get("SESSION_VIEWER_CONFIG") or CONFIG_FILE)
    cfg = Config()
    if not path.is_file():
        return cfg
    raw = tomllib.loads(path.read_text())
    if "data_dir" in raw:
        cfg.data_dir = _expand(raw["data_dir"])
        cfg.archive_dir = cfg.data_dir / "archive"
    if "archive_dir" in raw:
        cfg.archive_dir = _expand(raw["archive_dir"])
    server = raw.get("server", {})
    cfg.host = server.get("host", cfg.host)
    cfg.port = int(server.get("port", cfg.port))
    if "openai_key_file" in raw:
        cfg.openai_key_file = _expand(raw["openai_key_file"]) if raw["openai_key_file"] else None
    cfg.disabled_sources = list(raw.get("sources", {}).get("disabled", []))
    for key, value in raw.get("embedding", {}).items():
        if hasattr(cfg.embedding, key):
            setattr(cfg.embedding, key, value)
    for key, value in raw.get("labels", {}).items():
        if hasattr(cfg.labels, key):
            setattr(cfg.labels, key, value)
    return cfg
