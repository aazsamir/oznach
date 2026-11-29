"""Runtime configuration for oznach.

Configuration is resolved in this order (later wins):

1. built-in defaults (:class:`Settings`)
2. a JSON config file (``$OZNACH_CONFIG``, ``./oznach.json`` or
   ``$XDG_CONFIG_HOME/oznach/config.json``)
3. ``OZNACH_*`` environment variables

Everything is explicit and JSON-serialisable so the same settings can be
inspected from the CLI, the API and the web UI.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

ENV_PREFIX = "OZNACH_"


def _default_data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME")
    if base:
        return Path(base) / "oznach"
    return Path.home() / ".local" / "share" / "oznach"


def _default_config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    if base:
        return Path(base) / "oznach" / "config.json"
    return Path.home() / ".config" / "oznach" / "config.json"


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    data_dir: Path = field(default_factory=_default_data_dir)
    cache_dir: Path | None = None
    db_path: Path | None = None
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: str = "sk-no-key"
    image_model: str = "image/photomodel:MEDIUM"
    video_model: str = "image/photomodel:MEDIUM"
    text_model: str = "unsloth/Qwen3.6-35B-A3B-GGUF:Q4_K_M"
    concurrency: int = 2
    request_timeout: float = 600.0
    max_retries: int = 3
    retry_backoff: float = 1.5
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    # Empty tuple means "any path is allowed". Otherwise every ingested path
    # must resolve inside one of these roots.
    allowed_roots: tuple[Path, ...] = ()
    host: str = "127.0.0.1"
    port: int = 8731
    keep_artifacts: bool = True
    # Opt-in: send chat_template_kwargs={"enable_thinking": false} to the
    # server. llama.cpp ignores it for models whose template has no such flag.
    disable_thinking: bool = False
    max_side: int = 1280
    jpeg_quality: int = 3
    # Directory where the web UI assets live; defaults to the packaged assets.
    web_dir: Path | None = None

    # -- derived paths -----------------------------------------------------
    @property
    def resolved_cache_dir(self) -> Path:
        return Path(self.cache_dir) if self.cache_dir else Path(self.data_dir) / "cache"

    @property
    def resolved_db_path(self) -> Path:
        return Path(self.db_path) if self.db_path else Path(self.data_dir) / "oznach.db"

    @property
    def artifacts_dir(self) -> Path:
        return self.resolved_cache_dir / "artifacts"

    @property
    def config_path(self) -> Path:
        return _default_config_path()

    # -- aliases used by the llama.cpp client ------------------------------
    @property
    def llama_base_url(self) -> str:
        return self.llm_base_url

    @property
    def llama_api_key(self) -> str:
        return self.llm_api_key

    @property
    def default_model(self) -> str:
        return self.image_model

    # -- (de)serialisation -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("data_dir", "cache_dir", "db_path", "web_dir"):
            if data[key] is not None:
                data[key] = str(data[key])
        data["allowed_roots"] = [str(p) for p in self.allowed_roots]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Settings:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key in ("data_dir", "cache_dir", "db_path", "web_dir"):
                kwargs[key] = Path(value) if value is not None else None
            elif key == "allowed_roots":
                kwargs[key] = tuple(Path(p) for p in value)
            else:
                kwargs[key] = value
        return cls(**kwargs)

    @classmethod
    def load(cls, config_path: str | Path | None = None) -> Settings:
        """Load settings from file + environment."""

        path = Path(config_path) if config_path else _find_config_file()
        data: dict[str, Any] = {}
        if path and path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"config file {path} must contain a JSON object")
        for key in {f.name for f in fields(cls)}:
            env_value = os.environ.get(f"{ENV_PREFIX}{key.upper()}")
            if env_value is None:
                continue
            if key == "allowed_roots":
                data[key] = [p for p in env_value.split(os.pathsep) if p]
            elif key in ("cache_dir", "db_path", "data_dir", "web_dir"):
                data[key] = env_value
            elif key in ("keep_artifacts", "disable_thinking"):
                data[key] = env_value.lower() in {"1", "true", "yes", "on"}
            elif key in ("concurrency", "port", "max_side", "jpeg_quality", "max_retries"):
                data[key] = int(env_value)
            elif key in ("request_timeout", "retry_backoff"):
                data[key] = float(env_value)
            else:
                data[key] = env_value
        return cls.from_dict(data)

    def ensure_dirs(self) -> None:
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        self.resolved_cache_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def is_path_allowed(self, path: Path) -> bool:
        if not self.allowed_roots:
            return True
        resolved = path.resolve()
        for root in self.allowed_roots:
            try:
                resolved.relative_to(Path(root).resolve())
                return True
            except ValueError:
                continue
        return False


def _find_config_file() -> Path | None:
    env = os.environ.get(f"{ENV_PREFIX}CONFIG")
    if env:
        return Path(env)
    local = Path.cwd() / "oznach.json"
    if local.is_file():
        return local
    default = _default_config_path()
    if default.is_file():
        return default
    return None


def write_config(settings: Settings, path: str | Path) -> Path:
    """Write settings to a JSON file (used by ``oznach config init``)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(settings.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target
