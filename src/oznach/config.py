"""Runtime configuration for oznach.

Configuration is resolved in this order (later wins):

1. built-in defaults (:class:`Settings`)
2. a JSON config file (``$OZNACH_CONFIG``, ``./oznach.json`` or
   ``$XDG_CONFIG_HOME/oznach/config.json``)
3. a dotenv file (``$OZNACH_ENV_FILE`` or ``./.env``), ``OZNACH_*`` entries only
4. real ``OZNACH_*`` environment variables

Everything is explicit and JSON-serialisable so the same settings can be
inspected from the CLI, the API and the web UI.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

try:  # python-dotenv ships with uvicorn[standard]; keep it optional.
    from dotenv import dotenv_values
except ImportError:  # pragma: no cover - exercised only without the extra
    dotenv_values = None

ENV_PREFIX = "OZNACH_"
DEFAULT_ENV_FILE = ".env"

# How environment strings are turned into the real field types.
_BOOL_FIELDS = {"keep_artifacts", "disable_thinking", "access_log"}
_INT_FIELDS = {
    "concurrency",
    "port",
    "max_side",
    "image_max_pixels",
    "jpeg_quality",
    "max_retries",
    "max_concurrent_jobs",
}
_FLOAT_FIELDS = {"request_timeout", "retry_backoff"}
_PATH_FIELDS = {"data_dir", "cache_dir", "db_path", "web_dir"}
_PATH_TUPLE_FIELDS = {"allowed_roots"}
_STR_TUPLE_FIELDS = {"cors_origins"}
_TRUE_VALUES = {"1", "true", "yes", "on"}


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
    # Bearer token required on /api/* once set (the web UI is served from the
    # same origin and needs no CORS; leave empty to run without auth on a
    # trusted machine).
    api_token: str | None = None
    # Extra origins allowed by CORS; empty disables the middleware entirely.
    cors_origins: tuple[str, ...] = ()
    log_level: str = "info"
    access_log: bool = True
    # Background jobs (ingest/caption) are LLM-bound, so run one at a time by
    # default and let the rest queue.
    max_concurrent_jobs: int = 1
    keep_artifacts: bool = True
    # Opt-in: send chat_template_kwargs={"enable_thinking": false} to the
    # server. llama.cpp ignores it for models whose template has no such flag.
    disable_thinking: bool = False
    # Optional downscaling of the frames sent to the model. ``max_side`` caps
    # the longer edge, ``image_max_pixels`` caps width*height (the image token
    # budget a multimodal model actually pays for; 512000 ~= 0.5 MP). Both are
    # off by default because the pixel cap measurably drops small details; see
    # the "Frame size" section of the README for measurements. Per-step values
    # override these.
    max_side: int = 0
    image_max_pixels: int = 0
    jpeg_quality: int = 3
    # Directory where the web UI assets live; defaults to the packaged assets.
    web_dir: Path | None = None

    # -- runtime -----------------------------------------------------------
    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_token)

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
        data["cors_origins"] = list(self.cors_origins)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Settings:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key in _PATH_FIELDS:
                kwargs[key] = Path(value) if value is not None else None
            elif key in _PATH_TUPLE_FIELDS:
                kwargs[key] = tuple(Path(p) for p in value)
            elif key in _STR_TUPLE_FIELDS:
                if isinstance(value, str):
                    kwargs[key] = _split_list(value)
                else:
                    kwargs[key] = tuple(str(item) for item in value)
            else:
                kwargs[key] = value
        return cls(**kwargs)

    @classmethod
    def load(
        cls,
        config_path: str | Path | None = None,
        *,
        env_file: str | Path | None = None,
    ) -> Settings:
        """Load settings from the dotenv file, the config file and the environment."""

        path = Path(config_path) if config_path else _find_config_file()
        data: dict[str, Any] = {}
        if path and path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"config file {path} must contain a JSON object")
        # A dotenv file sits between the JSON config and the real environment,
        # so a deployment can ship defaults in oznach.json and override them per
        # environment (or per container) without touching the file.
        for env_name, value in read_env_file(env_file).items():
            field_name = env_name[len(ENV_PREFIX) :].lower()
            data[field_name] = _coerce_env(field_name, value)
        for name in {f.name for f in fields(cls)}:
            env_value = os.environ.get(f"{ENV_PREFIX}{name.upper()}")
            if env_value is None:
                continue
            data[name] = _coerce_env(name, env_value)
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


def _split_list(value: str) -> tuple[str, ...]:
    """Comma/semicolon separated values (``cors_origins``).

    ``os.pathsep`` is deliberately *not* a separator here: it is ``:``, which
    every origin URL contains.
    """

    parts = [part.strip() for part in value.replace(";", ",").split(",")]
    return tuple(part for part in parts if part)


def _coerce_env(key: str, raw: str) -> Any:
    """Turn an ``OZNACH_*`` string into the type the dataclass expects."""

    value = raw.strip()
    if key in _BOOL_FIELDS:
        return value.lower() in _TRUE_VALUES
    if key in _INT_FIELDS:
        return int(value)
    if key in _FLOAT_FIELDS:
        return float(value)
    if key in _PATH_TUPLE_FIELDS:
        return [part for part in value.split(os.pathsep) if part]
    if key in _STR_TUPLE_FIELDS:
        return list(_split_list(value))
    return raw


def read_env_file(path: str | Path | None = None) -> dict[str, str]:
    """Values from the dotenv file, limited to ``OZNACH_*`` keys.

    The file is read, not applied: :meth:`Settings.load` merges it below the real
    environment, so ``OZNACH_API_TOKEN=… oznach serve`` still wins over ``.env``.
    """

    target = Path(path) if path else Path(os.environ.get(f"{ENV_PREFIX}ENV_FILE", DEFAULT_ENV_FILE))
    if not target.is_file() or dotenv_values is None:
        return {}
    values: dict[str, str] = {}
    for key, value in dotenv_values(target).items():
        if value is None:
            continue
        name = key.strip()
        if name.startswith(ENV_PREFIX):
            values[name] = value
    return values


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
    data = settings.to_dict()
    if data.get("api_token"):
        # Secrets belong in the environment or .env, not in a config file.
        data.pop("api_token")
    target.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target
