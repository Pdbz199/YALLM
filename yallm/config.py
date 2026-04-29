"""Configuration helpers for provider credentials and CLI defaults.

YALLM resolves provider settings from the most local source available while
staying easy to use from the command line:

1. Existing process environment variables.
2. A nearby `.env` file discovered from the workflow path or current directory.
3. A persistent YALLM config file managed by `yallm config`.

This keeps the MVP lightweight while removing the need for users to manually
export environment variables for every shell session.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from yallm.errors import ConfigError

CONFIG_PATH_ENV_VAR = "YALLM_CONFIG_PATH"
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
OPENAI_BASE_URL_ENV = "OPENAI_BASE_URL"
CONFIG_API_KEY = "openai_api_key"
CONFIG_BASE_URL = "openai_base_url"
_SUPPORTED_CONFIG_KEYS = {CONFIG_API_KEY, CONFIG_BASE_URL}


@dataclass(frozen=True)
class OpenAISettings:
    """Resolved settings used to initialize the OpenAI-compatible provider."""

    api_key: str | None
    base_url: str | None


def get_config_path() -> Path:
    """Return the filesystem path used for persistent YALLM CLI settings."""
    override = _clean_value(os.getenv(CONFIG_PATH_ENV_VAR))
    if override:
        return Path(override).expanduser()

    xdg_home = _clean_value(os.getenv("XDG_CONFIG_HOME"))
    config_root = Path(xdg_home).expanduser() if xdg_home else Path.home() / ".config"
    return config_root / "yallm" / "config.json"


def load_config() -> dict[str, str]:
    """Load the persisted YALLM config file, if present."""
    path = get_config_path()
    if not path.exists():
        return {}

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Failed to parse config file {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"Config file {path} must contain a JSON object.")

    unknown_keys = sorted(set(raw) - _SUPPORTED_CONFIG_KEYS)
    if unknown_keys:
        raise ConfigError(
            f"Config file {path} contains unsupported key(s): {', '.join(unknown_keys)}"
        )

    config: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(value, str):
            raise ConfigError(f'Config value "{key}" in {path} must be a string.')
        config[key] = value

    return config


def save_config(config: dict[str, str]) -> Path:
    """Persist a normalized config mapping to disk."""
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def set_config_value(key: str, value: str) -> Path:
    """Set one persisted config value and return the config path."""
    normalized_key = normalize_config_key(key)
    config = load_config()
    config[normalized_key] = value
    return save_config(config)


def unset_config_value(key: str) -> Path:
    """Remove one persisted config value and return the config path."""
    normalized_key = normalize_config_key(key)
    config = load_config()
    config.pop(normalized_key, None)
    return save_config(config)


def normalize_config_key(key: str) -> str:
    """Translate user-facing config keys into internal storage keys."""
    normalized = key.strip().lower().replace("_", "-")
    if normalized == "api-key":
        return CONFIG_API_KEY
    if normalized == "base-url":
        return CONFIG_BASE_URL
    raise ConfigError(f'Unsupported config key "{key}". Use "api-key" or "base-url".')


def load_dotenv(
    workflow_path: Path | None = None,
    cwd: Path | None = None,
) -> Path | None:
    """Load the nearest `.env` file into the process environment.

    Existing environment variables always win. Only missing variables are filled
    from `.env`.
    """
    dotenv_path = find_dotenv(workflow_path=workflow_path, cwd=cwd)
    if dotenv_path is None:
        return None

    for key, value in _parse_dotenv(dotenv_path).items():
        os.environ.setdefault(key, value)
    return dotenv_path


def find_dotenv(
    workflow_path: Path | None = None,
    cwd: Path | None = None,
) -> Path | None:
    """Find the nearest `.env` file from the workflow path or working directory."""
    for directory in _iter_search_directories(workflow_path=workflow_path, cwd=cwd):
        candidate = directory / ".env"
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def resolve_openai_settings(
    workflow_path: Path | None = None,
    cwd: Path | None = None,
) -> OpenAISettings:
    """Resolve OpenAI-compatible credentials and endpoint settings."""
    api_key = _clean_value(os.getenv(OPENAI_API_KEY_ENV))
    base_url = _clean_value(os.getenv(OPENAI_BASE_URL_ENV))

    if api_key is None or base_url is None:
        load_dotenv(workflow_path=workflow_path, cwd=cwd)
        api_key = api_key or _clean_value(os.getenv(OPENAI_API_KEY_ENV))
        base_url = base_url or _clean_value(os.getenv(OPENAI_BASE_URL_ENV))

    config = load_config()
    api_key = api_key or _clean_value(config.get(CONFIG_API_KEY))
    base_url = base_url or _clean_value(config.get(CONFIG_BASE_URL))
    return OpenAISettings(api_key=api_key, base_url=base_url)


def mask_secret(value: str | None) -> str:
    """Return a user-safe representation of a secret-like value."""
    if not value:
        return "(not set)"
    if len(value) <= 4:
        return "*" * len(value)
    return f'{"*" * (len(value) - 4)}{value[-4:]}'


def _iter_search_directories(
    workflow_path: Path | None,
    cwd: Path | None,
) -> list[Path]:
    """Return directories to scan for a `.env` file, nearest first."""
    seen: set[Path] = set()
    ordered: list[Path] = []

    for reference in filter(None, (workflow_path, cwd or Path.cwd())):
        path = Path(reference)
        directory = path if path.is_dir() else path.parent
        for candidate in (directory, *directory.parents):
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            ordered.append(candidate)

    return ordered


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Parse a minimal dotenv file format used by YALLM."""
    values: dict[str, str] = {}
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise ConfigError(f"Invalid .env line {lineno} in {path}: expected KEY=VALUE.")

        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            raise ConfigError(f"Invalid .env line {lineno} in {path}: missing variable name.")
        values[key] = _strip_quotes(value.strip())
    return values


def _strip_quotes(value: str) -> str:
    """Remove matching surrounding single or double quotes."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _clean_value(value: str | None) -> str | None:
    """Treat empty or whitespace-only strings as missing settings."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
