"""Application settings, read from environment variables and an optional `.env` file.

This is the single place that reads configuration and secrets. Other modules
import settings from here instead of calling os.environ themselves.
"""

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DATA_DIR = Path("data")
DEFAULT_USER_AGENT = "yugioh-rag/0.1 (personal project)"
DEFAULT_REQUEST_DELAY = 1.0
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_LLM_PROVIDER = "deepseek"
DEFAULT_MAX_DISTANCE: float | None = 0.30  # cosine distance cutoff for search hits
DEFAULT_DEMO_HOURLY_LIMIT = 10  # web demo: LLM-backed questions per visitor per hour
DEFAULT_DEMO_DAILY_LIMIT = 200  # web demo: LLM-backed questions per UTC day, all visitors
DEFAULT_TRUSTED_PROXIES = 1  # web demo: proxies in front of the app (0 = ignore X-Forwarded-For)
ENV_FILE = Path(".env")  # module-level so tests can monkeypatch it


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    user_agent: str
    request_delay_seconds: float
    embed_model: str = DEFAULT_EMBED_MODEL
    llm_provider: str = DEFAULT_LLM_PROVIDER
    llm_api_key: str = field(default="", repr=False)  # never shown in repr/logs
    llm_model: str = ""  # "" = the provider's default model
    max_distance: float | None = DEFAULT_MAX_DISTANCE  # None = cutoff disabled
    demo_hourly_limit: int = DEFAULT_DEMO_HOURLY_LIMIT
    demo_daily_limit: int = DEFAULT_DEMO_DAILY_LIMIT
    trusted_proxies: int = DEFAULT_TRUSTED_PROXIES
    index_url: str = ""  # web demo: where to download the prebuilt index ("" = never)
    index_token: str = field(default="", repr=False)  # bearer token for index_url
    index_sha256: str = ""  # expected SHA-256 of the index archive (lowercase hex)


_INLINE_COMMENT_RE = re.compile(r"\s#")


def _env_value(raw: str) -> str:
    """A `.env` value without its inline comment or wrapping quotes.

    A `#` after whitespace starts a comment (`KEY=10  # note` -> "10"), except inside a quoted
    value (`KEY="a # b"  # note` -> "a # b"). A `#` with no space before it is kept (`a#b`).
    """
    value = raw.strip()
    if value[:1] in ("'", '"'):
        end = value.find(value[0], 1)
        rest = value[end + 1 :].strip() if end != -1 else None
        if rest is not None and (not rest or rest.startswith("#")):
            return value[1:end]
    if comment := _INLINE_COMMENT_RE.search(raw):  # raw keeps the space in `KEY= # note`
        value = raw[: comment.start()].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return value


def read_env_file(path: Path) -> dict[str, str]:
    """Parse a `.env` file of KEY=VALUE lines. A missing file gives an empty dict."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    values: dict[str, str] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"{path}:{lineno}: expected KEY=VALUE")
        values[key] = _env_value(value)
    return values


def _get(name: str, file_vars: dict[str, str]) -> str:
    """The real env var if set and non-blank, else the `.env` value, else ""."""
    raw = os.environ.get(name, "")
    if raw.strip():
        return raw
    return file_vars.get(name, "")


def _read_float(name: str, raw: str, default: float) -> float:
    if not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value):  # float() accepts "nan" and "inf"; time.sleep rejects them
        raise ValueError(f"{name} must be a finite number, got {raw!r}")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {raw!r}")
    return value


def _read_positive_int(name: str, raw: str, default: int) -> int:
    if not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a whole number >= 1, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be a whole number >= 1, got {raw!r}")
    return value


def _read_non_negative_int(name: str, raw: str, default: int) -> int:
    if not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a whole number >= 0, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{name} must be a whole number >= 0, got {raw!r}")
    return value


def parse_max_distance(name: str, raw: str) -> float | None:
    """Parse a distance cutoff: blank -> default, 'off' (any case) -> None, else a number > 0."""
    value = raw.strip()
    if not value:
        return DEFAULT_MAX_DISTANCE
    if value.lower() == "off":
        return None
    message = f"{name} must be a number > 0 or 'off', got {raw!r}"
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(message) from exc
    if not number > 0:  # also rejects NaN
        raise ValueError(message)
    return number


def load_settings(
    env_file: Path | None = None, *, extra_vars: Mapping[str, str] | None = None
) -> Settings:
    """Build Settings from env vars, then `extra_vars`, then the `.env` file (default
    ENV_FILE), then defaults.

    Real environment variables win over the rest. `extra_vars` (e.g. the web demo's hosted
    secrets) beat the file; blank values are ignored. Nothing here modifies os.environ.
    """
    file_vars = read_env_file(ENV_FILE if env_file is None else env_file)
    file_vars.update({k: v for k, v in (extra_vars or {}).items() if v.strip()})

    def get(name: str) -> str:
        return _get(name, file_vars).strip()

    data_dir = get("YUGIOH_RAG_DATA_DIR")
    return Settings(
        data_dir=Path(data_dir) if data_dir else DEFAULT_DATA_DIR,
        user_agent=get("YUGIOH_RAG_USER_AGENT") or DEFAULT_USER_AGENT,
        request_delay_seconds=_read_float(
            "YUGIOH_RAG_REQUEST_DELAY", get("YUGIOH_RAG_REQUEST_DELAY"), DEFAULT_REQUEST_DELAY
        ),
        embed_model=get("YUGIOH_RAG_EMBED_MODEL") or DEFAULT_EMBED_MODEL,
        llm_provider=get("LLM_PROVIDER").lower() or DEFAULT_LLM_PROVIDER,
        llm_api_key=get("LLM_API_KEY"),
        llm_model=get("LLM_MODEL"),
        max_distance=parse_max_distance("YUGIOH_RAG_MAX_DISTANCE", get("YUGIOH_RAG_MAX_DISTANCE")),
        demo_hourly_limit=_read_positive_int(
            "YUGIOH_RAG_DEMO_HOURLY_LIMIT",
            get("YUGIOH_RAG_DEMO_HOURLY_LIMIT"),
            DEFAULT_DEMO_HOURLY_LIMIT,
        ),
        demo_daily_limit=_read_positive_int(
            "YUGIOH_RAG_DEMO_DAILY_LIMIT",
            get("YUGIOH_RAG_DEMO_DAILY_LIMIT"),
            DEFAULT_DEMO_DAILY_LIMIT,
        ),
        trusted_proxies=_read_non_negative_int(
            "YUGIOH_RAG_TRUSTED_PROXIES",
            get("YUGIOH_RAG_TRUSTED_PROXIES"),
            DEFAULT_TRUSTED_PROXIES,
        ),
        index_url=get("YUGIOH_RAG_INDEX_URL"),
        index_token=get("YUGIOH_RAG_INDEX_TOKEN"),
        index_sha256=get("YUGIOH_RAG_INDEX_SHA256").lower(),
    )
