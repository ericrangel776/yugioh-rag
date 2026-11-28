"""Application settings, read from environment variables.

This is the single place that reads configuration and secrets. Other modules
import settings from here instead of calling os.environ themselves.
"""

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA_DIR = Path("data")
DEFAULT_USER_AGENT = "yugioh-rag/0.1 (personal project)"
DEFAULT_REQUEST_DELAY = 1.0
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    user_agent: str
    request_delay_seconds: float
    embed_model: str = DEFAULT_EMBED_MODEL


def _read_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {raw!r}")
    return value


def load_settings() -> Settings:
    """Build Settings from environment variables, falling back to defaults."""
    data_dir = os.environ.get("YUGIOH_RAG_DATA_DIR", "").strip()
    user_agent = os.environ.get("YUGIOH_RAG_USER_AGENT", "").strip()
    embed_model = os.environ.get("YUGIOH_RAG_EMBED_MODEL", "").strip()
    return Settings(
        data_dir=Path(data_dir) if data_dir else DEFAULT_DATA_DIR,
        user_agent=user_agent or DEFAULT_USER_AGENT,
        request_delay_seconds=_read_float("YUGIOH_RAG_REQUEST_DELAY", DEFAULT_REQUEST_DELAY),
        embed_model=embed_model or DEFAULT_EMBED_MODEL,
    )
