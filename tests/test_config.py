from pathlib import Path

import pytest

from yugioh_rag.config import load_settings

ENV_VARS = (
    "YUGIOH_RAG_DATA_DIR",
    "YUGIOH_RAG_USER_AGENT",
    "YUGIOH_RAG_REQUEST_DELAY",
    "YUGIOH_RAG_EMBED_MODEL",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_when_env_unset() -> None:
    settings = load_settings()
    assert settings.data_dir == Path("data")
    assert settings.user_agent == "yugioh-rag/0.1 (personal project)"
    assert settings.request_delay_seconds == 1.0
    assert settings.embed_model == "BAAI/bge-small-en-v1.5"


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YUGIOH_RAG_DATA_DIR", "/tmp/ygo")
    monkeypatch.setenv("YUGIOH_RAG_USER_AGENT", "test-agent/1.0")
    monkeypatch.setenv("YUGIOH_RAG_REQUEST_DELAY", "0.25")
    settings = load_settings()
    assert settings.data_dir == Path("/tmp/ygo")
    assert settings.user_agent == "test-agent/1.0"
    assert settings.request_delay_seconds == 0.25


def test_invalid_delay_raises_naming_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YUGIOH_RAG_REQUEST_DELAY", "fast")
    with pytest.raises(ValueError, match="YUGIOH_RAG_REQUEST_DELAY"):
        load_settings()


def test_negative_delay_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YUGIOH_RAG_REQUEST_DELAY", "-1")
    with pytest.raises(ValueError, match="YUGIOH_RAG_REQUEST_DELAY"):
        load_settings()


def test_embed_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YUGIOH_RAG_EMBED_MODEL", "  BAAI/bge-base-en-v1.5 ")
    assert load_settings().embed_model == "BAAI/bge-base-en-v1.5"


def test_blank_embed_model_means_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YUGIOH_RAG_EMBED_MODEL", "   ")
    assert load_settings().embed_model == "BAAI/bge-small-en-v1.5"
