import os
from pathlib import Path

import pytest

from yugioh_rag import config
from yugioh_rag.config import load_settings, parse_max_distance, read_env_file

ENV_VARS = (
    "YUGIOH_RAG_DATA_DIR",
    "YUGIOH_RAG_USER_AGENT",
    "YUGIOH_RAG_REQUEST_DELAY",
    "YUGIOH_RAG_EMBED_MODEL",
    "YUGIOH_RAG_MAX_DISTANCE",
    "YUGIOH_RAG_DEMO_HOURLY_LIMIT",
    "YUGIOH_RAG_DEMO_DAILY_LIMIT",
    "YUGIOH_RAG_TRUSTED_PROXIES",
    "YUGIOH_RAG_INDEX_URL",
    "YUGIOH_RAG_INDEX_TOKEN",
    "YUGIOH_RAG_INDEX_SHA256",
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


@pytest.mark.parametrize("raw", ["nan", "inf", "Infinity"])
def test_non_finite_delay_raises(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    # time.sleep(nan) and time.sleep(inf) fail mid-fetch; reject them when settings load.
    monkeypatch.setenv("YUGIOH_RAG_REQUEST_DELAY", raw)
    with pytest.raises(ValueError, match="YUGIOH_RAG_REQUEST_DELAY must be a finite number"):
        load_settings()


def test_embed_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YUGIOH_RAG_EMBED_MODEL", "  BAAI/bge-base-en-v1.5 ")
    assert load_settings().embed_model == "BAAI/bge-base-en-v1.5"


def test_blank_embed_model_means_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YUGIOH_RAG_EMBED_MODEL", "   ")
    assert load_settings().embed_model == "BAAI/bge-small-en-v1.5"


# --- LLM settings and the env file ---


def test_llm_defaults() -> None:
    settings = load_settings()
    assert settings.llm_provider == "deepseek"
    assert settings.llm_api_key == ""
    assert settings.llm_model == ""


def test_llm_env_vars_are_read_and_normalized(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "  DeepSeek ")
    monkeypatch.setenv("LLM_API_KEY", " sk-env ")
    monkeypatch.setenv("LLM_MODEL", "deepseek-reasoner")
    settings = load_settings()
    assert settings.llm_provider == "deepseek"
    assert settings.llm_api_key == "sk-env"
    assert settings.llm_model == "deepseek-reasoner"


def test_blank_provider_means_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "  ")
    assert load_settings().llm_provider == "deepseek"


def test_unknown_provider_is_not_validated_here(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "foo")
    assert load_settings().llm_provider == "foo"


def test_api_key_not_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-123")
    assert "sk-secret-123" not in repr(load_settings())


def test_read_env_file_missing_gives_empty_dict(tmp_path: Path) -> None:
    assert read_env_file(tmp_path / "nope.env") == {}


def test_read_env_file_parses_comments_export_quotes_and_bom(tmp_path: Path) -> None:
    path = tmp_path / "settings.env"
    path.write_text(
        "﻿# comment\n"
        "\n"
        "LLM_PROVIDER=deepseek\n"
        "export LLM_API_KEY = sk-file \n"
        'LLM_MODEL="deepseek chat"\n'
        "SINGLE='quoted'\n"
        "MISMATCHED=\"half'\n"
        "EMPTY=\n"
        "WITH_EQUALS=a=b\n"
        "   # indented comment\n",
        encoding="utf-8",
    )
    assert read_env_file(path) == {
        "LLM_PROVIDER": "deepseek",
        "LLM_API_KEY": "sk-file",
        "LLM_MODEL": "deepseek chat",
        "SINGLE": "quoted",
        "MISMATCHED": "\"half'",
        "EMPTY": "",
        "WITH_EQUALS": "a=b",
    }


def test_read_env_file_drops_inline_comments(tmp_path: Path) -> None:
    path = tmp_path / "settings.env"
    path.write_text(
        "HOURLY=10   # LLM-backed questions per visitor per hour\n"
        "TOKEN=           # read-only token for that URL; never commit it\n"
        "TAB=x\t# after a tab\n"
        'DOUBLE="a # b"  # the hash inside quotes stays\n'
        "SINGLE='x' # note\n"
        "HASH_IN_WORD=a#b\n"
        "STARTS_WITH_HASH=#abc\n",
        encoding="utf-8",
    )
    assert read_env_file(path) == {
        "HOURLY": "10",
        "TOKEN": "",
        "TAB": "x",
        "DOUBLE": "a # b",
        "SINGLE": "x",
        "HASH_IN_WORD": "a#b",
        "STARTS_WITH_HASH": "#abc",
    }


def test_uncommented_env_example_lines_load(tmp_path: Path) -> None:
    path = tmp_path / "settings.env"
    path.write_text(
        "YUGIOH_RAG_MAX_DISTANCE=0.30   # 'off' disables\n"
        "YUGIOH_RAG_TRUSTED_PROXIES=2      # proxies in front of the app\n",
        encoding="utf-8",
    )
    settings = load_settings(path)
    assert settings.max_distance == 0.30
    assert settings.trusted_proxies == 2


@pytest.mark.parametrize("line", ["JUST_A_WORD", "=value"])
def test_read_env_file_malformed_line_names_line_number(tmp_path: Path, line: str) -> None:
    path = tmp_path / "settings.env"
    path.write_text(f"OK=1\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r":2: expected KEY=VALUE"):
        read_env_file(path)


def test_settings_read_from_env_file(tmp_path: Path) -> None:
    path = tmp_path / "settings.env"
    path.write_text(
        "LLM_API_KEY=sk-file\nYUGIOH_RAG_REQUEST_DELAY=0.5\nYUGIOH_RAG_DATA_DIR=d\n",
        encoding="utf-8",
    )
    settings = load_settings(path)
    assert settings.llm_api_key == "sk-file"
    assert settings.request_delay_seconds == 0.5
    assert settings.data_dir == Path("d")


def test_default_env_file_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "settings.env"
    path.write_text("LLM_MODEL=from-default-file\n", encoding="utf-8")
    monkeypatch.setattr(config, "ENV_FILE", path)
    assert load_settings().llm_model == "from-default-file"


def test_env_var_wins_over_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "settings.env"
    path.write_text("LLM_API_KEY=sk-file\n", encoding="utf-8")
    monkeypatch.setenv("LLM_API_KEY", "sk-env")
    assert load_settings(path).llm_api_key == "sk-env"


def test_blank_env_var_falls_back_to_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "settings.env"
    path.write_text("LLM_API_KEY=sk-file\n", encoding="utf-8")
    monkeypatch.setenv("LLM_API_KEY", "  ")
    assert load_settings(path).llm_api_key == "sk-file"


def test_env_file_does_not_modify_os_environ(tmp_path: Path) -> None:
    path = tmp_path / "settings.env"
    path.write_text("LLM_API_KEY=sk-file\n", encoding="utf-8")
    load_settings(path)
    assert "LLM_API_KEY" not in os.environ


def test_malformed_env_file_raises_from_load_settings(tmp_path: Path) -> None:
    path = tmp_path / "settings.env"
    path.write_text("oops\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected KEY=VALUE"):
        load_settings(path)


# --- max distance cutoff ---


def test_max_distance_default() -> None:
    assert load_settings().max_distance == 0.30


def test_max_distance_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YUGIOH_RAG_MAX_DISTANCE", " 0.25 ")
    assert load_settings().max_distance == 0.25


def test_max_distance_from_env_file(tmp_path: Path) -> None:
    path = tmp_path / "settings.env"
    path.write_text("YUGIOH_RAG_MAX_DISTANCE=0.4\n", encoding="utf-8")
    assert load_settings(path).max_distance == 0.4


@pytest.mark.parametrize("raw", ["off", "OFF", " Off "])
def test_max_distance_off_disables(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("YUGIOH_RAG_MAX_DISTANCE", raw)
    assert load_settings().max_distance is None


@pytest.mark.parametrize("raw", ["0", "-1", "abc", "nan"])
def test_invalid_max_distance_env_raises_naming_variable(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("YUGIOH_RAG_MAX_DISTANCE", raw)
    with pytest.raises(ValueError, match="YUGIOH_RAG_MAX_DISTANCE must be a number > 0 or 'off'"):
        load_settings()


@pytest.mark.parametrize("raw", ["0", "-1", "abc"])
def test_parse_max_distance_error_uses_given_name(raw: str) -> None:
    with pytest.raises(
        ValueError, match=rf"--max-distance must be a number > 0 or 'off', got '{raw}'"
    ):
        parse_max_distance("--max-distance", raw)


def test_parse_max_distance_blank_means_default() -> None:
    assert parse_max_distance("X", "   ") == 0.30


def test_parse_max_distance_above_two_is_allowed() -> None:
    assert parse_max_distance("X", "5") == 5.0


# --- web demo settings ---


def test_demo_defaults() -> None:
    settings = load_settings()
    assert settings.demo_hourly_limit == 10
    assert settings.demo_daily_limit == 200
    assert settings.trusted_proxies == 1
    assert settings.index_url == ""
    assert settings.index_token == ""
    assert settings.index_sha256 == ""


def test_demo_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YUGIOH_RAG_DEMO_HOURLY_LIMIT", " 3 ")
    monkeypatch.setenv("YUGIOH_RAG_DEMO_DAILY_LIMIT", "50")
    monkeypatch.setenv("YUGIOH_RAG_INDEX_URL", "https://example.test/asset")
    monkeypatch.setenv("YUGIOH_RAG_INDEX_TOKEN", "ghp-secret-456")
    monkeypatch.setenv("YUGIOH_RAG_INDEX_SHA256", "ABC123")
    settings = load_settings()
    assert settings.demo_hourly_limit == 3
    assert settings.demo_daily_limit == 50
    assert settings.index_url == "https://example.test/asset"
    assert settings.index_token == "ghp-secret-456"
    assert settings.index_sha256 == "abc123"
    assert "ghp-secret-456" not in repr(settings)


@pytest.mark.parametrize("raw", ["0", "-2", "1.5", "lots"])
@pytest.mark.parametrize("name", ["YUGIOH_RAG_DEMO_HOURLY_LIMIT", "YUGIOH_RAG_DEMO_DAILY_LIMIT"])
def test_invalid_demo_limit_raises_naming_variable(
    monkeypatch: pytest.MonkeyPatch, name: str, raw: str
) -> None:
    monkeypatch.setenv(name, raw)
    with pytest.raises(ValueError, match=name):
        load_settings()


@pytest.mark.parametrize(("raw", "expected"), [("0", 0), (" 2 ", 2), ("", 1)])
def test_trusted_proxies_from_env(monkeypatch: pytest.MonkeyPatch, raw: str, expected: int) -> None:
    monkeypatch.setenv("YUGIOH_RAG_TRUSTED_PROXIES", raw)
    assert load_settings().trusted_proxies == expected


@pytest.mark.parametrize("raw", ["-1", "1.5", "many"])
def test_invalid_trusted_proxies_raises_naming_variable(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("YUGIOH_RAG_TRUSTED_PROXIES", raw)
    with pytest.raises(ValueError, match="YUGIOH_RAG_TRUSTED_PROXIES"):
        load_settings()


def test_extra_vars_rank_between_env_and_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "settings.env"
    path.write_text("LLM_API_KEY=sk-file\nLLM_MODEL=file-model\n", encoding="utf-8")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    settings = load_settings(
        path, extra_vars={"LLM_API_KEY": "sk-secret", "LLM_MODEL": "secret-model"}
    )
    assert settings.llm_api_key == "sk-secret"  # extra beats the file
    assert settings.llm_model == "env-model"  # the real env var beats extra


def test_blank_extra_var_falls_back_to_file(tmp_path: Path) -> None:
    path = tmp_path / "settings.env"
    path.write_text("LLM_API_KEY=sk-file\n", encoding="utf-8")
    assert load_settings(path, extra_vars={"LLM_API_KEY": "  "}).llm_api_key == "sk-file"
