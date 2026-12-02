import re
import subprocess
import sys
from pathlib import Path

import pytest

from yugioh_rag.config import Settings
from yugioh_rag.llm import PROVIDER_NAMES, LLMConfigError, make_provider

SRC = Path(__file__).resolve().parents[2] / "src" / "yugioh_rag"


def settings(**overrides: str) -> Settings:
    values = {"llm_provider": "deepseek", "llm_api_key": "sk-test", "llm_model": ""}
    values.update(overrides)
    return Settings(data_dir=Path("data"), user_agent="ua", request_delay_seconds=0, **values)


def test_provider_names() -> None:
    assert PROVIDER_NAMES == ("deepseek",)


def test_default_model() -> None:
    provider = make_provider(settings())
    assert provider.name == "deepseek"
    assert provider.model == "deepseek-chat"


def test_custom_model() -> None:
    assert make_provider(settings(llm_model="deepseek-reasoner")).model == "deepseek-reasoner"


def test_unknown_provider_lists_choices() -> None:
    with pytest.raises(LLMConfigError, match="unknown LLM_PROVIDER 'foo'; choose one of: deepseek"):
        make_provider(settings(llm_provider="foo"))


@pytest.mark.parametrize("key", ["", "   "])
def test_blank_api_key_points_to_env_file(key: str) -> None:
    with pytest.raises(LLMConfigError, match=r"LLM_API_KEY is not set; add it to \.env"):
        make_provider(settings(llm_api_key=key))


def test_api_key_not_in_config_errors() -> None:
    with pytest.raises(LLMConfigError) as info:
        make_provider(settings(llm_provider="foo", llm_api_key="sk-secret-123"))
    assert "sk-secret-123" not in str(info.value)


def test_importing_llm_package_does_not_import_openai() -> None:
    code = "import sys, yugioh_rag.llm; print('openai' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


def test_only_deepseek_module_imports_openai() -> None:
    pattern = re.compile(r"^\s*(import openai|from openai)\b", re.MULTILINE)
    offenders = [
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == ["llm/deepseek.py"]
