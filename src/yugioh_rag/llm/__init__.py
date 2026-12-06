"""LLM provider interface.

All LLM calls go through the interface defined here. Each vendor SDK is imported
only inside its own provider module, so the model can be swapped.
"""

from collections.abc import Callable

from yugioh_rag.config import Settings
from yugioh_rag.llm.base import (
    Completion,
    LLMAuthError,
    LLMConfigError,
    LLMError,
    LLMProvider,
    Message,
    StreamingProvider,
)

__all__ = [
    "PROVIDER_NAMES",
    "Completion",
    "LLMAuthError",
    "LLMConfigError",
    "LLMError",
    "LLMProvider",
    "Message",
    "StreamingProvider",
    "make_provider",
]


def _make_deepseek(settings: Settings) -> LLMProvider:
    # Imported here so importing yugioh_rag.llm does not import the vendor SDK.
    from yugioh_rag.llm.deepseek import DEFAULT_MODEL, DeepSeekProvider

    return DeepSeekProvider(settings.llm_api_key, settings.llm_model or DEFAULT_MODEL)


_FACTORIES: dict[str, Callable[[Settings], LLMProvider]] = {"deepseek": _make_deepseek}
PROVIDER_NAMES: tuple[str, ...] = tuple(_FACTORIES)


def make_provider(settings: Settings) -> LLMProvider:
    """Build the configured provider, or raise LLMConfigError before any request."""
    factory = _FACTORIES.get(settings.llm_provider)
    if factory is None:
        raise LLMConfigError(
            f"unknown LLM_PROVIDER {settings.llm_provider!r}; "
            f"choose one of: {', '.join(PROVIDER_NAMES)}"
        )
    if not settings.llm_api_key.strip():
        raise LLMConfigError("LLM_API_KEY is not set; add it to .env (see .env.example)")
    return factory(settings)
