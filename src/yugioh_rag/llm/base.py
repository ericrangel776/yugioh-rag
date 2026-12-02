"""The provider interface every LLM vendor module implements."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    model: str  # model name the API reports
    input_tokens: int | None
    output_tokens: int | None


class LLMError(Exception):
    """Request failed: network, timeout, API error, or an empty reply."""


class LLMAuthError(LLMError):
    """The API key was rejected (401/403)."""


class LLMConfigError(LLMError):
    """Unknown provider or missing API key; raised before any request."""


class LLMProvider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 1024) -> Completion: ...
