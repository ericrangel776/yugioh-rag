"""The provider interface every LLM vendor module implements."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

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
    truncated: bool = False  # the reply stopped at max_tokens, so it may end mid-sentence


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


@runtime_checkable
class StreamingProvider(LLMProvider, Protocol):
    """A provider that can also stream: `on_delta` gets each piece of text as it arrives, and
    the return value is the same Completion `complete` would give."""

    def stream(
        self,
        messages: Sequence[Message],
        *,
        on_delta: Callable[[str], None],
        max_tokens: int = 1024,
    ) -> Completion: ...
