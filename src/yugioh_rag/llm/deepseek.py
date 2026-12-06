"""DeepSeek provider. DeepSeek's API is OpenAI-compatible, so it uses the `openai` SDK.

This is the only module that imports `openai`.
"""

from collections.abc import Callable, Sequence

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from yugioh_rag.llm.base import Completion, LLMAuthError, LLMError, Message

BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
TIMEOUT_SECONDS = 60.0
MAX_RETRIES = 2


def _to_param(message: Message) -> ChatCompletionMessageParam:
    if message.role == "system":
        return {"role": "system", "content": message.content}
    if message.role == "user":
        return {"role": "user", "content": message.content}
    return {"role": "assistant", "content": message.content}


class DeepSeekProvider:
    def __init__(
        self, api_key: str, model: str = DEFAULT_MODEL, *, client: OpenAI | None = None
    ) -> None:
        self._model = model
        self._client = client or OpenAI(
            api_key=api_key, base_url=BASE_URL, timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES
        )

    @property
    def name(self) -> str:
        return "deepseek"

    @property
    def model(self) -> str:
        return self._model

    def stream(
        self,
        messages: Sequence[Message],
        *,
        on_delta: Callable[[str], None],
        max_tokens: int = 1024,
    ) -> Completion:
        """Like `complete`, but calls `on_delta` with each piece of text as it arrives. Errors,
        mid-stream ones included, map as in `complete`; an empty reply raises LLMError."""
        parts: list[str] = []
        model: str | None = None
        usage = None
        finish_reason: str | None = None
        try:
            chunks = self._client.chat.completions.create(
                model=self._model,
                messages=[_to_param(m) for m in messages],
                temperature=0,
                max_tokens=max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
            for chunk in chunks:
                model = chunk.model or model
                if chunk.usage is not None:
                    usage = chunk.usage
                for choice in chunk.choices:
                    finish_reason = choice.finish_reason or finish_reason
                    piece = choice.delta.content if choice.delta is not None else None
                    if piece:
                        parts.append(piece)
                        on_delta(piece)
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise LLMAuthError(str(exc)) from exc
        except openai.APIError as exc:
            raise LLMError(str(exc)) from exc
        text = "".join(parts).strip()
        if not text:
            raise LLMError("empty response")
        return Completion(
            text=text,
            model=str(model or self._model),
            input_tokens=usage.prompt_tokens if usage is not None else None,
            output_tokens=usage.completion_tokens if usage is not None else None,
            truncated=finish_reason == "length",
        )

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 1024) -> Completion:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[_to_param(m) for m in messages],
                temperature=0,
                max_tokens=max_tokens,
            )
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise LLMAuthError(str(exc)) from exc
        except openai.APIError as exc:
            raise LLMError(str(exc)) from exc
        if not response.choices:
            raise LLMError("empty response")
        content = response.choices[0].message.content
        if content is None or not content.strip():
            raise LLMError("empty response")
        usage = response.usage
        return Completion(
            text=content.strip(),
            model=str(response.model or self._model),
            input_tokens=usage.prompt_tokens if usage is not None else None,
            output_tokens=usage.completion_tokens if usage is not None else None,
            truncated=response.choices[0].finish_reason == "length",
        )
