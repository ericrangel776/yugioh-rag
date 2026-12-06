from types import SimpleNamespace
from typing import Any

import httpx2  # openai 3.x's HTTP library; used only to build real SDK exceptions
import openai
import pytest

from yugioh_rag.llm import Completion, LLMAuthError, LLMError, Message, StreamingProvider
from yugioh_rag.llm.deepseek import DEFAULT_MODEL, DeepSeekProvider

REQUEST = httpx2.Request("POST", "https://api.deepseek.com/chat/completions")
MESSAGES = [Message("system", "Be brief."), Message("user", "Hi?")]


def make_response(
    content: str | None = "Hello [1].",
    *,
    usage: Any = None,
    choices: bool = True,
    model: str = "deepseek-chat",
    finish_reason: str = "stop",
) -> SimpleNamespace:
    choice = SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice] if choices else [], usage=usage, model=model)


class FakeClient:
    """Stands in for openai.OpenAI: records `chat.completions.create` calls."""

    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._response = response if response is not None else make_response()
        self._error = error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._response


def make_provider(client: FakeClient, model: str = DEFAULT_MODEL) -> DeepSeekProvider:
    return DeepSeekProvider("sk-test", model, client=client)  # type: ignore[arg-type]


def test_name_and_model() -> None:
    provider = make_provider(FakeClient(), "deepseek-reasoner")
    assert provider.name == "deepseek"
    assert provider.model == "deepseek-reasoner"


def test_request_shape() -> None:
    client = FakeClient()
    make_provider(client).complete(MESSAGES, max_tokens=256)
    assert client.calls == [
        {
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi?"},
            ],
            "temperature": 0,
            "max_tokens": 256,
        }
    ]


def test_default_max_tokens_is_1024() -> None:
    client = FakeClient()
    make_provider(client).complete(MESSAGES)
    assert client.calls[0]["max_tokens"] == 1024


def test_completion_fields_from_response() -> None:
    usage = SimpleNamespace(prompt_tokens=120, completion_tokens=30)
    client = FakeClient(make_response("  Answer [2].  ", usage=usage, model="deepseek-v9"))
    completion = make_provider(client).complete(MESSAGES)
    assert completion.text == "Answer [2]."
    assert completion.model == "deepseek-v9"
    assert completion.input_tokens == 120
    assert completion.output_tokens == 30


def test_reply_cut_at_max_tokens_is_marked_truncated() -> None:
    response = make_response("It can be chained, but", finish_reason="length")
    assert make_provider(FakeClient(response)).complete(MESSAGES).truncated is True


def test_finished_reply_is_not_truncated() -> None:
    assert make_provider(FakeClient()).complete(MESSAGES).truncated is False


def test_missing_usage_gives_none_token_counts() -> None:
    completion = make_provider(FakeClient(make_response(usage=None))).complete(MESSAGES)
    assert completion.input_tokens is None
    assert completion.output_tokens is None


@pytest.mark.parametrize(
    "response",
    [make_response(None), make_response("   "), make_response(choices=False)],
    ids=["none", "blank", "no-choices"],
)
def test_empty_response_raises_llm_error(response: Any) -> None:
    with pytest.raises(LLMError, match="empty response"):
        make_provider(FakeClient(response)).complete(MESSAGES)


@pytest.mark.parametrize(
    ("status", "cls"),
    [(401, openai.AuthenticationError), (403, openai.PermissionDeniedError)],
)
def test_rejected_key_raises_auth_error(status: int, cls: type[openai.APIStatusError]) -> None:
    error = cls("rejected", response=httpx2.Response(status, request=REQUEST), body=None)
    with pytest.raises(LLMAuthError) as info:
        make_provider(FakeClient(error=error)).complete(MESSAGES)
    assert info.value.__cause__ is error


def test_connection_error_raises_llm_error() -> None:
    error = openai.APIConnectionError(request=REQUEST)
    with pytest.raises(LLMError, match="Connection error") as info:
        make_provider(FakeClient(error=error)).complete(MESSAGES)
    assert not isinstance(info.value, LLMAuthError)
    assert info.value.__cause__ is error


def test_rate_limit_raises_llm_error() -> None:
    error = openai.RateLimitError(
        "slow down", response=httpx2.Response(429, request=REQUEST), body=None
    )
    with pytest.raises(LLMError, match="slow down") as info:
        make_provider(FakeClient(error=error)).complete(MESSAGES)
    assert not isinstance(info.value, LLMAuthError)


# --- streaming ---


def chunk(
    content: str | None = None,
    *,
    usage: Any = None,
    model: str = "deepseek-chat",
    choices: bool = True,
    finish_reason: str | None = None,  # the API sets it on the last content chunk only
) -> SimpleNamespace:
    choice = SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice] if choices else [], usage=usage, model=model)


class FailingStream:
    """Yields some chunks, then raises like a dropped connection mid-stream."""

    def __init__(self, chunks: list[Any], error: Exception) -> None:
        self._chunks = chunks
        self._error = error

    def __iter__(self) -> Any:
        yield from self._chunks
        raise self._error


def test_provider_is_a_streaming_provider() -> None:
    assert isinstance(make_provider(FakeClient()), StreamingProvider)


def test_stream_sends_deltas_and_returns_the_completion() -> None:
    usage = SimpleNamespace(prompt_tokens=120, completion_tokens=3)
    stream = [
        chunk(" No"),
        chunk(None),
        chunk(", you"),
        chunk(" cannot [1]. ", model="deepseek-v9"),
        chunk(choices=False, usage=usage, model="deepseek-v9"),
    ]
    client = FakeClient(stream)
    pieces: list[str] = []
    completion = make_provider(client).stream(MESSAGES, on_delta=pieces.append, max_tokens=600)
    assert pieces == [" No", ", you", " cannot [1]. "]
    assert completion == Completion("No, you cannot [1].", "deepseek-v9", 120, 3)
    assert client.calls == [
        {
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi?"},
            ],
            "temperature": 0,
            "max_tokens": 600,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ]


def test_stream_cut_at_max_tokens_is_marked_truncated() -> None:
    stream = [chunk("It can be"), chunk(" chained, but", finish_reason="length")]
    completion = make_provider(FakeClient(stream)).stream(MESSAGES, on_delta=lambda piece: None)
    assert completion.truncated is True


def test_finished_stream_is_not_truncated() -> None:
    stream = [chunk("Yes"), chunk(" [1].", finish_reason="stop")]
    completion = make_provider(FakeClient(stream)).stream(MESSAGES, on_delta=lambda piece: None)
    assert completion.truncated is False


def test_stream_without_usage_gives_none_token_counts() -> None:
    completion = make_provider(FakeClient([chunk("Yes.")])).stream(
        MESSAGES, on_delta=lambda piece: None
    )
    assert (completion.input_tokens, completion.output_tokens) == (None, None)


@pytest.mark.parametrize(
    "stream", [[], [chunk(None)], [chunk("  "), chunk("\n")], [chunk(choices=False)]]
)
def test_stream_with_empty_text_raises_llm_error(stream: list[Any]) -> None:
    with pytest.raises(LLMError, match="empty response"):
        make_provider(FakeClient(stream)).stream(MESSAGES, on_delta=lambda piece: None)


def test_stream_error_after_some_deltas_raises_llm_error() -> None:
    error = openai.APIConnectionError(request=REQUEST)
    pieces: list[str] = []
    provider = make_provider(FakeClient(FailingStream([chunk("Partial")], error)))
    with pytest.raises(LLMError, match="Connection error") as info:
        provider.stream(MESSAGES, on_delta=pieces.append)
    assert pieces == ["Partial"]
    assert not isinstance(info.value, LLMAuthError)
    assert info.value.__cause__ is error


@pytest.mark.parametrize(
    ("status", "cls"),
    [(401, openai.AuthenticationError), (403, openai.PermissionDeniedError)],
)
def test_stream_rejected_key_raises_auth_error(
    status: int, cls: type[openai.APIStatusError]
) -> None:
    error = cls("rejected", response=httpx2.Response(status, request=REQUEST), body=None)
    with pytest.raises(LLMAuthError):
        make_provider(FakeClient(error=error)).stream(MESSAGES, on_delta=lambda piece: None)


def test_stream_rate_limit_raises_llm_error() -> None:
    error = openai.RateLimitError(
        "slow down", response=httpx2.Response(429, request=REQUEST), body=None
    )
    with pytest.raises(LLMError, match="slow down"):
        make_provider(FakeClient(error=error)).stream(MESSAGES, on_delta=lambda piece: None)
