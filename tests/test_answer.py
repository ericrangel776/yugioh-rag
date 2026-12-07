import hashlib
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from yugioh_rag.answer import (
    NO_CONTEXT_ANSWER,
    SYSTEM_PROMPT,
    Answerer,
    build_messages,
    format_context,
    parse_citations,
    source_label,
)
from yugioh_rag.ingestion.models import Chunk
from yugioh_rag.llm import Completion, LLMError, Message
from yugioh_rag.retrieval.search import Hit

RULEBOOK = Chunk(
    "rb-1", "rulebook", "Chain Links", "Each effect forms a Chain Link.", {"page": "41"}
)
RULING = Chunk(
    "cr-1",
    "card_rulings",
    "Ash Blossom & Joyous Spring",
    "Ash can negate a search.",
    {"url": "https://example.test/ash"},
)
HITS = [Hit(RULEBOOK, 0.03, 1, 1), Hit(RULING, 0.02, 2, None)]


class FakeSearcher:
    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits
        self.calls: list[dict[str, Any]] = []

    def search(
        self, query: str, *, per_source: int | None = None, sources: Sequence[str] | None = None
    ) -> list[Hit]:
        self.calls.append({"query": query, "per_source": per_source, "sources": sources})
        return self.hits


class FakeProvider:
    name = "fake"
    model = "fake-model"

    def __init__(self, text: str = "Yes [1].", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.calls: list[list[Message]] = []
        self.max_tokens: list[int] = []

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 1024) -> Completion:
        self.calls.append(list(messages))
        self.max_tokens.append(max_tokens)
        if self.error is not None:
            raise self.error
        return Completion(self.text, "fake-model", 10, 5)


# --- formatting ---


def test_source_label_with_pages() -> None:
    chunk = Chunk("x", "rulebook", "Chain Links", "t", {"page": "41", "printed_page": "39"})
    assert source_label(Hit(chunk, 0.1, 1, 1)) == "[rulebook] Chain Links (page 41, printed 39)"


def test_source_label_without_pages() -> None:
    assert source_label(HITS[1]) == "[card_rulings] Ash Blossom & Joyous Spring"


def test_format_context_numbers_sources_in_order() -> None:
    assert format_context(HITS) == (
        "[1] [rulebook] Chain Links (page 41)\nEach effect forms a Chain Link.\n\n"
        "[2] [card_rulings] Ash Blossom & Joyous Spring\nAsh can negate a search."
    )


def test_build_messages_roles_and_content() -> None:
    messages = build_messages("Can Ash negate?", HITS)
    assert [m.role for m in messages] == ["system", "user"]
    assert messages[0].content == SYSTEM_PROMPT
    assert messages[1].content == (
        f"Sources:\n\n{format_context(HITS)}\n\nQuestion: Can Ash negate?"
    )


def test_system_prompt_forbids_answering_from_memory() -> None:
    assert "do not answer from memory" in SYSTEM_PROMPT
    assert "[2]" in SYSTEM_PROMPT


def test_system_prompt_puts_the_general_rule_before_exceptions() -> None:
    rule = SYSTEM_PROMPT.index("begin with Yes or No for the general rule")
    exceptions = SYSTEM_PROMPT.index("list any exceptions after it")
    assert rule < exceptions
    assert "For other questions, give the direct answer first" in SYSTEM_PROMPT


EVERYDAY_WORDS = "Before saying the sources do not cover a question, restate it in game terms"


def test_system_prompt_maps_everyday_words_before_the_coverage_check() -> None:
    everyday = SYSTEM_PROMPT.index(EVERYDAY_WORDS)
    assert SYSTEM_PROMPT.index("do not answer from memory") < everyday
    assert everyday < SYSTEM_PROMPT.index("begin with Yes or No")


def test_everyday_words_sentence_avoids_the_target_questions_words() -> None:
    # Overfit guard from docs/specs/everyday-words.md.
    start = SYSTEM_PROMPT.index(EVERYDAY_WORDS)
    sentence = SYSTEM_PROMPT[start : SYSTEM_PROMPT.index(".", start)].lower()
    for word in ("creature", "table", "stack", "black-bordered"):
        assert word not in sentence


# --- system prompt and answer cap ---

# SHA-256 of SYSTEM_PROMPT as of docs/specs/everyday-words.md: `ask`, `chat`, `eval` and the
# demo (which appends its guard) must all send exactly this.
SYSTEM_PROMPT_SHA256 = "a3a663ea2de4209a17424a43741fa4b115544109b1ad0c8e12b6618217f8723a"


def test_shared_system_prompt_is_unchanged() -> None:
    assert hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() == SYSTEM_PROMPT_SHA256


def test_build_messages_default_equals_explicit_shared_prompt() -> None:
    assert build_messages("q", HITS) == build_messages("q", HITS, system_prompt=SYSTEM_PROMPT)


def test_build_messages_custom_system_prompt_changes_only_the_system_message() -> None:
    default = build_messages("q", HITS)
    custom = build_messages("q", HITS, system_prompt="Be brief.")
    assert custom[0] == Message("system", "Be brief.")
    assert custom[1] == default[1]


def test_answerer_defaults_send_shared_prompt_and_1024_tokens() -> None:
    provider = FakeProvider()
    Answerer(FakeSearcher(HITS), provider).answer("Can Ash negate?")
    assert provider.calls == [build_messages("Can Ash negate?", HITS)]
    assert provider.max_tokens == [1024]


def test_answerer_passes_system_prompt_and_max_tokens_through() -> None:
    provider = FakeProvider()
    answerer = Answerer(FakeSearcher(HITS), provider, system_prompt="Be brief.", max_tokens=600)
    answerer.answer("Can Ash negate?")
    assert provider.calls[0][0] == Message("system", "Be brief.")
    assert provider.max_tokens == [600]


@pytest.mark.parametrize("max_tokens", [0, -5])
def test_answerer_rejects_non_positive_max_tokens(max_tokens: int) -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        Answerer(FakeSearcher(HITS), FakeProvider(), max_tokens=max_tokens)


# --- citations ---


@pytest.mark.parametrize(
    ("text", "valid", "invalid"),
    [
        ("Yes [2].", [2], []),
        ("Yes [1][3].", [1, 3], []),
        ("Yes [1, 3] and [2; 3].", [1, 2, 3], []),
        ("Bad [0] and [9].", [], [0, 9]),
        ("Mixed [2] [7] [2] [7].", [2], [7]),
        ("No citations here.", [], []),
        ("Not a citation: [a] or [ 2 ] or [].", [], []),
    ],
)
def test_parse_citations(text: str, valid: list[int], invalid: list[int]) -> None:
    assert parse_citations(text, 3) == (valid, invalid)


# --- Answerer ---


def test_answer_happy_path() -> None:
    searcher = FakeSearcher(HITS)
    provider = FakeProvider("Yes [2], see also [5].")
    answer = Answerer(searcher, provider).answer("Can Ash negate?")
    assert answer.question == "Can Ash negate?"
    assert answer.text == "Yes [2], see also [5]."
    assert answer.sources == HITS
    assert answer.cited == [2]
    assert answer.invalid_citations == [5]
    assert answer.completion == Completion("Yes [2], see also [5].", "fake-model", 10, 5)
    assert provider.calls == [build_messages("Can Ash negate?", HITS)]


def test_no_hits_skips_the_provider() -> None:
    provider = FakeProvider()
    answer = Answerer(FakeSearcher([]), provider).answer("pizza?")
    assert provider.calls == []
    assert answer.text == NO_CONTEXT_ANSWER
    assert answer.sources == []
    assert answer.cited == []
    assert answer.invalid_citations == []
    assert answer.completion is None


def test_per_source_and_sources_passed_to_searcher() -> None:
    searcher = FakeSearcher(HITS)
    Answerer(searcher, FakeProvider(), per_source=2, sources=["card_rulings"]).answer("q")
    assert searcher.calls == [{"query": "q", "per_source": 2, "sources": ["card_rulings"]}]


def test_defaults_passed_to_searcher() -> None:
    searcher = FakeSearcher(HITS)
    Answerer(searcher, FakeProvider()).answer("q")
    assert searcher.calls == [{"query": "q", "per_source": None, "sources": None}]


@pytest.mark.parametrize("question", ["", "   "])
def test_blank_question_raises(question: str) -> None:
    searcher = FakeSearcher(HITS)
    with pytest.raises(ValueError, match="blank"):
        Answerer(searcher, FakeProvider()).answer(question)
    assert searcher.calls == []


def test_per_source_zero_raises() -> None:
    with pytest.raises(ValueError, match="per_source"):
        Answerer(FakeSearcher(HITS), FakeProvider(), per_source=0)


def test_per_source_negative_raises() -> None:
    with pytest.raises(ValueError, match="per_source"):
        Answerer(FakeSearcher(HITS), FakeProvider(), per_source=-1)


def test_llm_error_propagates() -> None:
    provider = FakeProvider(error=LLMError("timeout"))
    with pytest.raises(LLMError, match="timeout"):
        Answerer(FakeSearcher(HITS), provider).answer("q")


# --- streaming ---


class StreamingFake(FakeProvider):
    """A FakeProvider that can also stream its text in two pieces."""

    def __init__(self, text: str = "Yes [1].") -> None:
        super().__init__(text)
        self.streamed: list[int] = []

    def stream(
        self,
        messages: Sequence[Message],
        *,
        on_delta: Callable[[str], None],
        max_tokens: int = 1024,
    ) -> Completion:
        self.streamed.append(max_tokens)
        half = len(self.text) // 2
        on_delta(self.text[:half])
        on_delta(self.text[half:])
        return Completion(self.text, "fake-model", 10, 5)


def test_answer_streams_with_on_delta_and_a_streaming_provider() -> None:
    provider = StreamingFake("Yes [2].")
    pieces: list[str] = []
    answer = Answerer(FakeSearcher(HITS), provider, max_tokens=600).answer(
        "Q?", on_delta=pieces.append
    )
    assert "".join(pieces) == "Yes [2]."
    assert provider.streamed == [600]
    assert provider.calls == []  # complete was not used
    assert answer.cited == [2]


def test_answer_without_on_delta_uses_complete_even_when_streaming_is_possible() -> None:
    provider = StreamingFake()
    Answerer(FakeSearcher(HITS), provider).answer("Q?")
    assert provider.streamed == []
    assert len(provider.calls) == 1


def test_answer_with_on_delta_falls_back_to_complete_without_stream() -> None:
    provider = FakeProvider("Yes [1].")
    pieces: list[str] = []
    answer = Answerer(FakeSearcher(HITS), provider).answer("Q?", on_delta=pieces.append)
    assert pieces == []
    assert answer.text == "Yes [1]."


def test_on_sources_gets_the_hits_before_the_llm_call() -> None:
    provider = FakeProvider()
    seen: list[tuple[int, int]] = []
    Answerer(FakeSearcher(HITS), provider).answer(
        "Q?", on_sources=lambda hits: seen.append((len(hits), len(provider.calls)))
    )
    assert seen == [(2, 0)]


def test_on_sources_is_not_called_when_nothing_is_found() -> None:
    seen: list[list[Hit]] = []
    Answerer(FakeSearcher([]), FakeProvider()).answer("Q?", on_sources=seen.append)
    assert seen == []
