from collections.abc import Sequence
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

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 1024) -> Completion:
        self.calls.append(list(messages))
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


def test_system_prompt_makes_the_verdict_answer_the_question_as_asked() -> None:
    rule = SYSTEM_PROMPT.index("begin with Yes or No for the general rule")
    polarity = SYSTEM_PROMPT.index("must answer the question exactly as asked")
    assert rule < polarity
    assert "negated, prevented or not allowed, begin with No" in SYSTEM_PROMPT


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
