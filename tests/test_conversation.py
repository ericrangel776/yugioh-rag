from collections.abc import Callable, Sequence
from typing import Any

import pytest

from yugioh_rag.answer import NO_CONTEXT_ANSWER, Answerer
from yugioh_rag.conversation import (
    HISTORY_ANSWER_CHARS,
    MAX_REWRITE_CHARS,
    REWRITE_MAX_TOKENS,
    REWRITE_PROMPT,
    Conversation,
    Turn,
    build_rewrite_messages,
    history_answer,
    parse_rewrite,
)
from yugioh_rag.ingestion.models import Chunk
from yugioh_rag.llm import Completion, LLMError, Message
from yugioh_rag.retrieval.search import Hit

ASH = Chunk("cr-ash", "card_rulings", "Ash Blossom & Joyous Spring", "Ash negates a search.")
HITS = [Hit(ASH, 0.03, 1, 1)]


class FakeSearcher:
    def __init__(self, hits: list[Hit] | None = None) -> None:
        self.hits = HITS if hits is None else hits
        self.queries: list[str] = []

    def search(
        self, query: str, *, per_source: int | None = None, sources: Sequence[str] | None = None
    ) -> list[Hit]:
        self.queries.append(query)
        return self.hits


class QueuedProvider:
    """Returns queued replies in order; an Exception in the queue is raised."""

    name = "fake"
    model = "fake-model"

    def __init__(self, replies: Sequence[str | Exception] = ()) -> None:
        self.replies: list[str | Exception] = list(replies)
        self.calls: list[tuple[list[Message], int]] = []

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 1024) -> Completion:
        self.calls.append((list(messages), max_tokens))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Completion(reply, "fake-model", 10, 5)


def make(
    replies: Sequence[str | Exception] = (), **kwargs: Any
) -> tuple[Conversation, QueuedProvider, FakeSearcher]:
    provider = QueuedProvider(replies)
    searcher = FakeSearcher(kwargs.pop("hits", None))
    return Conversation(Answerer(searcher, provider), provider, **kwargs), provider, searcher


# --- history_answer ---


def test_history_answer_strips_citations_and_collapses_whitespace() -> None:
    text = "Yes [1].\n\nIt can [2][3], see also [1, 4] and [2; 5]."
    assert history_answer(text) == "Yes. It can, see also and."


def test_history_answer_truncates_long_answers_with_ellipsis() -> None:
    text = "word " * 200
    cut = history_answer(text)
    assert cut.endswith("…")
    assert len(cut) <= HISTORY_ANSWER_CHARS + 1
    assert cut[:-1] == cut[:-1].rstrip()


def test_history_answer_keeps_short_answers_whole() -> None:
    assert history_answer("x" * HISTORY_ANSWER_CHARS) == "x" * HISTORY_ANSWER_CHARS


# --- parse_rewrite ---


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Can Ash be activated?", "Can Ash be activated?"),
        ("  \n\nCan Ash be activated?\nExtra line.", "Can Ash be activated?"),
        ("Question: Can Ash be activated?", "Can Ash be activated?"),
        ("standalone question:  Can Ash be activated?", "Can Ash be activated?"),
        ('"Can Ash be activated?"', "Can Ash be activated?"),
        ("'Can Ash be activated?'", "Can Ash be activated?"),
        ("“Can Ash be activated?”", "Can Ash be activated?"),
        ('Question: "Can Ash be activated?"', "Can Ash be activated?"),
        ('"A Case for K9" can be activated?', '"A Case for K9" can be activated?'),
        ('"A Case for K9" and "Maxx "C""', '"A Case for K9" and "Maxx "C""'),
        ('What does "Maxx "C"" do?', 'What does "Maxx "C"" do?'),
    ],
)
def test_parse_rewrite_cleans_reply(reply: str, expected: str) -> None:
    assert parse_rewrite(reply, "typed") == (expected, False)


@pytest.mark.parametrize("reply", ["", "   \n\t", '""', "Question:", "x" * (MAX_REWRITE_CHARS + 1)])
def test_parse_rewrite_falls_back_on_bad_reply(reply: str) -> None:
    assert parse_rewrite(reply, "typed") == ("typed", True)


def test_parse_rewrite_accepts_max_length() -> None:
    assert parse_rewrite("x" * MAX_REWRITE_CHARS, "typed") == ("x" * MAX_REWRITE_CHARS, False)


# --- build_rewrite_messages ---


def test_build_rewrite_messages_lists_history_then_question() -> None:
    history = [Turn("What does Ash do?", "It negates."), Turn("And Veiler?", "It negates too.")]
    messages = build_rewrite_messages(history, "Can it be chained?")
    assert messages == [
        Message("system", REWRITE_PROMPT),
        Message(
            "user",
            "Conversation:\nQ: What does Ash do?\nA: It negates.\n"
            "Q: And Veiler?\nA: It negates too.\n\nLast question: Can it be chained?",
        ),
    ]


# --- Conversation ---


def test_max_turns_below_one_is_rejected() -> None:
    provider = QueuedProvider()
    with pytest.raises(ValueError):
        Conversation(Answerer(FakeSearcher(), provider), provider, max_turns=0)


def test_first_turn_makes_no_rewrite_call() -> None:
    conversation, provider, searcher = make(["Ash negates searches [1]."])
    turn = conversation.ask("What does Ash do?")
    assert turn.rewrite.question == "What does Ash do?"
    assert turn.rewrite.changed is False
    assert turn.rewrite.completion is None
    assert turn.rewrite.fallback is False
    assert len(provider.calls) == 1  # the answer only
    assert searcher.queries == ["What does Ash do?"]
    assert turn.answer.question == "What does Ash do?"


def test_rewrite_without_history_returns_question_unchanged() -> None:
    conversation, provider, _ = make()
    rewrite = conversation.rewrite("Can it be chained?")
    assert (rewrite.question, rewrite.changed, rewrite.completion) == (
        "Can it be chained?",
        False,
        None,
    )
    assert provider.calls == []


def test_follow_up_is_rewritten_with_history_and_searched() -> None:
    conversation, provider, searcher = make(
        [
            "Ash negates searches [1].",
            "Can Ash Blossom & Joyous Spring be activated during the Damage Step?",
            "No [1].",
        ]
    )
    conversation.ask("What does Ash do?")
    turn = conversation.ask("Can it be activated during the Damage Step?")

    rewrite_messages, max_tokens = provider.calls[1]
    assert max_tokens == REWRITE_MAX_TOKENS
    assert rewrite_messages[0] == Message("system", REWRITE_PROMPT)
    assert "Q: What does Ash do?\nA: Ash negates searches." in rewrite_messages[1].content
    assert rewrite_messages[1].content.endswith(
        "Last question: Can it be activated during the Damage Step?"
    )
    standalone = "Can Ash Blossom & Joyous Spring be activated during the Damage Step?"
    assert turn.rewrite.question == standalone
    assert turn.rewrite.changed is True
    assert turn.rewrite.completion is not None
    assert searcher.queries[-1] == standalone
    assert turn.answer.question == standalone
    assert conversation.history[-1] == Turn(standalone, "No.")


def test_changed_ignores_case_and_whitespace() -> None:
    conversation, _, _ = make(["First.", "  what does   POT do? "])
    conversation.ask("one?")
    rewrite = conversation.rewrite("What does Pot do?")
    assert rewrite.changed is False


def test_bad_rewrite_falls_back_to_typed_question() -> None:
    conversation, _, searcher = make(["First.", "x" * (MAX_REWRITE_CHARS + 1), "Second."])
    conversation.ask("one?")
    turn = conversation.ask("Can it?")
    assert turn.rewrite.question == "Can it?"
    assert turn.rewrite.fallback is True
    assert turn.rewrite.changed is False
    assert turn.rewrite.completion is None
    assert searcher.queries[-1] == "Can it?"
    assert conversation.history[-1] == Turn("Can it?", "Second.")


def test_history_keeps_last_max_turns() -> None:
    replies = ["A1.", "q2", "A2.", "q3", "A3.", "q4", "A4."]
    conversation, _, _ = make(replies, max_turns=3)
    for question in ["q1", "q2", "q3", "q4"]:
        conversation.ask(question)
    assert [t.question for t in conversation.history] == ["q2", "q3", "q4"]


def test_rewrite_sees_only_last_three_turns() -> None:
    replies = ["A1.", "q2", "A2.", "q3", "A3.", "q4", "A4.", "q5"]
    conversation, provider, _ = make(replies)
    for question in ["q1", "q2", "q3", "q4"]:
        conversation.ask(question)
    conversation.rewrite("q5")
    content = provider.calls[-1][0][1].content
    assert "Q: q1\n" not in content
    assert "Q: q2\nA: A2.\nQ: q3\nA: A3.\nQ: q4\nA: A4.\n\nLast question: q5" in content


def test_reset_clears_history() -> None:
    conversation, provider, _ = make(["A1."])
    conversation.ask("q1")
    conversation.reset()
    assert conversation.history == ()
    conversation.rewrite("Can it?")
    assert len(provider.calls) == 1  # no rewrite call after reset


def test_no_context_answer_is_stored() -> None:
    conversation, provider, _ = make(hits=[])
    turn = conversation.ask("Best pizza?")
    assert turn.answer.text == NO_CONTEXT_ANSWER
    assert conversation.history == (Turn("Best pizza?", NO_CONTEXT_ANSWER),)
    assert provider.calls == []


def test_rewrite_llm_error_propagates_and_stores_nothing() -> None:
    conversation, _, searcher = make(["A1.", LLMError("timeout")])
    conversation.ask("q1")
    with pytest.raises(LLMError):
        conversation.ask("Can it?")
    assert [t.question for t in conversation.history] == ["q1"]
    assert searcher.queries == ["q1"]


def test_answer_llm_error_propagates_and_stores_nothing() -> None:
    conversation, _, _ = make(["A1.", "Standalone?", LLMError("timeout")])
    conversation.ask("q1")
    with pytest.raises(LLMError):
        conversation.ask("Can it?")
    assert [t.question for t in conversation.history] == ["q1"]


def test_history_stores_cleaned_answer() -> None:
    conversation, _, _ = make(["Yes [1].  It   can [1][2]."])
    conversation.ask("q1")
    assert conversation.history == (Turn("q1", "Yes. It can."),)


# --- streaming ---


class StreamingQueued(QueuedProvider):
    def __init__(self, replies: Sequence[str | Exception] = ()) -> None:
        super().__init__(replies)
        self.streamed = 0

    def stream(
        self,
        messages: Sequence[Message],
        *,
        on_delta: Callable[[str], None],
        max_tokens: int = 1024,
    ) -> Completion:
        self.streamed += 1
        completion = self.complete(messages, max_tokens=max_tokens)
        on_delta(completion.text)
        return completion


def test_ask_streams_the_answer_but_never_the_rewrite() -> None:
    provider = StreamingQueued(["Ash negates searches [1].", "Can Ash negate a draw?", "No [1]."])
    conversation = Conversation(Answerer(FakeSearcher(), provider), provider)
    pieces: list[str] = []
    conversation.ask("What does Ash do?", on_delta=pieces.append)
    conversation.ask("Can it negate a draw?", on_delta=pieces.append)
    assert pieces == ["Ash negates searches [1].", "No [1]."]
    assert provider.streamed == 2  # both answers; the rewrite went through complete
    assert provider.calls[1][0][0].content == REWRITE_PROMPT


def test_ask_passes_on_sources_through() -> None:
    conversation, _, _ = make(["Yes [1]."])
    seen: list[list[Hit]] = []
    conversation.ask("Q?", on_sources=seen.append)
    assert seen == [HITS]
