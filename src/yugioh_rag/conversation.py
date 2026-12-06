"""Follow-up questions: keep the last few turns and rewrite each follow-up into a standalone
question before it is searched and answered.

The answering call never sees the history: it gets the standalone question and fresh numbered
sources, so `[n]` always refers to the current source list.
"""

import re
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from yugioh_rag.answer import Answer, Answerer
from yugioh_rag.llm import Completion, LLMProvider, Message
from yugioh_rag.retrieval.search import Hit

HISTORY_TURNS = 3
HISTORY_ANSWER_CHARS = 400
MAX_REWRITE_CHARS = 400  # longer replies are treated as a failed rewrite
REWRITE_MAX_TOKENS = 128

REWRITE_PROMPT = (
    "You rewrite the last question of a Yu-Gi-Oh! rules conversation so it can be understood "
    "on its own. Replace references such as 'it', 'that card', 'the monster' or 'and X?' with "
    "the exact card names and game terms from the conversation, keeping card names exactly as "
    "written, including quotes. If the question is already standalone or changes topic, return "
    "it unchanged. Do not answer it. Reply with the question only."
)

# Same citation forms as answer.py ([2], [1, 3], [1; 3]), plus the space before them.
_CITATION_RE = re.compile(r"\s*\[\d+(?:\s*[,;]\s*\d+)*\]")
_LABEL_RE = re.compile(r"(?:standalone\s+question|question)\s*:\s*", re.IGNORECASE)
_QUOTE_PAIRS = {'"': '"', "'": "'", "“": "”"}


@dataclass(frozen=True)
class Turn:
    question: str  # the standalone question that was searched
    answer: str  # citations stripped, whitespace collapsed, cut to 400 chars + "…"


@dataclass(frozen=True)
class Rewrite:
    question: str  # what to search with
    changed: bool  # differs from the input (case/whitespace-insensitive)
    completion: Completion | None  # None: no history (no call) or fallback after a bad reply
    fallback: bool = False  # the reply was empty/too long, so the input is used as typed


@dataclass(frozen=True)
class ChatTurn:
    answer: Answer
    rewrite: Rewrite


def history_answer(text: str) -> str:
    """The answer as the next rewrite sees it: no `[n]` markers, one line, at most 400 chars."""
    flat = " ".join(_CITATION_RE.sub("", text).split())
    if len(flat) > HISTORY_ANSWER_CHARS:
        flat = flat[:HISTORY_ANSWER_CHARS].rstrip() + "…"
    return flat


def build_rewrite_messages(history: Sequence[Turn], question: str) -> list[Message]:
    turns = "\n".join(f"Q: {turn.question}\nA: {turn.answer}" for turn in history)
    return [
        Message("system", REWRITE_PROMPT),
        Message("user", f"Conversation:\n{turns}\n\nLast question: {question}"),
    ]


def _strip_wrapping_quotes(line: str) -> str:
    """Drop one pair of quotes around the whole line, unless the inside holds another quote of
    that kind (so '"A Case for K9" and "X"' keeps its quotes)."""
    if len(line) < 2:
        return line
    opening, closing = line[0], line[-1]
    if _QUOTE_PAIRS.get(opening) != closing:
        return line
    inner = line[1:-1]
    if opening in inner or closing in inner:
        return line
    return inner.strip()


def parse_rewrite(text: str, fallback: str) -> tuple[str, bool]:
    """First non-empty line; strip a leading 'Standalone question:' / 'Question:' label and
    wrapping quotes only when the whole line is wrapped in one pair and holds no other quote of
    that kind (so '"A Case for K9" ...' survives); empty or > MAX_REWRITE_CHARS -> (fallback, True).
    """
    line = next((stripped for raw in text.splitlines() if (stripped := raw.strip())), "")
    if match := _LABEL_RE.match(line):
        line = line[match.end() :].strip()
    line = _strip_wrapping_quotes(line)
    if not line or len(line) > MAX_REWRITE_CHARS:
        return fallback, True
    return line, False


def _normalized(text: str) -> str:
    return " ".join(text.split()).casefold()


class Conversation:
    def __init__(
        self, answerer: Answerer, provider: LLMProvider, *, max_turns: int = HISTORY_TURNS
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self._answerer = answerer
        self._provider = provider
        self._history: deque[Turn] = deque(maxlen=max_turns)

    @property
    def history(self) -> tuple[Turn, ...]:
        return tuple(self._history)

    def rewrite(self, question: str) -> Rewrite:
        """No history -> Rewrite(question, False, None), no LLM call. LLMError propagates."""
        if not self._history:
            return Rewrite(question, False, None)
        completion = self._provider.complete(
            build_rewrite_messages(self._history, question), max_tokens=REWRITE_MAX_TOKENS
        )
        text, fallback = parse_rewrite(completion.text, question)
        if fallback:
            return Rewrite(question, False, None, fallback=True)
        if _normalized(text) == _normalized(question):
            return Rewrite(question, False, completion)
        return Rewrite(text, True, completion)

    def ask(
        self,
        question: str,
        *,
        on_delta: Callable[[str], None] | None = None,
        on_sources: Callable[[list[Hit]], None] | None = None,
    ) -> ChatTurn:
        """rewrite -> answerer.answer(rewrite.question) -> append Turn, keep last max_turns.

        `on_delta` and `on_sources` go to `Answerer.answer`; the rewrite is never streamed.
        Any error (LLMError included) propagates and leaves the history unchanged.
        """
        rewrite = self.rewrite(question)
        answer = self._answerer.answer(rewrite.question, on_delta=on_delta, on_sources=on_sources)
        self._history.append(Turn(rewrite.question, history_answer(answer.text)))
        return ChatTurn(answer, rewrite)

    def reset(self) -> None:
        self._history.clear()
