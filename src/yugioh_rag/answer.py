"""Answer a question: retrieve chunks, send them to the LLM as numbered sources, parse citations."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from yugioh_rag.ingestion.models import Source
from yugioh_rag.llm import Completion, LLMProvider, Message, StreamingProvider
from yugioh_rag.retrieval.search import Hit

SYSTEM_PROMPT = (
    "You are a Yu-Gi-Oh! rules assistant. Answer the question using only the numbered sources "
    "provided. Cite each claim with its source number in square brackets, e.g. [2] or [1][3]. "
    "If the sources do not contain the answer, say that the rules and rulings found do not "
    "cover it; do not answer from memory. Questions may use everyday words instead of game "
    "terms, such as discard pile for Graveyard or health for Life Points; read each one as the "
    "game term it means before deciding whether the sources cover the question. "
    "Card text says what a card does, rulings explain how "
    "it resolves, and the rulebook covers general mechanics. For a yes/no question, begin with "
    "Yes or No for the general rule the sources state, even if some cards or effects are "
    "exceptions; then give a short explanation and list any exceptions after it. For other "
    "questions, give the direct answer first, then a short explanation."
)
NO_CONTEXT_ANSWER = (
    "No relevant rules, card text, or rulings were found in the index for this question."
)

# [2], [1, 3], [1; 3]. Adjacent brackets like [1][3] match twice.
_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


class Searcher(Protocol):
    """What Answerer needs from retrieval; `Retriever` satisfies it."""

    def search(
        self, query: str, *, per_source: int | None = None, sources: Sequence[Source] | None = None
    ) -> list[Hit]: ...


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    sources: list[Hit]  # source [n] is sources[n-1]
    cited: list[int]  # valid citation numbers, sorted, unique
    invalid_citations: list[int]  # cited numbers outside 1..len(sources), sorted, unique
    completion: Completion | None  # None when the LLM was not called (no hits)


def source_label(hit: Hit) -> str:
    """`[rulebook] Title (page 12, printed 10)`; the page part only when known."""
    chunk = hit.chunk
    pages = []
    if chunk.metadata.get("page"):
        pages.append(f"page {chunk.metadata['page']}")
    if chunk.metadata.get("printed_page"):
        pages.append(f"printed {chunk.metadata['printed_page']}")
    where = f" ({', '.join(pages)})" if pages else ""
    return f"[{chunk.source}] {chunk.title}{where}"


def format_context(hits: Sequence[Hit]) -> str:
    return "\n\n".join(
        f"[{n}] {source_label(hit)}\n{hit.chunk.text}" for n, hit in enumerate(hits, start=1)
    )


def build_messages(
    question: str, hits: Sequence[Hit], *, system_prompt: str = SYSTEM_PROMPT
) -> list[Message]:
    return [
        Message("system", system_prompt),
        Message("user", f"Sources:\n\n{format_context(hits)}\n\nQuestion: {question}"),
    ]


def parse_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]:
    """Return (valid, invalid) cited source numbers, each sorted and unique."""
    numbers = {
        int(part) for group in _CITATION_RE.findall(text) for part in re.split(r"[,;]", group)
    }
    valid = sorted(n for n in numbers if 1 <= n <= n_sources)
    invalid = sorted(n for n in numbers if not 1 <= n <= n_sources)
    return valid, invalid


class Answerer:
    def __init__(
        self,
        searcher: Searcher,
        provider: LLMProvider,
        *,
        per_source: int | None = None,
        sources: Sequence[Source] | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        max_tokens: int = 1024,
    ) -> None:
        if per_source is not None and per_source < 1:
            raise ValueError("per_source must be at least 1")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        self._searcher = searcher
        self._provider = provider
        self._per_source = per_source
        self._sources = sources
        self._system_prompt = system_prompt
        self._max_tokens = max_tokens

    def answer(
        self,
        question: str,
        *,
        on_delta: Callable[[str], None] | None = None,
        on_sources: Callable[[list[Hit]], None] | None = None,
    ) -> Answer:
        """Retrieve, then ask the LLM. LLMError propagates to the caller.

        With `on_delta` and a provider that can stream, the answer is streamed and each piece
        of text goes to `on_delta`; otherwise `complete` is used. Citations come from the final
        text either way. `on_sources` gets the hits after the search, before the LLM call (not
        called when nothing was found), so a caller can render citations while streaming.
        """
        if not question.strip():
            raise ValueError("question must not be blank")
        hits = self._searcher.search(question, per_source=self._per_source, sources=self._sources)
        if not hits:
            return Answer(question, NO_CONTEXT_ANSWER, [], [], [], None)
        if on_sources is not None:
            on_sources(list(hits))
        messages = build_messages(question, hits, system_prompt=self._system_prompt)
        if on_delta is not None and isinstance(self._provider, StreamingProvider):
            completion = self._provider.stream(
                messages, on_delta=on_delta, max_tokens=self._max_tokens
            )
        else:
            completion = self._provider.complete(messages, max_tokens=self._max_tokens)
        cited, invalid = parse_citations(completion.text, len(hits))
        return Answer(question, completion.text, hits, cited, invalid, completion)
