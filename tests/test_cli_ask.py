from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.retrieval.test_cli_retrieval import (
    CARD,
    RULEBOOK,
    FakeRetriever,
    data_dir,  # noqa: F401  (pytest fixture)
    fake_embedder,  # noqa: F401  (pytest fixture)
    fake_retriever,  # noqa: F401  (pytest fixture)
    make_index_with_mtime,
    write_chunks,
)
from yugioh_rag import cli
from yugioh_rag.config import Settings
from yugioh_rag.llm import Completion, LLMAuthError, LLMConfigError, LLMError, Message
from yugioh_rag.retrieval.embed import EmbedderError
from yugioh_rag.retrieval.index import IndexNotFoundError
from yugioh_rag.retrieval.search import IndexMismatchError, IndexReadError


class FakeProvider:
    name = "deepseek"
    model = "deepseek-chat"

    def __init__(self) -> None:
        self.replies: list[str | Exception] = []
        self.usage: tuple[int | None, int | None] = (2140, 182)
        self.calls: list[list[Message]] = []

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 1024) -> Completion:
        self.calls.append(list(messages))
        reply = self.replies.pop(0) if self.replies else "Each effect is a Chain Link [1]."
        if isinstance(reply, Exception):
            raise reply
        return Completion(reply, "deepseek-chat", *self.usage)


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    fake = FakeProvider()
    made: list[Settings] = []

    def factory(settings: Settings) -> FakeProvider:
        made.append(settings)
        return fake

    monkeypatch.setattr(cli, "make_provider", factory)
    return fake


@pytest.fixture
def retriever_count(
    fake_retriever: type[FakeRetriever],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> list[int]:
    """Counts Retriever constructions (wraps the FakeRetriever class)."""
    count = [0]

    def make(index_dir: Path, embedder: Any, **kwargs: Any) -> FakeRetriever:
        count[0] += 1
        return fake_retriever(index_dir, embedder, **kwargs)

    monkeypatch.setattr(cli, "Retriever", make)
    return count


def config_error(message: str) -> Any:
    def factory(settings: Settings) -> Any:
        raise LLMConfigError(message)

    return factory


# --- ask ---


def test_ask_prints_answer_sources_and_footer(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["ask", "What is a chain link?"]) == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        "Each effect is a Chain Link [1].",
        "",
        "Sources:",
        " * [1] [rulebook] Chain Links (page 34, printed 66)",
        "   [2] [card_text] Pot of Greed",
        "       https://example.test/pot",
        "model: deepseek-chat · tokens 2140 in / 182 out",
    ]
    assert captured.err == ""
    assert fake_retriever.calls == [
        {"query": "What is a chain link?", "per_source": None, "sources": None}
    ]
    assert "Question: What is a chain link?" in provider.calls[0][1].content


def test_ask_footer_without_token_counts(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider.usage = (None, None)
    assert cli.main(["ask", "q"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "model: deepseek-chat"


def test_ask_warns_about_invalid_citations(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider.replies = ["Yes [2][7]."]
    assert cli.main(["ask", "q"]) == 0
    captured = capsys.readouterr()
    assert "Warning: the answer cites [7], which is not one of the 2 sources." in captured.err
    assert " * [2] [card_text] Pot of Greed" in captured.out
    assert "   [1] [rulebook]" in captured.out


def test_ask_no_hits_prints_no_context_answer_without_calling_llm(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_retriever.hits = []
    assert cli.main(["ask", "best pizza?"]) == 0
    out = capsys.readouterr().out
    assert out.strip() == (
        "No relevant rules, card text, or rulings were found in the index for this question."
    )
    assert "Sources:" not in out
    assert provider.calls == []


def test_ask_show_context_prints_source_text(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["ask", "q", "--show-context"]) == 0
    out = capsys.readouterr().out
    assert "       Draw 2 cards." in out
    assert out.count("a Chain Link.") == 30


def test_ask_without_show_context_hides_source_text(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["ask", "q"]) == 0
    assert "Draw 2 cards." not in capsys.readouterr().out


def test_ask_k_and_sources_passed_through(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
) -> None:
    argv = ["ask", "q", "--k", "2", "--source", "card_text", "--source", "card_rulings"]
    assert cli.main(argv) == 0
    assert fake_retriever.calls == [
        {"query": "q", "per_source": 2, "sources": ["card_text", "card_rulings"]}
    ]


@pytest.mark.parametrize(
    "message",
    [
        "LLM_API_KEY is not set; add it to .env (see .env.example)",
        "unknown LLM_PROVIDER 'foo'; choose one of: deepseek",
    ],
)
def test_ask_config_error_exits_1_before_loading_index(
    data_dir: Path,  # noqa: F811
    retriever_count: list[int],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    message: str,
) -> None:
    monkeypatch.setattr(cli, "make_provider", config_error(message))
    assert cli.main(["ask", "q"]) == 1
    assert message in capsys.readouterr().err
    assert retriever_count == [0]


def test_ask_missing_key_with_real_registry(
    data_dir: Path,  # noqa: F811
    retriever_count: list[int],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The autouse fixture clears LLM_API_KEY and points ENV_FILE at a missing file.
    assert cli.main(["ask", "q"]) == 1
    assert "LLM_API_KEY is not set" in capsys.readouterr().err
    assert retriever_count == [0]


def test_ask_auth_error_exits_1(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider.replies = [LLMAuthError("401 bad key")]
    assert cli.main(["ask", "q"]) == 1
    assert capsys.readouterr().err.strip() == "deepseek rejected LLM_API_KEY."


def test_ask_llm_error_exits_1(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider.replies = [LLMError("Request timed out.")]
    assert cli.main(["ask", "q"]) == 1
    assert capsys.readouterr().err.strip() == "LLM request failed: Request timed out."


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (IndexNotFoundError("no index"), "yugioh-rag index"),
        (IndexMismatchError("index built with 'a'; run `yugioh-rag index`"), "built with 'a'"),
        (EmbedderError("could not load embedding model 'm'"), "could not load"),
    ],
)
def test_ask_index_errors_exit_1(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    message: str,
) -> None:
    fake_retriever.error = error
    assert cli.main(["ask", "q"]) == 1
    assert message in capsys.readouterr().err
    assert provider.calls == []


def test_ask_warns_when_index_stale(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    chunks = write_chunks(data_dir, [RULEBOOK, CARD])
    make_index_with_mtime(data_dir, chunks.stat().st_mtime - 100)
    assert cli.main(["ask", "q"]) == 0
    assert "may be stale" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv", [["ask", ""], ["ask", "   "], ["ask", "q", "--k", "0"], ["ask", "q", "--source", "x"]]
)
def test_ask_bad_arguments_exit_2(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    argv: list[str],
) -> None:
    with pytest.raises(SystemExit) as info:
        cli.main(argv)
    assert info.value.code == 2


# --- chat ---


def feed_input(monkeypatch: pytest.MonkeyPatch, lines: list[str | BaseException]) -> None:
    """Replace input() with a script; raises EOFError once the script runs out."""
    script: Iterator[str | BaseException] = iter(lines)

    def fake_input(prompt: str = "") -> str:
        item = next(script, EOFError())
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr("builtins.input", fake_input)


def test_chat_answers_questions_with_one_retriever(
    data_dir: Path,  # noqa: F811
    retriever_count: list[int],
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider.replies = ["First [1].", "Second [2]."]
    feed_input(monkeypatch, ["one?", "   ", "two?"])
    assert cli.main(["chat", "--k", "3"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Ask a rules question")
    assert "First [1]." in out
    assert "Second [2]." in out
    assert retriever_count == [1]
    assert [c["query"] for c in fake_retriever.calls] == ["one?", "two?"]
    assert all(c["per_source"] == 3 for c in fake_retriever.calls)


@pytest.mark.parametrize("word", ["exit", "QUIT", " Exit "])
def test_chat_exit_word_quits_0(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
    word: str,
) -> None:
    feed_input(monkeypatch, [word, "never asked?"])
    assert cli.main(["chat"]) == 0
    assert provider.calls == []


def test_chat_keyboard_interrupt_quits_0(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    feed_input(monkeypatch, [KeyboardInterrupt()])
    assert cli.main(["chat"]) == 0


def test_chat_continues_after_llm_error(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider.replies = [LLMError("rate limited"), "Recovered [1]."]
    feed_input(monkeypatch, ["one?", "two?"])
    assert cli.main(["chat"]) == 0
    captured = capsys.readouterr()
    assert "LLM request failed: rate limited" in captured.err
    assert "Recovered [1]." in captured.out


def test_chat_auth_error_exits_1(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider.replies = [LLMAuthError("401")]
    feed_input(monkeypatch, ["one?", "two?"])
    assert cli.main(["chat"]) == 1
    assert "deepseek rejected LLM_API_KEY." in capsys.readouterr().err
    assert len(provider.calls) == 1


def test_chat_config_error_exits_1_before_loading_index(
    data_dir: Path,  # noqa: F811
    retriever_count: list[int],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "make_provider", config_error("LLM_API_KEY is not set"))
    assert cli.main(["chat"]) == 1
    assert "LLM_API_KEY is not set" in capsys.readouterr().err
    assert retriever_count == [0]


# --- max distance ---


def test_ask_max_distance_flag_reaches_retriever(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
) -> None:
    assert cli.main(["ask", "What is a chain link?", "--max-distance", "0.2"]) == 0
    assert fake_retriever.max_distances == [0.2]


def test_ask_max_distance_defaults_to_setting(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
) -> None:
    assert cli.main(["ask", "What is a chain link?"]) == 0
    assert fake_retriever.max_distances == [0.3]


def test_ask_bad_max_distance_exits_1_without_llm_or_index(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["ask", "q", "--max-distance", "0"]) == 1
    assert "--max-distance must be a number > 0 or 'off', got '0'" in capsys.readouterr().err
    assert fake_retriever.max_distances == []
    assert provider.calls == []


def test_chat_max_distance_off_reaches_retriever(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt="": "exit")
    assert cli.main(["chat", "--max-distance", "off"]) == 0
    assert fake_retriever.max_distances == [None]


def test_ask_index_read_error_exits_1(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_retriever.search_error = IndexReadError("index changed; run `yugioh-rag index`")
    assert cli.main(["ask", "What is a chain link?"]) == 1
    assert "index changed" in capsys.readouterr().err
    assert provider.calls == []


def test_chat_index_read_error_exits_1(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_retriever.search_error = IndexReadError("index changed; run `yugioh-rag index`")
    feed_input(monkeypatch, ["What is a chain link?", "never asked"])
    assert cli.main(["chat"]) == 1
    assert "index changed" in capsys.readouterr().err
    assert len(fake_retriever.calls) == 1


def test_ask_name_match_on_by_default(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
) -> None:
    assert cli.main(["ask", "What does Pot of Greed do?"]) == 0
    assert fake_retriever.name_matches == [True]


def test_chat_no_name_match_flag(
    data_dir: Path,  # noqa: F811
    fake_retriever: type[FakeRetriever],  # noqa: F811
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt="": "exit")
    assert cli.main(["chat", "--no-name-match"]) == 0
    assert fake_retriever.name_matches == [False]
