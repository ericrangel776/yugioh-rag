"""The Streamlit page, run headless with AppTest. Search and the LLM are fakes (no network)."""

import hashlib
import io
import logging
import re
import subprocess
import tarfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import httpx
import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from yugioh_rag import cli, web  # noqa: E402
from yugioh_rag.answer import Answerer  # noqa: E402
from yugioh_rag.config import Settings  # noqa: E402
from yugioh_rag.demo import (  # noqa: E402
    DEMO_MAX_TOKENS,
    DEMO_SYSTEM_PROMPT,
    NO_KEY,
    OFF_TOPIC_REPLY,
    SEARCH_UNAVAILABLE,
    SESSION_QUESTION_CAP,
    TRUNCATED_NOTE,
    UsageLimiter,
)
from yugioh_rag.ingestion.models import Chunk, Source  # noqa: E402
from yugioh_rag.llm import Completion, LLMError, Message  # noqa: E402
from yugioh_rag.remote_index import ensure_index  # noqa: E402
from yugioh_rag.retrieval.embed import EmbedderError  # noqa: E402
from yugioh_rag.retrieval.search import Hit, IndexReadError  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src" / "yugioh_rag"


def hit(source: Source, title: str) -> Hit:
    return Hit(Chunk(f"{source}-{title}", source, title, "chunk text never shown"), 0.01, 1, None)


HITS = [hit("rulebook", "Battle Phase"), hit("card_rulings", "Rapid Warrior")]
CHIP_1 = '<span class="yr-chip yr-rulebook" title="RULEBOOK · Battle Phase">1</span>'
ANSWER_HTML = f"No, you cannot attack {CHIP_1}."


class FakeSearcher:
    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits
        self.queries: list[str] = []

    def search(
        self, query: str, *, per_source: int | None = None, sources: Sequence[Source] | None = None
    ) -> list[Hit]:
        self.queries.append(query)
        return list(self.hits)


class FakeProvider:
    name = "fake"
    model = "fake-model"

    def __init__(
        self, reply: str | Exception = "No, you cannot attack [1].", *, truncated: bool = False
    ) -> None:
        self.reply = reply
        self.truncated = truncated
        self.calls = 0
        self.messages: list[Message] = []
        self.max_tokens = 0

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 1024) -> Completion:
        self.calls += 1
        self.messages = list(messages)
        self.max_tokens = max_tokens
        if isinstance(self.reply, Exception):
            raise self.reply
        return Completion(self.reply, self.model, 10, 5, truncated=self.truncated)


def make_services(
    *,
    hits: list[Hit] | None = None,
    provider: FakeProvider | None = None,
    hourly: int = 10,
    daily: int = 100,
    with_llm: bool = True,
) -> web.Services:
    searcher = FakeSearcher(HITS if hits is None else hits)
    llm = (provider or FakeProvider()) if with_llm else None
    return web.Services(
        searcher=searcher,
        provider=llm,
        answerer=Answerer(searcher, llm) if llm else None,
        limiter=UsageLimiter(hourly, daily),
        hourly_limit=hourly,
    )


def run_app() -> None:
    from yugioh_rag.web import main

    main()


@pytest.fixture(autouse=True)
def fresh_cache() -> Iterator[None]:
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    """`main()` runs setup_logging() in the pytest process; undo it so nothing leaks."""
    saved = [
        (log, log.level, list(log.handlers), log.propagate)
        for log in (logging.getLogger("yugioh_rag"), logging.getLogger("httpx"))
    ]
    yield
    for log, level, handlers, propagate in saved:
        log.setLevel(level)
        log.handlers[:] = handlers
        log.propagate = propagate


class FakeClock:
    """Moves `step` seconds on every reading, so the cooldown never fires unless step is small."""

    def __init__(self, step: float = 60.0) -> None:
        self.now = 1000.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(web, "CLOCK", fake)
    return fake


def start(
    monkeypatch: pytest.MonkeyPatch, services: web.Services, *, human: bool = True
) -> AppTest:
    """Open the page and, unless human=False, click "Start asking"."""
    monkeypatch.setattr(web, "SERVICES_FACTORY", lambda: services)
    app = AppTest.from_function(run_app, default_timeout=10)
    app.run()
    assert not app.exception, app.exception
    if human:
        app.button(key="start").click().run()
        assert not app.exception, app.exception
    return app


def ask(app: AppTest, question: str) -> AppTest:
    app.chat_input[0].set_value(question).run()
    assert not app.exception, app.exception
    return app


def texts(app: AppTest) -> str:
    return "\n".join(str(m.value) for m in app.markdown)


def test_page_shows_title_examples_and_sidebar(monkeypatch: pytest.MonkeyPatch) -> None:
    app = start(monkeypatch, make_services())
    shown = [b.label for b in app.button if b.key and b.key.startswith("example_")]
    assert sorted(shown) == sorted(web.EXAMPLES)  # AppTest lists them column by column
    assert "Questions left today (all visitors): **100**" in texts(app)
    assert "not affiliated with Konami" in texts(app)


def test_question_gets_answer_with_badged_cited_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    services = make_services()
    app = ask(start(monkeypatch, services), "Can I attack on my first turn?")
    rendered = texts(app)
    assert ANSWER_HTML in rendered
    assert '<span class="yr-verdict yr-no">NO</span>' in rendered
    assert "RULEBOOK" in rendered and "RULING" in rendered
    assert re.search(r"\[1\].*yr-cited", rendered)
    # Card rulings get a preview of their text; the rulebook's text is never shown.
    assert '<p class="yr-preview">chunk text never shown</p>' in rendered
    assert rendered.count("chunk text never shown") == 1
    assert app.expander[0].label == "Sources (2)"
    assert services.limiter.remaining_today() == 99


def test_example_button_asks_that_question(monkeypatch: pytest.MonkeyPatch) -> None:
    services = make_services()
    app = start(monkeypatch, services)
    app.button(key="example_0").click().run()
    assert not app.exception
    assert web.EXAMPLES[0] in texts(app)
    assert ANSWER_HTML in texts(app)
    assert not [b for b in app.button if b.key and b.key.startswith("example_")]


def test_blank_and_too_long_questions_are_refused_without_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    services = make_services()
    app = start(monkeypatch, services)
    ask(app, "x" * 301)
    assert "limited to 300 characters" in texts(app)
    assert isinstance(services.searcher, FakeSearcher)
    assert services.searcher.queries == []
    assert services.limiter.remaining_today() == 100


def test_hourly_limit_gives_sources_only_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FakeProvider()
    services = make_services(provider=provider, hourly=1)
    app = start(monkeypatch, services)
    ask(app, "First question?")
    ask(app, "Second question?")
    rendered = texts(app)
    assert "demo limit of 1 questions per hour" in rendered
    assert provider.calls == 1
    assert app.expander[-1].label == "Sources (2)"


def test_llm_failure_gives_sources_and_refunds(monkeypatch: pytest.MonkeyPatch) -> None:
    services = make_services(provider=FakeProvider(LLMError("timeout")))
    app = ask(start(monkeypatch, services), "Can I attack?")
    assert "language model is unavailable" in texts(app)
    assert services.limiter.remaining_today() == 100


def test_no_hits_is_not_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FakeProvider()
    services = make_services(hits=[], provider=provider)
    app = ask(start(monkeypatch, services), "Best pizza topping?")
    assert "No relevant rules" in texts(app)
    assert provider.calls == 0
    assert services.limiter.remaining_today() == 100


def test_cut_off_answer_gets_a_note(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FakeProvider("No, you cannot attack [1], unless", truncated=True)
    app = ask(start(monkeypatch, make_services(provider=provider)), "Can I attack?")
    assert TRUNCATED_NOTE in texts(app)


def test_finished_answer_has_no_cut_off_note(monkeypatch: pytest.MonkeyPatch) -> None:
    app = ask(start(monkeypatch, make_services()), "Can I attack?")
    assert TRUNCATED_NOTE not in texts(app)


def test_no_hit_follow_up_is_counted_because_the_rewrite_called_the_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = FakeProvider()
    services = make_services(provider=provider)
    app = ask(start(monkeypatch, services), "Tell me about Rapid Warrior.")
    assert isinstance(services.searcher, FakeSearcher)
    services.searcher.hits = []
    ask(app, "And the pizza?")
    assert "No relevant rules" in texts(app)
    assert provider.calls == 2  # answer, then the follow-up's rewrite
    assert services.limiter.remaining_today() == 98


class FailingSearcher(FakeSearcher):
    def __init__(self, error: Exception) -> None:
        super().__init__([])
        self.error = error

    def search(
        self, query: str, *, per_source: int | None = None, sources: Sequence[Source] | None = None
    ) -> list[Hit]:
        self.queries.append(query)
        raise self.error


SEARCH_ERRORS = [
    EmbedderError("could not load embedding model 'm': offline"),
    IndexReadError("chunks ['x'] were added to or removed from the index"),
]


@pytest.mark.parametrize("error", SEARCH_ERRORS, ids=["embedder", "index-read"])
def test_search_failure_shows_message_and_refunds(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    provider = FakeProvider()
    searcher = FailingSearcher(error)
    services = web.Services(
        searcher=searcher,
        provider=provider,
        answerer=Answerer(searcher, provider),
        limiter=UsageLimiter(10, 100),
        hourly_limit=10,
    )
    app = ask(start(monkeypatch, services), "Can I attack?")
    assert SEARCH_UNAVAILABLE in texts(app)
    assert "offline" not in texts(app) and "added to or removed" not in texts(app)
    assert provider.calls == 0
    assert services.limiter.remaining_today() == 100


@pytest.mark.parametrize("error", SEARCH_ERRORS, ids=["embedder", "index-read"])
def test_search_failure_without_llm_key_shows_message(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    services = web.Services(
        searcher=FailingSearcher(error),
        provider=None,
        answerer=None,
        limiter=UsageLimiter(10, 100),
        hourly_limit=10,
    )
    app = ask(start(monkeypatch, services), "Can I attack?")
    assert SEARCH_UNAVAILABLE in texts(app)


def test_without_llm_key_runs_retrieval_only(monkeypatch: pytest.MonkeyPatch) -> None:
    app = start(monkeypatch, make_services(with_llm=False))
    assert any(NO_KEY in str(i.value) for i in app.info)
    ask(app, "Can I attack?")
    assert app.expander[-1].label == "Sources (2)"


def test_follow_up_uses_history_and_shows_rewrite(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FakeProvider("Can Rapid Warrior attack directly?")  # also used as the answer
    app = start(monkeypatch, make_services(provider=provider))
    ask(app, "Tell me about Rapid Warrior.")
    ask(app, "Can it attack directly?")
    assert provider.calls == 3  # answer, rewrite, answer
    assert "Searched as: Can Rapid Warrior attack directly?" in texts(app)


def test_answer_html_is_escaped_and_never_makes_links(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = "Yes <script>alert(1)</script> [x](javascript:alert(1)) ![i](https://e.test/i.png) [1]"
    app = ask(start(monkeypatch, make_services(provider=FakeProvider(reply))), "<b>hi</b>")
    rendered = texts(app)
    assert "<script>" not in rendered and "<b>hi</b>" not in rendered
    assert "&lt;script&gt;" in rendered and "&lt;b&gt;hi&lt;/b&gt;" in rendered
    assert "<a " not in rendered
    assert "<img" not in rendered
    assert '<span class="yr-verdict yr-yes">YES</span>' in rendered


def test_off_topic_reply_has_no_sources_or_badge_and_is_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = FakeProvider(OFF_TOPIC_REPLY + " No, really.")
    services = make_services(provider=provider)
    app = ask(start(monkeypatch, services), "What is 17 times 23?")
    assistant = app.chat_message[1]
    shown = "\n".join(str(m.value) for m in assistant.markdown)
    assert OFF_TOPIC_REPLY in shown
    assert "No, really" not in shown
    assert "yr-verdict" not in shown
    assert not assistant.expander
    assert services.limiter.remaining_today() == 99
    assert app.session_state["messages"][-1]["sources"] == ""


def test_build_services_uses_the_demo_prompt_and_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings(data_dir=tmp_path, user_agent="t", request_delay_seconds=0.0)
    provider = FakeProvider()
    monkeypatch.setattr(web, "load_settings", lambda extra_vars: settings)
    monkeypatch.setattr(web, "ensure_index", lambda *args, **kwargs: None)
    monkeypatch.setattr(web, "FastEmbedder", lambda *args: object())
    monkeypatch.setattr(web, "Retriever", lambda *args, **kwargs: FakeSearcher(HITS))
    monkeypatch.setattr(web, "make_provider", lambda s: provider)
    monkeypatch.setattr(web, "_secret_vars", dict)
    services = web.build_services()
    assert services.answerer is not None
    services.answerer.answer("Can I attack?")
    assert provider.messages[0].content == DEMO_SYSTEM_PROMPT
    assert provider.max_tokens == DEMO_MAX_TOKENS
    assert services.trusted_proxies == settings.trusted_proxies


def test_chat_messages_use_themed_icons_not_default_avatars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = ask(start(monkeypatch, make_services()), "Can I attack?")
    user, assistant = app.chat_message[0], app.chat_message[1]
    assert (user.name, assistant.name) == ("user", "assistant")
    assert "link" in user.avatar
    assert "gavel" in assistant.avatar


def test_messages_are_numbered_as_chain_links(monkeypatch: pytest.MonkeyPatch) -> None:
    app = ask(start(monkeypatch, make_services()), "Can I attack?")
    app = ask(app, "What about on my second turn?")
    labels = [str(m.markdown[0].value) for m in app.chat_message]
    assert "Chain link <b>01</b>" in labels[0]
    assert "Resolution <b>01</b>" in labels[1]
    assert "Chain link <b>02</b>" in labels[2]
    assert "Resolution <b>02</b>" in labels[3]


def test_masthead_shows_questions_left_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    app = start(monkeypatch, make_services())
    shown = " ".join(str(h.proto.body) for h in app.get("html"))
    assert '<span class="yr-lp-pad">0</span>100' in shown


def test_new_conversation_clears_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    app = ask(start(monkeypatch, make_services()), "Can I attack?")
    app.button(key="new_conversation").click().run()
    assert not app.exception
    assert not app.chat_message
    assert app.session_state["conversation"] is None


def test_index_failure_shows_error_and_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    from yugioh_rag.remote_index import IndexDownloadError

    def broken() -> web.Services:
        raise IndexDownloadError("index download failed: HTTP 404")

    monkeypatch.setattr(web, "SERVICES_FACTORY", broken)
    app = AppTest.from_function(run_app, default_timeout=10)
    app.run()
    assert not app.exception
    assert "couldn't load its search index" in app.error[0].value
    assert "404" not in app.error[0].value
    assert not app.chat_input


# --- module boundaries and the CLI ---


def test_only_web_module_imports_streamlit() -> None:
    pattern = re.compile(r"^\s*(import streamlit|from streamlit)\b", re.MULTILINE)
    offenders = [
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == ["web.py"]


def test_cli_web_without_streamlit_explains_how_to_install(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    assert cli.main(["web"]) == 1
    assert "uv sync --extra demo" in capsys.readouterr().err


def test_cli_web_runs_streamlit_on_web_module(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(command: list[str], check: bool) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    assert cli.main(["web", "--port", "8600"]) == 0
    command = calls[0]
    assert command[1:4] == ["-m", "streamlit", "run"]
    assert Path(command[4]) == SRC / "web.py"
    assert command[5:9] == ["--server.port", "8600", "--server.address", "localhost"]


def test_cli_web_runs_headless_so_it_never_waits_for_the_email_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(command: list[str], check: bool) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    assert cli.main(["web"]) == 0
    command = calls[0]
    assert command[command.index("--server.headless") + 1] == "true"


class StreamingFake(FakeProvider):
    """Streams its reply in pieces; `fail_after` raises LLMError after that many pieces."""

    def __init__(self, reply: str = "No, you cannot attack [1].", fail_after: int | None = None):
        super().__init__(reply)
        self.fail_after = fail_after
        self.streamed = 0

    def stream(
        self,
        messages: Sequence[Message],
        *,
        on_delta: Callable[[str], None],
        max_tokens: int = 1024,
    ) -> Completion:
        self.streamed += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        text = self.reply
        for i, piece in enumerate(text.split(" ")):
            if self.fail_after is not None and i == self.fail_after:
                raise LLMError("stream dropped")
            on_delta(piece if i == 0 else " " + piece)
        return Completion(text, self.model, 10, 5)


def test_streamed_answer_renders_partials_with_chips_then_the_final_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rendered: list[tuple[str, int]] = []
    real = web.answer_html

    def spy(text: str, hits: Sequence[Hit]) -> str:
        rendered.append((text, len(hits)))
        return real(text, hits)

    monkeypatch.setattr(web, "answer_html", spy)
    provider = StreamingFake()
    services = make_services(provider=provider)
    app = ask(start(monkeypatch, services), "Can I attack on my first turn?")
    assert provider.streamed == 1 and provider.calls == 0
    partials = [text for text, n_hits in rendered if n_hits == 2]
    assert partials[:2] == ["No,", "No, you"]  # each delta re-rendered, with the hits
    assert ANSWER_HTML in texts(app)
    assert '<span class="yr-verdict yr-no">NO</span>' in texts(app)
    assert app.expander[0].label == "Sources (2)"
    assert services.limiter.remaining_today() == 99


def test_stream_failing_midway_shows_unavailable_and_refunds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    services = make_services(provider=StreamingFake(fail_after=2))
    app = ask(start(monkeypatch, services), "Can I attack?")
    shown = texts(app)
    assert "language model is unavailable" in shown
    assert "No, you" not in shown  # the partial text was replaced, not kept
    assert app.expander[-1].label == "Sources (2)"
    assert services.limiter.remaining_today() == 100


def test_stream_with_empty_text_shows_unavailable_and_refunds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    services = make_services(provider=StreamingFake(LLMError("empty response")))
    app = ask(start(monkeypatch, services), "Can I attack?")
    assert "language model is unavailable" in texts(app)
    assert services.limiter.remaining_today() == 100


# --- bot friction ---


def test_before_start_input_and_examples_are_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    app = start(monkeypatch, make_services(), human=False)
    assert app.chat_input[0].disabled
    examples = [b for b in app.button if b.key and b.key.startswith("example_")]
    assert examples and all(b.disabled for b in examples)
    assert app.button(key="start").label == "Start asking"
    assert "keeps scripts from using up" in texts(app)


def test_start_asking_enables_input_and_hides_the_button(monkeypatch: pytest.MonkeyPatch) -> None:
    app = start(monkeypatch, make_services())
    assert app.session_state["human"] is True
    assert not app.chat_input[0].disabled
    assert not [b for b in app.button if b.key == "start"]
    assert not any(b.disabled for b in app.button if b.key and b.key.startswith("example_"))


def test_cooldown_blocks_a_quick_second_question_without_search_or_count(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    clock.step = 1.0  # one second between readings
    provider = FakeProvider()
    services = make_services(provider=provider)
    app = start(monkeypatch, services)
    ask(app, "First question?")
    ask(app, "Second question?")
    assert "Please wait a few seconds between questions." in texts(app)
    assert provider.calls == 1
    assert isinstance(services.searcher, FakeSearcher)
    assert services.searcher.queries == ["First question?"]
    assert services.limiter.remaining_today() == 99


def test_session_cap_stops_questions_without_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = FakeProvider()
    services = make_services(provider=provider)
    app = start(monkeypatch, services)
    app.session_state["asked"] = SESSION_QUESTION_CAP
    ask(app, "One more?")
    assert f"This session has reached {SESSION_QUESTION_CAP} questions." in texts(app)
    assert provider.calls == 0
    assert services.limiter.remaining_today() == 100


def test_invalid_question_skips_the_session_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    app = start(monkeypatch, make_services())
    ask(app, "x" * 301)
    assert app.session_state["asked"] == 0
    assert app.session_state["last_asked"] is None


def test_new_conversation_keeps_human_cap_and_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    app = ask(start(monkeypatch, make_services()), "Can I attack?")
    last = app.session_state["last_asked"]
    app.button(key="new_conversation").click().run()
    assert app.session_state["human"] is True
    assert app.session_state["asked"] == 1
    assert app.session_state["last_asked"] == last
    assert not app.chat_input[0].disabled


def web_handlers() -> list[logging.Handler]:
    package = logging.getLogger("yugioh_rag")
    return [h for h in package.handlers if h.get_name() == web.LOG_HANDLER_NAME]


def test_setup_logging_shows_index_download_info_without_the_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    token = "github_pat_never-printed"
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo("index/chroma.sqlite3")
        info.size = 2
        tar.addfile(info, io.BytesIO(b"db"))
    archive = buffer.getvalue()
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=archive))
    )
    web.setup_logging()
    index = tmp_path / "index"
    url = "https://api.github.test/repos/o/r/releases/assets/1"
    assert ensure_index(index, url, token, hashlib.sha256(archive).hexdigest(), client=client)
    err = capsys.readouterr().err
    assert "INFO yugioh_rag.remote_index: downloading the search index" in err
    assert f"INFO yugioh_rag.remote_index: search index ready at {index}" in err
    assert token not in err


def test_setup_logging_twice_keeps_one_handler_and_leaves_root_alone() -> None:
    root = logging.getLogger()
    root_before = (root.level, list(root.handlers))
    web.setup_logging()
    web.setup_logging()
    assert len(web_handlers()) == 1
    assert logging.getLogger("yugioh_rag").level == logging.INFO
    assert logging.getLogger("yugioh_rag").propagate is False
    assert logging.getLogger("httpx").level == logging.WARNING
    assert (root.level, list(root.handlers)) == root_before


def test_page_reruns_do_not_add_log_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    app = start(monkeypatch, make_services())
    ask(app, "Can I attack?")
    assert len(web_handlers()) == 1
