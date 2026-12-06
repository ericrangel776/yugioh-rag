"""Streamlit chat demo: the only module that imports `streamlit`.

Run locally from the repo root with `yugioh-rag web`. On Streamlit Community Cloud the entrypoint
is `deploy/streamlit/streamlit_app.py`, which calls `main()`. The theme lives in
`.streamlit/config.toml`; the small CSS below only styles this module's own classes.
"""

import html
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

import httpx
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from yugioh_rag.answer import Answerer, Searcher
from yugioh_rag.config import load_settings
from yugioh_rag.conversation import Conversation
from yugioh_rag.demo import (
    DEMO_MAX_TOKENS,
    DEMO_SYSTEM_PROMPT,
    LLM_UNAVAILABLE,
    NO_KEY,
    OFF_TOPIC_REPLY,
    SEARCH_UNAVAILABLE,
    TRUNCATED_NOTE,
    UsageLimiter,
    answer_html,
    client_key,
    limit_message,
    plain_html,
    session_gate,
    sources_html,
    validate_question,
    verdict_badge,
)
from yugioh_rag.llm import LLMConfigError, LLMError, LLMProvider, make_provider
from yugioh_rag.remote_index import IndexDownloadError, ensure_index
from yugioh_rag.retrieval.embed import EmbedderError, FastEmbedder
from yugioh_rag.retrieval.index import IndexNotFoundError
from yugioh_rag.retrieval.search import Hit, IndexMismatchError, IndexReadError, Retriever

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"  # the CLI's format
LOG_HANDLER_NAME = "yugioh_rag.web"

REPO_URL = "https://github.com/ericrangel776/yugioh-rag"
EXAMPLES = (
    "Can the player who goes first attack on their first turn?",
    "Can Ash Blossom & Joyous Spring be activated during the Damage Step?",
    "Can Monster Tokens be used as Xyz Material?",
    "What happens if both players reach 0 LP at the same time?",
)

AVATARS = {"user": ":material/person:", "assistant": ":material/menu_book:"}

CSS = """
<style>
.yr-title { font-family: "Cinzel", Georgia, serif; color: #C9A227; font-weight: 700;
  letter-spacing: 0.04em; font-size: 2.1rem; margin: 0; line-height: 1.2; }
.yr-tagline { color: #B9B4AC; margin: 0.25rem 0 0.75rem 0; }
.yr-rule { border: 0; height: 1px; margin: 0 0 1rem 0;
  background: linear-gradient(90deg, #C9A227, rgba(201, 162, 39, 0)); }
.yr-src { padding: 3px 0; line-height: 1.6; }
.yr-badge { display: inline-block; min-width: 4.8rem; text-align: center; padding: 0 8px;
  border-radius: 999px; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.06em;
  color: #0E1117; vertical-align: 1px; }
.yr-rulebook { background: #C9A227; }
.yr-ruling { background: #2DB3A0; }
.yr-card { background: #E08A2E; }
.yr-other { background: #A7ADB6; }
.yr-num { color: #A7ADB6; font-variant-numeric: tabular-nums; }
.yr-where { color: #A7ADB6; font-size: 0.85em; }
.yr-cited { color: #C9A227; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.06em;
  border: 1px solid #C9A227; border-radius: 4px; padding: 0 4px; margin-left: 4px; }
.yr-note { color: #B9B4AC; font-size: 0.85rem; }
.yr-chip { display: inline-block; min-width: 1.3em; padding: 0 0.35em; margin: 0 1px;
  border-radius: 999px; font-size: 0.72em; font-weight: 700; line-height: 1.45;
  text-align: center; color: #0E1117; vertical-align: 0.15em; cursor: help; }
.yr-bad { background: #A7ADB6; }
.yr-yes { background: #2DB3A0; }
.yr-no { background: #E5484D; }
.yr-src summary { cursor: pointer; }
.st-key-start button, .st-key-start button p { color: #0E1117; font-weight: 700; }
.yr-src p.yr-preview { color: #B9B4AC; font-size: 0.85rem; margin: 0.2rem 0 0.4rem 1.2rem; }
.yr-verdict { display: inline-block; padding: 0 10px; margin-bottom: 0.35rem;
  border-radius: 999px; font-size: 0.75rem; font-weight: 800; letter-spacing: 0.08em;
  color: #0E1117; }
</style>
"""


@dataclass
class Services:
    """Built once per server process and shared by every browser session."""

    searcher: Searcher
    provider: LLMProvider | None  # None: no LLM key, so retrieval-only
    answerer: Answerer | None
    limiter: UsageLimiter
    hourly_limit: int
    trusted_proxies: int = 1


def _secret_vars() -> dict[str, str]:
    """String values from Streamlit secrets (Community Cloud), or {} when there are none."""
    try:
        return {k: v for k, v in st.secrets.items() if isinstance(v, str)}
    except FileNotFoundError:  # includes StreamlitSecretNotFoundError
        return {}


def build_services() -> Services:
    settings = load_settings(extra_vars=_secret_vars())
    index_dir = settings.data_dir / "index"
    with httpx.Client(headers={"User-Agent": settings.user_agent}) as client:
        ensure_index(
            index_dir,
            settings.index_url,
            settings.index_token,
            settings.index_sha256,
            client=client,
        )
    retriever = Retriever(
        index_dir,
        FastEmbedder(settings.embed_model, settings.data_dir / "models"),
        max_distance=settings.max_distance,
        name_match=True,
    )
    provider: LLMProvider | None
    try:
        provider = make_provider(settings)
    except LLMConfigError:
        logger.warning("no usable LLM configuration; the demo runs retrieval-only")
        provider = None
    return Services(
        searcher=retriever,
        provider=provider,
        answerer=(
            Answerer(
                retriever,
                provider,
                system_prompt=DEMO_SYSTEM_PROMPT,
                max_tokens=DEMO_MAX_TOKENS,
            )
            if provider
            else None
        ),
        limiter=UsageLimiter(settings.demo_hourly_limit, settings.demo_daily_limit),
        hourly_limit=settings.demo_hourly_limit,
        trusted_proxies=settings.trusted_proxies,
    )


SERVICES_FACTORY: Callable[[], Services] = build_services  # tests swap in fakes
# Search failures after startup: the embedding model loads on the first query, and the index
# can change under a running process.
SEARCH_ERRORS = (EmbedderError, IndexReadError)
CLOCK: Callable[[], float] = time.monotonic  # for the per-session cooldown; tests swap it


@st.cache_resource(show_spinner=False)
def _shared_services() -> Services:
    return SERVICES_FACTORY()


def _load_services() -> Services:
    with st.spinner("Waking up: loading the rules index (first visit can take a minute)…"):
        try:
            return _shared_services()
        except (
            IndexDownloadError,
            IndexNotFoundError,
            IndexMismatchError,
            IndexReadError,
            EmbedderError,
        ):
            logger.exception("the demo could not load its search index")
            st.error("The demo couldn't load its search index. Please try again in a few minutes.")
            st.stop()
            raise  # unreachable: st.stop() ends the script run


def _session() -> dict[str, object]:
    state = st.session_state
    if "messages" not in state:
        state["messages"] = []
        state["conversation"] = None
        state["session_id"] = uuid.uuid4().hex
        state["human"] = False  # set by the "Start asking" button
        state["asked"] = 0  # questions past the session gate; kept by "New conversation"
        state["last_asked"] = None
    return {"messages": state["messages"], "session_id": state["session_id"]}


def _reset() -> None:
    st.session_state["messages"] = []
    st.session_state["conversation"] = None


def _client(trusted_proxies: int) -> str:
    headers = {k: v for k, v in st.context.headers.items()}
    ip = st.context.ip_address
    # A real server gives str | None; anything else (e.g. AppTest's stand-in) is ignored.
    return client_key(
        headers,
        ip if isinstance(ip, str) else None,
        str(st.session_state["session_id"]),
        trusted_proxies=trusted_proxies,
    )


def _message(role: str, content: str, body: str, sources: str = "", n: int = 0) -> dict[str, str]:
    """A chat message: raw text, its rendered (escaped) HTML, sources HTML and source count."""
    return {"role": role, "content": content, "html": body, "sources": sources, "n": str(n)}


def _search_failed() -> dict[str, str]:
    """The reply when search itself fails. Logged with the traceback; never shown to users."""
    logger.exception("search failed")
    return _message("assistant", SEARCH_UNAVAILABLE, plain_html(SEARCH_UNAVAILABLE))


def _sources_reply(services: Services, question: str, note: str) -> dict[str, str]:
    try:
        hits = services.searcher.search(question)
    except SEARCH_ERRORS:
        return _search_failed()
    return _message("assistant", note, plain_html(note), sources_html(hits), len(hits))


def respond(
    services: Services, question: str, on_partial: Callable[[str], None] | None = None
) -> dict[str, str]:
    """The assistant message for one question: text, sources HTML and a source count.

    With `on_partial`, the answer streams: `on_partial` gets the answer-so-far as safe HTML
    (with citation chips) after each piece. The returned message replaces it at the end; on an
    LLM error the partial text is dropped.
    """
    problem = validate_question(question)
    if problem:
        return _message("assistant", problem, plain_html(problem))
    question = question.strip()
    state = st.session_state
    now = CLOCK()
    gate = session_gate(state.get("last_asked"), int(state.get("asked", 0)), now)
    if gate:  # before the limiter: no search, no LLM call, nothing counted
        return _message("assistant", gate, plain_html(gate))
    state["last_asked"] = now
    state["asked"] = int(state.get("asked", 0)) + 1
    if services.answerer is None or services.provider is None:
        return _sources_reply(services, question, NO_KEY)
    client = _client(services.trusted_proxies)
    decision = services.limiter.acquire(client)
    if decision != "ok":
        return _sources_reply(services, question, limit_message(decision, services.hourly_limit))
    conversation = st.session_state.get("conversation")
    if not isinstance(conversation, Conversation):
        conversation = Conversation(services.answerer, services.provider)
        st.session_state["conversation"] = conversation
    hits: list[Hit] = []
    pieces: list[str] = []

    def keep_hits(found: list[Hit]) -> None:
        hits[:] = found

    def on_delta(piece: str) -> None:
        pieces.append(piece)
        if on_partial is not None:
            on_partial(answer_html("".join(pieces), hits))

    try:
        turn = conversation.ask(
            question, on_delta=on_delta if on_partial else None, on_sources=keep_hits
        )
    except LLMError:
        logger.exception("LLM call failed")
        services.limiter.refund(client)
        return _sources_reply(services, question, LLM_UNAVAILABLE)
    except SEARCH_ERRORS:
        services.limiter.refund(client)
        return _search_failed()
    answer, rewrite = turn.answer, turn.rewrite
    # Free only when no LLM call was made: no hits skips the answer call, but a follow-up's
    # rewrite call (a fallback one included) has already been paid for.
    if answer.completion is None and rewrite.completion is None and not rewrite.fallback:
        services.limiter.refund(client)
    content = answer.text
    if content.startswith(OFF_TOPIC_REPLY):  # counted: it cost an LLM call
        return _message("assistant", OFF_TOPIC_REPLY, plain_html(OFF_TOPIC_REPLY))
    body = verdict_badge(content) + answer_html(content, answer.sources)
    if answer.completion is not None and answer.completion.truncated:
        content = f"{content}\n\n{TRUNCATED_NOTE}"
        body += f'<p class="yr-note"><em>{html.escape(TRUNCATED_NOTE)}</em></p>'
    if rewrite.changed:
        content = f"{content}\n\nSearched as: {rewrite.question}"
        body += f'<p class="yr-note"><em>Searched as: {html.escape(rewrite.question)}</em></p>'
    return _message(
        "assistant",
        content,
        f'<div class="yr-reply">{body}</div>',
        sources_html(answer.sources, answer.cited),
        len(answer.sources),
    )


def _body(message: dict[str, str], slot: DeltaGenerator) -> None:
    """A message's text into `slot`, then its sources expander (if any) below it."""
    slot.markdown(message["html"], unsafe_allow_html=True)
    if message.get("sources"):
        with st.expander(f"Sources ({message['n']})"):
            st.markdown(message["sources"], unsafe_allow_html=True)


def _show(message: dict[str, str]) -> None:
    with st.chat_message(message["role"], avatar=AVATARS.get(message["role"])):
        _body(message, st.empty())


def _reply(services: Services, question: str) -> dict[str, str]:
    """Answer inside an assistant bubble, re-rendering the streamed text as it arrives."""
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        slot = st.empty()
        slot.markdown('<p class="yr-note">Searching the rules…</p>', unsafe_allow_html=True)

        def show_partial(partial: str) -> None:
            slot.markdown(partial, unsafe_allow_html=True)

        reply = respond(services, question, show_partial)
        _body(reply, slot)
    return reply


def _sidebar(services: Services) -> None:
    with st.sidebar:
        st.subheader("How it works")
        st.markdown(
            "- Hybrid search (local embeddings + BM25) finds rulebook sections, card text and "
            "card rulings.\n"
            "- An LLM answers **only** from those sources and cites them as [n].\n"
            "- If nothing relevant is found, it says so instead of guessing."
        )
        st.subheader("Demo limits")
        st.markdown(
            f"{services.hourly_limit} questions per visitor per hour. "
            f"Questions left today (all visitors): **{services.limiter.remaining_today()}**."
        )
        if st.button("New conversation", key="new_conversation", use_container_width=True):
            _reset()
            st.rerun()
        st.subheader("Sources and credits")
        st.markdown(
            "- Card rulings: [Yugipedia](https://yugipedia.com/), CC BY-SA 4.0\n"
            "- Card text: [YGOPRODeck](https://ygoprodeck.com/)\n"
            "- Official rulebook © Konami\n\n"
            f"[Source code on GitHub]({REPO_URL})"
        )
        st.markdown(
            '<p class="yr-note">Unofficial fan project, not affiliated with Konami.</p>',
            unsafe_allow_html=True,
        )


def setup_logging() -> None:
    """Show this package's INFO lines in the Streamlit process. Safe to call on every rerun.

    Streamlit never configures the root logger, so without this the `yugioh_rag` INFO lines
    (index download progress) are dropped. Only the package logger is touched.
    """
    package = logging.getLogger("yugioh_rag")
    package.setLevel(logging.INFO)
    if not any(h.get_name() == LOG_HANDLER_NAME for h in package.handlers):
        handler = logging.StreamHandler()
        handler.set_name(LOG_HANDLER_NAME)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        package.addHandler(handler)
    package.propagate = False  # printed once, even if a root handler is added later
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per request is noise


def main() -> None:
    setup_logging()
    st.set_page_config(page_title="Yu-Gi-Oh Rules Assistant", page_icon="🃏", layout="centered")
    st.html(CSS)
    st.html(
        '<h1 class="yr-title">YU-GI-OH RULES ASSISTANT</h1>'
        '<p class="yr-tagline">Ask a rules question. Answers cite the rulebook, card text and '
        "official rulings.</p>"
        '<hr class="yr-rule">'
    )
    session = _session()
    services = _load_services()
    _sidebar(services)
    if services.answerer is None:
        st.info(NO_KEY)

    messages = session["messages"]
    assert isinstance(messages, list)
    pending: str | None = None
    human = bool(st.session_state.get("human"))
    if not human:
        st.markdown(
            '<p class="yr-note">Click to start: a quick check that keeps scripts from using up '
            "the demo's daily question budget.</p>",
            unsafe_allow_html=True,
        )
        if st.button("Start asking", key="start", type="primary"):
            st.session_state["human"] = True
            st.rerun()
    if not messages:
        st.caption("Try one of these:")
        columns = st.columns(2)
        for i, example in enumerate(EXAMPLES):
            if columns[i % 2].button(
                example, key=f"example_{i}", use_container_width=True, disabled=not human
            ):
                pending = example
    for message in messages:
        _show(message)

    typed = st.chat_input("Ask about a rule or a card…", disabled=not human)
    question = typed if typed is not None else pending
    if question is None:
        return
    user_message = _message("user", question, plain_html(question))
    messages.append(user_message)
    _show(user_message)
    messages.append(_reply(services, question))
    if pending is not None:
        st.rerun()  # redraw without the example buttons


if __name__ == "__main__":  # `streamlit run src/yugioh_rag/web.py`
    main()
