import threading

import pytest

from yugioh_rag.answer import NO_CONTEXT_ANSWER, SYSTEM_PROMPT
from yugioh_rag.demo import (
    DAY_SECONDS,
    DEMO_MAX_TOKENS,
    DEMO_SYSTEM_PROMPT,
    GUARD,
    HOUR_SECONDS,
    LEAK_MARKERS,
    MAX_QUESTION_CHARS,
    MIN_SECONDS_BETWEEN_QUESTIONS,
    OFF_TOPIC_REPLY,
    PREVIEW_CHARS,
    SESSION_QUESTION_CAP,
    UsageLimiter,
    answer_html,
    chain_label,
    client_key,
    counter_html,
    limit_message,
    plain_html,
    preview_text,
    session_gate,
    source_line,
    sources_html,
    validate_question,
    verdict_badge,
)
from yugioh_rag.ingestion.models import Chunk, Source
from yugioh_rag.retrieval.search import Hit


class FakeClock:
    def __init__(self, now: float = 10 * DAY_SECONDS) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def hit(source: Source, title: str, text: str = "secret chunk text", **meta: str) -> Hit:
    return Hit(Chunk(f"{source}-{title}", source, title, text, dict(meta)), 0.01, 1, None)


# --- UsageLimiter ---


def test_limiter_allows_up_to_hourly_limit_then_blocks_client() -> None:
    limiter = UsageLimiter(hourly=2, daily=100, clock=FakeClock())
    assert limiter.acquire("a") == "ok"
    assert limiter.acquire("a") == "ok"
    assert limiter.acquire("a") == "client"


def test_limiter_counts_clients_separately() -> None:
    limiter = UsageLimiter(hourly=1, daily=100, clock=FakeClock())
    assert limiter.acquire("a") == "ok"
    assert limiter.acquire("b") == "ok"
    assert limiter.acquire("a") == "client"


def test_limiter_hour_window_slides() -> None:
    clock = FakeClock()
    limiter = UsageLimiter(hourly=1, daily=100, clock=clock)
    assert limiter.acquire("a") == "ok"
    clock.now += 3599
    assert limiter.acquire("a") == "client"
    clock.now += 1
    assert limiter.acquire("a") == "ok"


def test_limiter_daily_cap_blocks_everyone() -> None:
    limiter = UsageLimiter(hourly=10, daily=2, clock=FakeClock())
    assert limiter.acquire("a") == "ok"
    assert limiter.acquire("b") == "ok"
    assert limiter.acquire("c") == "daily"
    assert limiter.remaining_today() == 0


def test_limiter_daily_count_resets_at_utc_midnight() -> None:
    clock = FakeClock(10 * DAY_SECONDS + DAY_SECONDS - 1)  # 23:59:59 UTC
    limiter = UsageLimiter(hourly=10, daily=1, clock=clock)
    assert limiter.acquire("a") == "ok"
    assert limiter.acquire("b") == "daily"
    clock.now += 1  # 00:00:00 the next day
    assert limiter.remaining_today() == 1
    assert limiter.acquire("b") == "ok"


def test_limiter_blocked_question_is_not_counted() -> None:
    limiter = UsageLimiter(hourly=1, daily=5, clock=FakeClock())
    limiter.acquire("a")
    assert limiter.acquire("a") == "client"
    assert limiter.remaining_today() == 4


def test_limiter_refund_gives_the_question_back() -> None:
    limiter = UsageLimiter(hourly=1, daily=5, clock=FakeClock())
    assert limiter.acquire("a") == "ok"
    limiter.refund("a")
    assert limiter.remaining_today() == 5
    assert limiter.acquire("a") == "ok"


def test_limiter_refund_without_acquire_is_harmless() -> None:
    limiter = UsageLimiter(hourly=1, daily=5, clock=FakeClock())
    limiter.refund("nobody")
    assert limiter.remaining_today() == 5


def test_limiter_forgets_clients_idle_for_an_hour() -> None:
    clock = FakeClock()
    limiter = UsageLimiter(hourly=1, daily=100, clock=clock)
    limiter.acquire("idle")
    clock.now += 59 * 60
    limiter.acquire("recent")
    clock.now += 2 * 60  # "idle" last asked 61 minutes ago, "recent" 2 minutes ago
    limiter.acquire("new")
    assert limiter.tracked_clients() == 2  # "recent" and "new"
    assert limiter.acquire("recent") == "client"  # a kept client is still limited
    assert limiter.acquire("idle") == "ok"  # a forgotten one starts over, as it would anyway


def test_limiter_tracks_no_clients_after_a_long_quiet_spell() -> None:
    clock = FakeClock()
    limiter = UsageLimiter(hourly=5, daily=100, clock=clock)
    for n in range(50):
        limiter.acquire(f"visitor-{n}")
    clock.now += 2 * HOUR_SECONDS
    limiter.remaining_today()
    assert limiter.tracked_clients() == 0


@pytest.mark.parametrize(("hourly", "daily"), [(0, 5), (5, 0), (-1, 5)])
def test_limiter_rejects_non_positive_limits(hourly: int, daily: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        UsageLimiter(hourly=hourly, daily=daily)


def test_limiter_never_exceeds_daily_cap_under_concurrency() -> None:
    limiter = UsageLimiter(hourly=1000, daily=50, clock=FakeClock())
    results: list[str] = []
    lock = threading.Lock()

    def worker(n: int) -> None:
        for _ in range(20):
            decision = limiter.acquire(f"client-{n}")
            with lock:
                results.append(decision)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count("ok") == 50
    assert results.count("daily") == 150


# --- client_key ---


def test_client_key_ignores_spoofed_first_entry() -> None:
    # The client sent "1.2.3.4"; the one trusted proxy appended the real address.
    headers = {"X-Forwarded-For": "1.2.3.4, 203.0.113.7"}
    assert client_key(headers, "10.0.0.1", "s1") == "ip:203.0.113.7"


def test_client_key_single_entry_with_one_proxy() -> None:
    headers = {"X-Forwarded-For": " 203.0.113.7 "}
    assert client_key(headers, "10.0.0.1", "s1") == "ip:203.0.113.7"


def test_client_key_header_name_is_case_insensitive() -> None:
    assert client_key({"x-forwarded-for": "198.51.100.2"}, None, "s1") == "ip:198.51.100.2"


def test_client_key_two_proxies_takes_second_from_the_end() -> None:
    headers = {"X-Forwarded-For": "1.2.3.4, 203.0.113.7, 10.0.0.9"}
    assert client_key(headers, "10.0.0.1", "s1", trusted_proxies=2) == "ip:203.0.113.7"


def test_client_key_zero_proxies_ignores_the_header() -> None:
    headers = {"X-Forwarded-For": "203.0.113.7"}
    assert client_key(headers, "192.0.2.5", "s1", trusted_proxies=0) == "ip:192.0.2.5"
    assert client_key(headers, None, "s1", trusted_proxies=0) == "session:s1"


def test_client_key_too_few_entries_falls_back_to_connection_ip() -> None:
    headers = {"X-Forwarded-For": "203.0.113.7"}
    assert client_key(headers, "192.0.2.5", "s1", trusted_proxies=2) == "ip:192.0.2.5"


@pytest.mark.parametrize("entry", ["not-an-ip", "203.0.113.999", "unknown", "<script>"])
def test_client_key_invalid_entry_falls_back(entry: str) -> None:
    headers = {"X-Forwarded-For": f"1.2.3.4, {entry}"}
    assert client_key(headers, "192.0.2.5", "s1") == "ip:192.0.2.5"
    assert client_key(headers, None, "s1") == "session:s1"


def test_client_key_drops_empty_entries() -> None:
    headers = {"X-Forwarded-For": "1.2.3.4, 203.0.113.7, , "}
    assert client_key(headers, None, "s1") == "ip:203.0.113.7"


def test_client_key_normalizes_ipv6() -> None:
    headers = {"X-Forwarded-For": "2001:DB8:0:0:0:0:0:1"}
    assert client_key(headers, None, "s1") == "ip:2001:db8::1"


def test_client_key_falls_back_to_connection_ip() -> None:
    assert client_key({"X-Forwarded-For": "  "}, "192.0.2.5", "s1") == "ip:192.0.2.5"


def test_client_key_invalid_connection_ip_falls_back_to_session() -> None:
    assert client_key({}, "garbage", "abc") == "session:abc"


def test_client_key_falls_back_to_session() -> None:
    assert client_key({}, None, "abc") == "session:abc"
    assert client_key({}, "  ", "abc") == "session:abc"


# --- validate_question ---


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_validate_question_rejects_blank(text: str) -> None:
    assert validate_question(text) == "Type a question first."


def test_validate_question_accepts_exactly_the_limit() -> None:
    assert validate_question("x" * MAX_QUESTION_CHARS) is None


def test_validate_question_rejects_over_the_limit_with_length() -> None:
    message = validate_question("x" * (MAX_QUESTION_CHARS + 1))
    assert message is not None
    assert str(MAX_QUESTION_CHARS + 1) in message


def test_validate_question_ignores_surrounding_whitespace() -> None:
    assert validate_question("  " + "x" * MAX_QUESTION_CHARS + "  ") is None


# --- source rendering ---


def test_rulebook_source_shows_badge_number_title_and_printed_page() -> None:
    line = source_line(2, hit("rulebook", "Battle Phase", page="21", printed_page="37"), cited=True)
    assert 'class="yr-badge yr-rulebook">RULEBOOK<' in line
    assert "[2]" in line
    assert "Battle Phase" in line
    assert "p. 37" in line
    assert "yr-cited" in line


def test_source_falls_back_to_pdf_page() -> None:
    assert "page 21" in source_line(1, hit("rulebook", "Draw Phase", page="21"), cited=False)


def test_card_sources_link_their_url_and_get_their_badge() -> None:
    url = "https://yugipedia.com/wiki/Card_Rulings:Ash_Blossom_%26_Joyous_Spring"
    line = source_line(1, hit("card_rulings", "Ash Blossom & Joyous Spring", url=url), cited=False)
    assert ">RULING<" in line
    assert f'href="{url}"' in line
    assert "Ash Blossom &amp; Joyous Spring</a>" in line
    assert "yr-cited" not in line
    assert ">CARD<" in source_line(1, hit("card_text", "Duel Tower"), cited=False)


def test_source_never_includes_chunk_text() -> None:
    line = source_line(1, hit("rulebook", "Battle Phase", text="Konami rulebook prose"), cited=True)
    assert "Konami rulebook prose" not in line


def test_source_title_and_url_are_escaped() -> None:
    line = source_line(
        1,
        hit("card_text", "<script>alert(1)</script>", url='https://x.test/"onmouseover="bad'),
        cited=False,
    )
    assert "<script>" not in line
    assert '"onmouseover="' not in line


def test_non_http_url_is_not_linked() -> None:
    line = source_line(1, hit("card_text", "Pot of Greed", url="javascript:alert(1)"), cited=False)
    assert "href" not in line


def test_sources_html_numbers_from_one_and_marks_cited() -> None:
    hits = [hit("rulebook", "A"), hit("card_text", "B"), hit("card_rulings", "C")]
    rendered = sources_html(hits, cited=[2]).splitlines()
    assert len(rendered) == 3
    assert "[1]" in rendered[0] and "yr-cited" not in rendered[0]
    assert "[2]" in rendered[1] and "yr-cited" in rendered[1]
    assert "[3]" in rendered[2]


def test_sources_html_empty() -> None:
    assert sources_html([]) == ""


def test_limit_messages_name_the_limit() -> None:
    assert "10 questions per hour" in limit_message("client", 10)
    assert "midnight UTC" in limit_message("daily", 10)


# --- answer rendering ---

TWO = [hit("rulebook", "Battle Phase"), hit("card_rulings", 'Say "Hi" & <b>')]
CHIP_1 = '<span class="yr-chip yr-rulebook" title="RULEBOOK · Battle Phase">1</span>'
CHIP_2 = (
    '<span class="yr-chip yr-ruling" title="RULING · Say &quot;Hi&quot; &amp; &lt;b&gt;">2</span>'
)
BAD_CHIP = '<span class="yr-chip yr-bad" title="No such source">?</span>'


def test_answer_html_turns_citations_into_colored_chips() -> None:
    rendered = answer_html("Yes [1].", TWO)
    assert rendered == f'<div class="yr-answer"><p>Yes {CHIP_1}.</p></div>'


def test_answer_html_bare_citation_is_a_chip() -> None:
    assert answer_html("[1]", TWO) == f'<div class="yr-answer"><p>{CHIP_1}</p></div>'


def test_answer_html_chip_title_is_escaped_with_quotes() -> None:
    assert CHIP_2 in answer_html("[2]", TWO)


@pytest.mark.parametrize("text", ["See [3].", "See [0].", "See [99]."])
def test_answer_html_invalid_citation_is_a_muted_question_mark(text: str) -> None:
    assert answer_html(text, TWO) == f'<div class="yr-answer"><p>See {BAD_CHIP}.</p></div>'


def test_answer_html_only_invalid_citations() -> None:
    assert answer_html("[7][8]", TWO).count(BAD_CHIP) == 2


def test_answer_html_groups_and_adjacent_citations_give_one_chip_each() -> None:
    rendered = answer_html("A [1, 2]. B [1][3]. C [2; 1].", TWO)
    assert rendered.count('class="yr-chip') == 6
    assert rendered.count(BAD_CHIP) == 1


def test_answer_html_citation_inside_bold() -> None:
    assert f"<strong>see {CHIP_1}</strong>" in answer_html("**see [1]**", TWO)


def test_answer_html_italic_and_bold() -> None:
    rendered = answer_html("**Yes**, *usually*. 2 * 3 * 4 stays.", [])
    assert "<strong>Yes</strong>, <em>usually</em>. 2 * 3 * 4 stays." in rendered


@pytest.mark.parametrize(
    "text",
    [
        "<script>alert(1)</script>",
        "[click](javascript:alert(1))",
        "![x](https://evil.example/x.png)",
        '<img src=x onerror="alert(1)">',
        '<a href="https://evil.example">ruling</a>',
        "line one\n\n<script>x</script>\n- <img src=x>",
    ],
)
def test_answer_html_shows_markup_and_links_as_text(text: str) -> None:
    rendered = answer_html(text, TWO)
    assert "<script" not in rendered
    assert "<a " not in rendered
    assert "<img" not in rendered
    assert "\n" not in rendered  # one HTML block: st.markdown parses no Markdown inside it


def test_answer_html_does_not_unescape_entities() -> None:
    assert "&amp;lt; and &amp;amp;" in answer_html("&lt; and &amp;", [])


def test_answer_html_paragraphs_and_bullets() -> None:
    text = "No [1].\nSecond line.\n\nExceptions:\n- **A** [2]\n- B\n\nEnd."
    assert answer_html(text, TWO) == (
        '<div class="yr-answer">'
        f"<p>No {CHIP_1}.<br>Second line.</p>"
        "<p>Exceptions:</p>"
        f"<ul><li><strong>A</strong> {CHIP_2}</li><li>B</li></ul>"
        "<p>End.</p></div>"
    )


@pytest.mark.parametrize("text", ["", "  \n\n "])
def test_answer_html_empty(text: str) -> None:
    assert answer_html(text, TWO) == ""


def test_plain_html_escapes_without_formatting_or_chips() -> None:
    rendered = plain_html("**<b>x</b>** [1]\nnext")
    assert rendered == '<div class="yr-answer"><p>**&lt;b&gt;x&lt;/b&gt;** [1]<br>next</p></div>'
    assert plain_html("  ") == ""


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Yes, it can [1].", '<span class="yr-verdict yr-yes">YES</span>'),
        ("**No.** It cannot [1].", '<span class="yr-verdict yr-no">NO</span>'),
        ("You cannot attack [1].", '<span class="yr-verdict yr-no">NO</span>'),
        ("It depends on the card [1].", ""),
        (NO_CONTEXT_ANSWER, ""),
        (OFF_TOPIC_REPLY, ""),
        (f"{OFF_TOPIC_REPLY} No.", ""),
        ("I cannot find a ruling on this in the provided sources.", ""),
    ],
)
def test_verdict_badge(text: str, expected: str) -> None:
    assert verdict_badge(text) == expected


# --- source previews ---


def test_card_ruling_source_gets_a_collapsible_preview() -> None:
    line = source_line(
        1, hit("card_rulings", "Rapid Warrior", text="It can attack directly."), cited=True
    )
    assert line.startswith(
        '<div class="yr-src"><details><summary><span class="yr-badge yr-ruling">'
    )
    assert '</summary><p class="yr-preview">It can attack directly.</p></details></div>' in line


def test_card_text_source_gets_a_preview() -> None:
    line = source_line(1, hit("card_text", "Pot of Greed", text="Draw 2 cards."), cited=False)
    assert '<p class="yr-preview">Draw 2 cards.</p>' in line


@pytest.mark.parametrize("meta", [{}, {"page": "48", "printed_page": "46"}])
def test_rulebook_source_never_gets_a_preview_even_with_long_text(meta: dict[str, str]) -> None:
    text = "Konami rulebook prose " * 200
    line = source_line(1, hit("rulebook", "Tokens", text=text, **meta), cited=True)
    assert "Konami rulebook prose" not in line
    assert "<details" not in line and "yr-preview" not in line
    rendered = sources_html([hit("rulebook", "Tokens", text=text), hit("card_text", "B")])
    assert "Konami rulebook prose" not in rendered


def test_preview_is_escaped_and_has_no_chips() -> None:
    line = source_line(
        1, hit("card_rulings", "X", text="<script>x</script> see [1] & **b**"), cited=False
    )
    assert "&lt;script&gt;x&lt;/script&gt; see [1] &amp; **b**" in line
    assert "<script>" not in line and "yr-chip" not in line


def test_blank_card_text_gets_no_preview() -> None:
    assert "<details" not in source_line(1, hit("card_text", "X", text="  "), cited=False)


def test_preview_text_short_text_is_kept_with_whitespace_collapsed() -> None:
    assert preview_text("Draw\n\n2   cards.") == "Draw 2 cards."


def test_preview_text_cuts_at_a_word_boundary_and_adds_ellipsis() -> None:
    text = "word " * 100  # 500 chars
    preview = preview_text(text)
    assert preview.endswith("word…")
    assert len(preview) <= PREVIEW_CHARS + 1
    assert preview_text("abcdefghij klm", limit=12) == "abcdefghij…"


def test_preview_text_exactly_the_limit_is_not_cut() -> None:
    assert preview_text("x" * PREVIEW_CHARS) == "x" * PREVIEW_CHARS


def test_preview_text_one_long_word_is_cut_hard() -> None:
    assert preview_text("y" * 300) == "y" * PREVIEW_CHARS + "…"


# --- demo prompt ---


def test_demo_prompt_is_shared_prompt_plus_guard() -> None:
    assert DEMO_SYSTEM_PROMPT == SYSTEM_PROMPT + " " + GUARD
    assert DEMO_MAX_TOKENS == 600


def test_guard_asks_for_the_exact_off_topic_reply() -> None:
    assert f'"{OFF_TOPIC_REPLY}"' in GUARD


def test_leak_markers_come_from_guard_and_not_the_shared_prompt() -> None:
    assert len(LEAK_MARKERS) == 3
    for marker in LEAK_MARKERS:
        assert marker == marker.lower()
        assert marker in GUARD.lower()
        assert marker not in SYSTEM_PROMPT.lower()


# --- session gate ---


def test_session_gate_allows_the_first_question() -> None:
    assert session_gate(None, 0, 100.0) is None


def test_session_gate_cooldown_boundary() -> None:
    assert session_gate(100.0, 1, 100.0 + MIN_SECONDS_BETWEEN_QUESTIONS - 0.01) == (
        "Please wait a few seconds between questions."
    )
    assert session_gate(100.0, 1, 100.0 + MIN_SECONDS_BETWEEN_QUESTIONS) is None


def test_session_gate_cap_boundary() -> None:
    assert session_gate(None, SESSION_QUESTION_CAP - 1, 100.0) is None
    assert session_gate(None, SESSION_QUESTION_CAP, 100.0) == (
        f"This session has reached {SESSION_QUESTION_CAP} questions. Start a new one later."
    )


def test_session_gate_cap_wins_over_cooldown() -> None:
    message = session_gate(99.0, SESSION_QUESTION_CAP, 100.0)
    assert message is not None and "reached" in message


def test_friction_settings() -> None:
    assert (MIN_SECONDS_BETWEEN_QUESTIONS, SESSION_QUESTION_CAP) == (8, 30)


def test_chain_label_numbers_questions_and_resolutions() -> None:
    assert "Chain link <b>03</b>" in chain_label("user", 3)
    assert "yr-link-q" in chain_label("user", 3)
    assert "Resolution <b>03</b>" in chain_label("assistant", 3)
    assert "yr-link-a" in chain_label("assistant", 3)


@pytest.mark.parametrize(
    ("remaining", "pad", "digits"),
    [(187, "0", "187"), (7, "000", "7"), (0, "000", "0"), (12345, "", "12345"), (-3, "000", "0")],
)
def test_counter_pads_to_four_digits(remaining: int, pad: str, digits: str) -> None:
    shown = counter_html(remaining)
    assert f'<span class="yr-lp-pad">{pad}</span>{digits}</span>' in shown
    assert f'aria-label="{digits} questions left today"' in shown


@pytest.mark.parametrize(
    "internal",
    ["10.12.0.5", "172.16.3.4", "192.168.1.9", "100.64.0.1", "127.0.0.1", "169.254.0.2", "0.0.0.0"]
    + ["::1", "fd00::5", "fe80::1", "::ffff:10.0.0.7"],
)
def test_client_key_skips_internal_addresses(internal: str) -> None:
    # Streamlit Community Cloud: every forwarded entry and the connection are internal, so the
    # only per-visitor key left is the browser session.
    headers = {"X-Forwarded-For": f"10.1.2.3, {internal}"}
    assert client_key(headers, internal, "s1") == "session:s1"
    assert client_key(headers, "192.0.2.5", "s1") == "ip:192.0.2.5"
    assert client_key({}, internal, "s1") == "session:s1"


def test_client_key_cloud_shape_counts_sessions_separately() -> None:
    # The shape logged on Community Cloud: two private entries and a loopback connection.
    headers = {"X-Forwarded-For": "10.0.4.17, 10.0.9.2"}
    first = client_key(headers, "127.0.0.1", "browser-a")
    second = client_key(headers, "127.0.0.1", "browser-b")
    assert (first, second) == ("session:browser-a", "session:browser-b")


def test_client_key_does_not_fall_back_to_a_client_entry_when_the_trusted_one_is_internal() -> None:
    # "1.2.3.4" came from the client; skipping the internal trusted entry must not promote it.
    headers = {"X-Forwarded-For": "1.2.3.4, 10.0.0.9"}
    assert client_key(headers, None, "s1") == "session:s1"


def test_client_key_unmaps_ipv4_mapped_public_addresses() -> None:
    headers = {"X-Forwarded-For": "::ffff:203.0.113.7"}
    assert client_key(headers, None, "s1") == "ip:203.0.113.7"
