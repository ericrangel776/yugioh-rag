import threading

import pytest

from yugioh_rag.demo import (
    DAY_SECONDS,
    MAX_QUESTION_CHARS,
    UsageLimiter,
    client_key,
    limit_message,
    source_line,
    sources_html,
    validate_question,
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
