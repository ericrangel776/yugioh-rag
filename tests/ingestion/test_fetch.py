import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.conftest import load_fixture
from yugioh_rag.config import Settings
from yugioh_rag.ingestion.fetch import (
    BATCH_SIZE,
    MAX_RETRY_AFTER_SECONDS,
    MIN_RETRY_SECONDS,
    RULINGS_PREFIX,
    FetchError,
    fetch_all_rulings,
    fetch_card_db,
    fetch_rulings,
    list_rulings_pages,
    make_client,
    select_card_names,
)
from yugioh_rag.ingestion.models import slugify

ASH = "Ash Blossom & Joyous Spring"
Handler = Callable[[httpx.Request], httpx.Response]


class FakeSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def client_for(handler: Handler, user_agent: str = "test-agent/1.0") -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), headers={"User-Agent": user_agent})


def rulings_ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=load_fixture("yugipedia_ash_blossom.json"))


def rulings_file(raw_dir: Path, name: str) -> Path:
    return raw_dir / "rulings" / f"{slugify(name)}.json"


def test_success_writes_rulings_file(raw_dir: Path) -> None:
    report = fetch_rulings(client_for(rulings_ok), [ASH], raw_dir, sleep=FakeSleep())
    assert report.fetched == 1 and report.failed == []
    record = json.loads(rulings_file(raw_dir, ASH).read_text(encoding="utf-8"))
    assert record["card"] == ASH
    assert record["missing"] is False
    assert record["page"] == "Card Rulings:Ash Blossom & Joyous Spring"
    assert record["url"] == "https://yugipedia.com/wiki/Card_Rulings:Ash_Blossom_%26_Joyous_Spring"
    assert "{{Ruling" in record["wikitext"]
    assert record["fetched_at"].endswith("Z")
    assert not list((raw_dir / "rulings").glob("*.tmp"))


def test_card_name_is_sent_as_encoded_query_param(raw_dir: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return rulings_ok(request)

    fetch_rulings(client_for(handler), [ASH], raw_dir, sleep=FakeSleep())
    assert seen[0].url.params["page"] == f"Card Rulings:{ASH}"
    assert seen[0].url.params["redirects"] == "1"
    assert b"%26" in seen[0].url.query


def test_redirected_page_stores_final_title(raw_dir: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = {"parse": {"title": "Card Rulings:Final Name", "wikitext": "* A ruling."}}
        return httpx.Response(200, json=body)

    fetch_rulings(client_for(handler), ["Old Name"], raw_dir, sleep=FakeSleep())
    record = json.loads(rulings_file(raw_dir, "Old Name").read_text(encoding="utf-8"))
    assert record["card"] == "Old Name"
    assert record["page"] == "Card Rulings:Final Name"
    assert record["url"].endswith("Card_Rulings:Final_Name")


def test_cached_file_is_not_requested(raw_dir: Path) -> None:
    fetch_rulings(client_for(rulings_ok), [ASH], raw_dir, sleep=FakeSleep())

    def fail(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not request a cached card")

    report = fetch_rulings(client_for(fail), [ASH], raw_dir, sleep=FakeSleep())
    assert (report.fetched, report.cached) == (0, 1)


def test_refresh_refetches_cached_file(raw_dir: Path) -> None:
    fetch_rulings(client_for(rulings_ok), [ASH], raw_dir, sleep=FakeSleep())
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return rulings_ok(request)

    report = fetch_rulings(client_for(handler), [ASH], raw_dir, refresh=True, sleep=FakeSleep())
    assert (report.fetched, report.cached, len(calls)) == (1, 0, 1)


def test_missingtitle_is_cached_as_missing(raw_dir: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=load_fixture("yugipedia_missing.json"))

    report = fetch_rulings(client_for(handler), ["Not A Card"], raw_dir, sleep=FakeSleep())
    assert (report.fetched, report.missing) == (0, 1)
    record = json.loads(rulings_file(raw_dir, "Not A Card").read_text(encoding="utf-8"))
    assert record["missing"] is True and record["wikitext"] == ""


def test_429_then_200_succeeds_after_retry(raw_dir: Path) -> None:
    ok = httpx.Response(200, json=load_fixture("yugipedia_ash_blossom.json"))
    responses = iter([httpx.Response(429), ok])
    sleep = FakeSleep()
    report = fetch_rulings(
        client_for(lambda r: next(responses)), [ASH], raw_dir, delay=0.5, sleep=sleep
    )
    assert report.fetched == 1 and report.failed == []
    assert sleep.calls == [0.5]


def test_zero_delay_still_waits_before_a_retry(raw_dir: Path) -> None:
    ok = httpx.Response(200, json=load_fixture("yugipedia_ash_blossom.json"))
    responses = iter([httpx.Response(429), ok])
    sleep = FakeSleep()
    report = fetch_rulings(
        client_for(lambda r: next(responses)), [ASH], raw_dir, delay=0, sleep=sleep
    )
    assert report.fetched == 1
    assert sleep.calls == [MIN_RETRY_SECONDS]


def test_retry_after_seconds_are_honoured(raw_dir: Path) -> None:
    ok = httpx.Response(200, json=load_fixture("yugipedia_ash_blossom.json"))
    responses = iter([httpx.Response(429, headers={"Retry-After": "3"}), ok])
    sleep = FakeSleep()
    fetch_rulings(client_for(lambda r: next(responses)), [ASH], raw_dir, delay=0.5, sleep=sleep)
    assert sleep.calls == [3.0]


def test_retry_after_is_capped(raw_dir: Path) -> None:
    ok = httpx.Response(200, json=load_fixture("yugipedia_ash_blossom.json"))
    responses = iter([httpx.Response(503, headers={"Retry-After": "3600"}), ok])
    sleep = FakeSleep()
    fetch_rulings(client_for(lambda r: next(responses)), [ASH], raw_dir, delay=0.5, sleep=sleep)
    assert sleep.calls == [MAX_RETRY_AFTER_SECONDS]


def test_retry_after_date_falls_back_to_backoff(raw_dir: Path) -> None:
    ok = httpx.Response(200, json=load_fixture("yugipedia_ash_blossom.json"))
    date = "Wed, 21 Oct 2026 07:28:00 GMT"
    responses = iter([httpx.Response(429, headers={"Retry-After": date}), ok])
    sleep = FakeSleep()
    fetch_rulings(client_for(lambda r: next(responses)), [ASH], raw_dir, delay=1.0, sleep=sleep)
    assert sleep.calls == [1.0]


def test_repeated_500_marks_failed_and_continues(raw_dir: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "Bad Card" in request.url.params["page"]:
            return httpx.Response(500)
        return rulings_ok(request)

    sleep = FakeSleep()
    report = fetch_rulings(client_for(handler), ["Bad Card", ASH], raw_dir, delay=1.0, sleep=sleep)
    assert report.failed == ["Bad Card"]
    assert report.fetched == 1
    assert not rulings_file(raw_dir, "Bad Card").exists()
    # three backoff waits, then the polite delay before the next card
    assert sleep.calls == [1.0, 2.0, 4.0, 1.0]


def test_network_error_is_retried_then_failed(raw_dir: Path) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ConnectTimeout("timed out", request=request)

    report = fetch_rulings(client_for(handler), [ASH], raw_dir, sleep=FakeSleep())
    assert report.failed == [ASH]
    assert len(calls) == 4


def test_other_4xx_is_not_retried(raw_dir: Path) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(403)

    report = fetch_rulings(client_for(handler), [ASH], raw_dir, sleep=FakeSleep())
    assert report.failed == [ASH] and len(calls) == 1


def test_unexpected_json_marks_failed(raw_dir: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"something": "else"})

    report = fetch_rulings(client_for(handler), [ASH], raw_dir, sleep=FakeSleep())
    assert report.failed == [ASH]


def test_make_client_sends_user_agent_with_30s_timeout(raw_dir: Path) -> None:
    settings = Settings(data_dir=raw_dir, user_agent="ua-under-test/9", request_delay_seconds=0)
    client = make_client(settings)
    request = client.build_request("GET", "https://example.invalid/")
    assert request.headers["User-Agent"] == "ua-under-test/9"
    assert client.timeout.read == 30.0


def test_user_agent_header_is_sent(raw_dir: Path) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["User-Agent"])
        return rulings_ok(request)

    fetch_rulings(client_for(handler, "ua-under-test/9"), [ASH], raw_dir, sleep=FakeSleep())
    assert seen == ["ua-under-test/9"]


def test_fetch_card_db_saves_response_and_uses_cache(raw_dir: Path) -> None:
    payload = load_fixture("ygoprodeck_ash_blossom.json")
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=payload)

    path = fetch_card_db(client_for(handler), raw_dir, sleep=FakeSleep())
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    fetch_card_db(client_for(handler), raw_dir, sleep=FakeSleep())
    assert len(calls) == 1
    fetch_card_db(client_for(handler), raw_dir, refresh=True, sleep=FakeSleep())
    assert len(calls) == 2


def test_fetch_card_db_rejects_unexpected_shape(raw_dir: Path) -> None:
    client = client_for(lambda r: httpx.Response(200, json={"error": "nope"}))
    with pytest.raises(FetchError):
        fetch_card_db(client, raw_dir, sleep=FakeSleep())


@pytest.fixture
def cardinfo(tmp_path: Path) -> Path:
    path = tmp_path / "cardinfo.json"
    cards = [{"name": n} for n in ("Alpha", "Beta", "Gamma")]
    path.write_text(json.dumps({"data": cards}), encoding="utf-8")
    return path


def test_select_names_uses_first_limit_in_file_order(cardinfo: Path) -> None:
    assert select_card_names(cardinfo, 2, None) == ["Alpha", "Beta"]
    assert select_card_names(cardinfo, 0, None) == []
    assert select_card_names(cardinfo, None, None) == ["Alpha", "Beta", "Gamma"]


def test_select_names_file_wins_and_skips_comments_and_blanks(
    cardinfo: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    names_file = tmp_path / "cards.txt"
    names_file.write_text("# my cards\n\n  Gamma  \nUnknown Card\n\n# end\n", encoding="utf-8")
    assert select_card_names(cardinfo, 1, names_file) == ["Gamma", "Unknown Card"]
    assert "Unknown Card" in caplog.text


# --- fetch --all-rulings: list namespace 3008, then batch-fetch revisions ---


def title(card: str) -> str:
    return f"{RULINGS_PREFIX}{card}"


def revisions_page(page_title: str, content: str = "* A ruling.") -> dict[str, Any]:
    return {"title": page_title, "revisions": [{"slots": {"main": {"content": content}}}]}


class FakeWiki:
    """MockTransport handler: serves an allpages listing and prop=revisions batches."""

    def __init__(self, cards: list[str], page_size: int = 500) -> None:
        self.titles = [title(c) for c in cards]
        self.page_size = page_size
        self.requests: list[httpx.Request] = []
        self.batches: list[list[str]] = []
        self.overrides: dict[str, dict[str, Any] | None] = {}  # None = leave out of response
        self.fail_titles: set[str] = set()  # a batch holding any of these answers 500

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        params = request.url.params
        if params.get("list") == "allpages":
            start = int(params.get("apcontinue", "0"))
            body: dict[str, Any] = {
                "query": {
                    "allpages": [
                        {"ns": 3008, "title": t}
                        for t in self.titles[start : start + self.page_size]
                    ]
                }
            }
            if start + self.page_size < len(self.titles):
                body["continue"] = {"apcontinue": str(start + self.page_size), "continue": "-||"}
            return httpx.Response(200, json=body)
        assert params["prop"] == "revisions"
        titles = params["titles"].split("|")
        self.batches.append(titles)
        if self.fail_titles.intersection(titles):
            return httpx.Response(500)
        pages = []
        for t in titles:
            page = self.overrides.get(t, revisions_page(t))
            if page is not None:
                pages.append(page)
        return httpx.Response(200, json={"query": {"pages": pages}})


def cards(n: int) -> list[str]:
    return [f"Card {i:03d}" for i in range(n)]


def test_listing_follows_continue_and_filters_namespace() -> None:
    wiki = FakeWiki(cards(5), page_size=3)
    titles = list_rulings_pages(client_for(wiki), delay=1.0, sleep=FakeSleep())
    assert titles == [title(c) for c in cards(5)]
    assert len(wiki.requests) == 2
    first, second = (r.url.params for r in wiki.requests)
    assert first["apnamespace"] == "3008"
    assert first["apfilterredir"] == "nonredirects"
    assert "apcontinue" not in first
    assert second["apcontinue"] == "3" and second["continue"] == "-||"
    assert second["apnamespace"] == "3008"


def test_listing_removes_duplicates_in_order() -> None:
    wiki = FakeWiki(["B", "A", "B"])
    assert list_rulings_pages(client_for(wiki), delay=0, sleep=FakeSleep()) == [
        title("B"),
        title("A"),
    ]


def test_listing_bad_shape_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"query": {}})

    with pytest.raises(FetchError):
        list_rulings_pages(client_for(handler), delay=0, sleep=FakeSleep())


def test_listing_failure_propagates_and_writes_nothing(raw_dir: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    with pytest.raises(FetchError):
        fetch_all_rulings(client_for(handler), raw_dir, sleep=FakeSleep())
    assert not (raw_dir / "rulings").exists()


def test_120_titles_fetch_in_three_batches(raw_dir: Path) -> None:
    wiki = FakeWiki(cards(120))
    report = fetch_all_rulings(client_for(wiki), raw_dir, sleep=FakeSleep())
    assert [len(b) for b in wiki.batches] == [50, 50, 20]
    assert wiki.batches[0][:2] == [title("Card 000"), title("Card 001")]
    assert (report.listed, report.fetched, report.cached, report.missing) == (120, 120, 0, 0)
    assert report.failed == []
    assert BATCH_SIZE == 50


def test_batch_titles_are_joined_with_pipes(raw_dir: Path) -> None:
    wiki = FakeWiki(["A", "B"])
    fetch_all_rulings(client_for(wiki), raw_dir, sleep=FakeSleep())
    params = wiki.requests[-1].url.params
    assert params["titles"] == "Card Rulings:A|Card Rulings:B"
    assert (params["rvprop"], params["rvslots"]) == ("content", "main")


def test_record_matches_per_card_shape(raw_dir: Path) -> None:
    fetch_rulings(client_for(rulings_ok), [ASH], raw_dir, sleep=FakeSleep())
    per_card = json.loads(rulings_file(raw_dir, ASH).read_text(encoding="utf-8"))

    wiki = FakeWiki([ASH])
    fetch_all_rulings(client_for(wiki), raw_dir, refresh=True, sleep=FakeSleep())
    batched = json.loads(rulings_file(raw_dir, ASH).read_text(encoding="utf-8"))

    assert batched.keys() == per_card.keys()
    assert batched["card"] == per_card["card"] == ASH
    assert batched["page"] == per_card["page"]
    assert batched["url"] == per_card["url"]
    assert batched["missing"] is False
    assert batched["wikitext"] == "* A ruling."
    assert batched["fetched_at"].endswith("Z")


def test_cached_files_are_not_requested(raw_dir: Path) -> None:
    fetch_all_rulings(client_for(FakeWiki(["A", "B"])), raw_dir, sleep=FakeSleep())
    wiki = FakeWiki(["A", "B", "C"])
    report = fetch_all_rulings(client_for(wiki), raw_dir, sleep=FakeSleep())
    assert wiki.batches == [[title("C")]]
    assert (report.listed, report.fetched, report.cached) == (3, 1, 2)


def test_files_from_per_card_fetch_count_as_cached(raw_dir: Path) -> None:
    fetch_rulings(client_for(rulings_ok), [ASH], raw_dir, sleep=FakeSleep())
    wiki = FakeWiki([ASH])
    report = fetch_all_rulings(client_for(wiki), raw_dir, sleep=FakeSleep())
    assert wiki.batches == []
    assert report.cached == 1


def test_refresh_requests_cached_files(raw_dir: Path) -> None:
    fetch_all_rulings(client_for(FakeWiki(["A"])), raw_dir, sleep=FakeSleep())
    wiki = FakeWiki(["A"])
    report = fetch_all_rulings(client_for(wiki), raw_dir, refresh=True, sleep=FakeSleep())
    assert wiki.batches == [[title("A")]]
    assert (report.fetched, report.cached) == (1, 0)


def test_missing_page_writes_missing_record(raw_dir: Path) -> None:
    wiki = FakeWiki(["Gone"])
    wiki.overrides[title("Gone")] = {"title": title("Gone"), "missing": True}
    report = fetch_all_rulings(client_for(wiki), raw_dir, sleep=FakeSleep())
    assert (report.missing, report.fetched, report.failed) == (1, 0, [])
    record = json.loads(rulings_file(raw_dir, "Gone").read_text(encoding="utf-8"))
    assert record["missing"] is True and record["wikitext"] == ""


@pytest.mark.parametrize(
    "page",
    [
        {"title": title("Bad"), "invalid": True, "invalidreason": "x"},
        {"title": title("Bad")},  # no revisions: the response was cut short
        None,  # absent from the response
    ],
    ids=["invalid", "no-content", "absent"],
)
def test_unusable_page_is_failed_and_not_written(raw_dir: Path, page: Any) -> None:
    wiki = FakeWiki(["Bad", "Good"])
    wiki.overrides[title("Bad")] = page
    report = fetch_all_rulings(client_for(wiki), raw_dir, sleep=FakeSleep())
    assert report.failed == ["Bad"]
    assert report.fetched == 1
    assert not rulings_file(raw_dir, "Bad").exists()
    assert rulings_file(raw_dir, "Good").exists()


def test_failed_batch_marks_its_cards_and_next_batch_runs(raw_dir: Path) -> None:
    wiki = FakeWiki(cards(60))
    wiki.fail_titles = {title("Card 007")}
    report = fetch_all_rulings(client_for(wiki), raw_dir, delay=1.0, sleep=FakeSleep())
    assert report.failed == cards(50)
    assert len(wiki.batches) == 5  # first batch tried 4 times (3 retries), then the second
    assert report.fetched == 10
    assert not rulings_file(raw_dir, "Card 000").exists()
    assert rulings_file(raw_dir, "Card 050").exists()


def test_sleeps_between_every_request(raw_dir: Path) -> None:
    wiki = FakeWiki(cards(60), page_size=40)
    sleep = FakeSleep()
    fetch_all_rulings(client_for(wiki), raw_dir, delay=1.0, sleep=sleep)
    assert len(wiki.requests) == 4  # 2 listing + 2 batches
    assert sleep.calls == [1.0, 1.0, 1.0]


def test_no_sleep_when_delay_is_zero(raw_dir: Path) -> None:
    sleep = FakeSleep()
    fetch_all_rulings(client_for(FakeWiki(cards(3))), raw_dir, delay=0, sleep=sleep)
    assert sleep.calls == []
