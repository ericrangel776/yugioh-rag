import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from tests.conftest import load_fixture
from yugioh_rag.config import Settings
from yugioh_rag.ingestion.fetch import (
    FetchError,
    fetch_card_db,
    fetch_rulings,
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
