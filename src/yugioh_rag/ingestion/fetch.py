"""Download raw sources: the YGOPRODeck card database and Yugipedia rulings pages.

Everything here touches the network. Results are cached as files under raw_dir so
that ingestion can run offline and be re-run deterministically.
"""

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from yugioh_rag.config import Settings
from yugioh_rag.ingestion.models import slugify

logger = logging.getLogger(__name__)

CARDINFO_URL = "https://db.ygoprodeck.com/api/v7/cardinfo.php"
YUGIPEDIA_API = "https://yugipedia.com/api.php"
YUGIPEDIA_WIKI = "https://yugipedia.com/wiki/"
TIMEOUT_SECONDS = 30.0
MAX_RETRIES = 3
MIN_RETRY_SECONDS = 0.5  # first backoff wait even when the request delay is 0
MAX_RETRY_AFTER_SECONDS = 60.0  # longest Retry-After the fetcher will wait
RULINGS_NAMESPACE = 3008
RULINGS_PREFIX = "Card Rulings:"
BATCH_SIZE = 50  # MediaWiki's limit on titles per query for normal clients

Sleep = Callable[[float], None]


class FetchError(Exception):
    """A request failed for good (after retries, or with a non-retryable response)."""


@dataclass
class FetchReport:
    fetched: int = 0
    cached: int = 0
    missing: int = 0
    failed: list[str] = field(default_factory=list)
    listed: int = 0  # pages found by list_rulings_pages (all-rulings mode only)


def make_client(settings: Settings) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": settings.user_agent},
        timeout=TIMEOUT_SECONDS,
        follow_redirects=True,
    )


def cardinfo_path(raw_dir: Path) -> Path:
    return raw_dir / "cards" / "cardinfo.json"


def rulings_dir(raw_dir: Path) -> Path:
    return raw_dir / "rulings"


def write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON to path.tmp, then rename it over path so readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _retry_after_seconds(response: httpx.Response) -> float:
    """A Retry-After header given in seconds, capped; 0 when absent or an HTTP date."""
    try:
        seconds = float(response.headers.get("Retry-After", ""))
    except ValueError:
        return 0.0
    if not math.isfinite(seconds) or seconds < 0:
        return 0.0
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


def _get_with_retry(
    client: httpx.Client,
    url: str,
    params: dict[str, str] | None,
    *,
    delay: float,
    sleep: Sleep,
) -> Any:
    """GET url and return parsed JSON. Retries 429, 5xx and network errors with backoff.

    The backoff starts at `delay` (at least MIN_RETRY_SECONDS) and doubles; a numeric
    Retry-After header, capped at MAX_RETRY_AFTER_SECONDS, makes the wait longer.
    """
    for attempt in range(MAX_RETRIES + 1):
        retry_after = 0.0
        try:
            response = client.get(url, params=params)
        except httpx.TransportError as exc:
            reason = f"network error: {exc}"
        else:
            status = response.status_code
            if status == 429 or status >= 500:
                reason = f"HTTP {status}"
                retry_after = _retry_after_seconds(response)
            elif status >= 400:
                raise FetchError(f"HTTP {status} from {url}")
            else:
                try:
                    return response.json()
                except ValueError as exc:
                    raise FetchError(f"invalid JSON from {url}") from exc
        if attempt < MAX_RETRIES:
            wait = max(max(delay, MIN_RETRY_SECONDS) * 2**attempt, retry_after)
            logger.warning("%s from %s; retrying in %.1fs", reason, url, wait)
            sleep(wait)
    raise FetchError(f"{reason} from {url} after {MAX_RETRIES} retries")


def fetch_card_db(
    client: httpx.Client,
    raw_dir: Path,
    refresh: bool = False,
    *,
    sleep: Sleep = time.sleep,
) -> Path:
    """Save the full YGOPRODeck card database as-is. Skips the request if cached."""
    path = cardinfo_path(raw_dir)
    if path.exists() and not refresh:
        logger.info("Using cached %s", path)
        return path
    data = _get_with_retry(client, CARDINFO_URL, None, delay=1.0, sleep=sleep)
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise FetchError(f"unexpected response shape from {CARDINFO_URL}")
    write_json_atomic(path, data)
    logger.info("Saved %d cards to %s", len(data["data"]), path)
    return path


def _card_names(cardinfo: Path) -> list[str]:
    data = json.loads(cardinfo.read_text(encoding="utf-8"))
    return [str(card["name"]) for card in data.get("data", []) if card.get("name")]


def _dedupe(names: list[str]) -> list[str]:
    return list(dict.fromkeys(names))


def select_card_names(cardinfo_path: Path, limit: int | None, names_file: Path | None) -> list[str]:
    """Pick which cards to fetch rulings for. A names_file wins over limit."""
    if names_file is not None:
        lines = names_file.read_text(encoding="utf-8").splitlines()
        names = _dedupe(
            [s for s in (line.strip() for line in lines) if s and not s.startswith("#")]
        )
        if cardinfo_path.exists():
            known = set(_card_names(cardinfo_path))
            for name in names:
                if name not in known:
                    logger.warning("%r is not in the card database; fetching anyway", name)
        return names
    names = _dedupe(_card_names(cardinfo_path))
    return names if limit is None else names[: max(limit, 0)]


def _page_url(title: str) -> str:
    return YUGIPEDIA_WIKI + quote(title.replace(" ", "_"), safe=":/")


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ruling_record(card: str, page: str, wikitext: str, missing: bool) -> dict[str, Any]:
    """The JSON record saved per rulings page, the same for both fetch modes."""
    return {
        "card": card,
        "page": page,
        "url": _page_url(page),
        "missing": missing,
        "wikitext": wikitext,
        "fetched_at": _now(),
    }


def _fetch_one_ruling(
    client: httpx.Client, name: str, *, delay: float, sleep: Sleep
) -> dict[str, Any]:
    page = f"Card Rulings:{name}"
    params = {
        "action": "parse",
        "page": page,
        "prop": "wikitext",
        "format": "json",
        "formatversion": "2",
        "redirects": "1",
    }
    data = _get_with_retry(client, YUGIPEDIA_API, params, delay=delay, sleep=sleep)
    if not isinstance(data, dict):
        raise FetchError(f"unexpected response for {page!r}")
    error = data.get("error")
    if isinstance(error, dict) and error.get("code") == "missingtitle":
        return _ruling_record(name, page, "", missing=True)
    parsed = data.get("parse")
    if not isinstance(parsed, dict) or not isinstance(parsed.get("wikitext"), str):
        raise FetchError(f"unexpected response for {page!r}: {str(data)[:200]}")
    title = str(parsed.get("title") or page)
    return _ruling_record(name, title, parsed["wikitext"], missing=False)


def fetch_rulings(
    client: httpx.Client,
    names: list[str],
    raw_dir: Path,
    *,
    refresh: bool = False,
    delay: float = 1.0,
    sleep: Sleep = time.sleep,
) -> FetchReport:
    """Fetch one Yugipedia 'Card Rulings:' page per name into raw_dir/rulings/<slug>.json."""
    report = FetchReport()
    out_dir = rulings_dir(raw_dir)
    requested_any = False
    for name in names:
        path = out_dir / f"{slugify(name)}.json"
        if path.exists() and not refresh:
            report.cached += 1
            continue
        if requested_any and delay > 0:
            sleep(delay)
        requested_any = True
        try:
            record = _fetch_one_ruling(client, name, delay=delay, sleep=sleep)
        except FetchError as exc:
            logger.warning("Failed to fetch rulings for %r: %s", name, exc)
            report.failed.append(name)
            continue
        write_json_atomic(path, record)
        if record["missing"]:
            report.missing += 1
        else:
            report.fetched += 1
    return report


def list_rulings_pages(client: httpx.Client, *, delay: float, sleep: Sleep) -> list[str]:
    """Full titles ('Card Rulings:X') of every non-redirect page in namespace 3008, in API order.

    Follows the response's `continue` until there is none, sleeping `delay` between requests.
    Raises FetchError on a failed request or a bad response shape. Duplicates are removed.
    """
    params: dict[str, str] = {
        "action": "query",
        "list": "allpages",
        "apnamespace": str(RULINGS_NAMESPACE),
        "apfilterredir": "nonredirects",
        "aplimit": "max",
        "format": "json",
        "formatversion": "2",
    }
    titles: list[str] = []
    first = True
    while True:
        if not first and delay > 0:
            sleep(delay)
        first = False
        data = _get_with_retry(client, YUGIPEDIA_API, params, delay=delay, sleep=sleep)
        query = data.get("query") if isinstance(data, dict) else None
        pages = query.get("allpages") if isinstance(query, dict) else None
        if not isinstance(pages, list):
            raise FetchError(f"unexpected allpages response: {str(data)[:200]}")
        titles.extend(
            str(page["title"]) for page in pages if isinstance(page, dict) and page.get("title")
        )
        cont = data.get("continue")
        if not isinstance(cont, dict):
            return _dedupe(titles)
        params = {**params, **{str(k): str(v) for k, v in cont.items()}}


def _page_content(page: dict[str, Any]) -> str | None:
    """The wikitext at pages[i].revisions[0].slots.main.content, or None if absent."""
    revisions = page.get("revisions")
    if not isinstance(revisions, list) or not revisions or not isinstance(revisions[0], dict):
        return None
    slots = revisions[0].get("slots")
    main = slots.get("main") if isinstance(slots, dict) else None
    content = main.get("content") if isinstance(main, dict) else None
    return content if isinstance(content, str) else None


def fetch_all_rulings(
    client: httpx.Client,
    raw_dir: Path,
    *,
    refresh: bool = False,
    delay: float = 1.0,
    sleep: Sleep = time.sleep,
) -> FetchReport:
    """List every rulings page, then download the ones not cached, BATCH_SIZE per request.

    Files go to the same raw_dir/rulings/<slug>.json paths as fetch_rulings, so files from either
    mode count as cached. A FetchError while listing propagates; one in a batch marks that
    batch's cards failed and the next batch still runs.
    """
    report = FetchReport()
    titles = list_rulings_pages(client, delay=delay, sleep=sleep)
    report.listed = len(titles)
    out_dir = rulings_dir(raw_dir)

    todo: list[tuple[str, str, Path]] = []  # (title, card, path)
    for title in titles:
        card = title.removeprefix(RULINGS_PREFIX)
        path = out_dir / f"{slugify(card)}.json"
        if path.exists() and not refresh:
            report.cached += 1
        else:
            todo.append((title, card, path))

    for start in range(0, len(todo), BATCH_SIZE):
        batch = todo[start : start + BATCH_SIZE]
        if delay > 0:
            sleep(delay)  # the listing requests came before this one
        params = {
            "action": "query",
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "titles": "|".join(title for title, _, _ in batch),
            "format": "json",
            "formatversion": "2",
        }
        try:
            data = _get_with_retry(client, YUGIPEDIA_API, params, delay=delay, sleep=sleep)
            query = data.get("query") if isinstance(data, dict) else None
            pages = query.get("pages") if isinstance(query, dict) else None
            if not isinstance(pages, list):
                raise FetchError(f"unexpected revisions response: {str(data)[:200]}")
        except FetchError as exc:
            logger.warning("Failed to fetch a batch of %d rulings pages: %s", len(batch), exc)
            report.failed.extend(card for _, card, _ in batch)
            continue

        by_title = {str(p.get("title")): p for p in pages if isinstance(p, dict)}
        for title, card, path in batch:
            page = by_title.get(title)
            content = None if page is None or page.get("invalid") else _page_content(page)
            if page is not None and page.get("missing") and not page.get("invalid"):
                write_json_atomic(path, _ruling_record(card, title, "", missing=True))
                report.missing += 1
            elif content is None:
                logger.warning("No content returned for %r; will retry next run", title)
                report.failed.append(card)
            else:
                write_json_atomic(path, _ruling_record(card, title, content, missing=False))
                report.fetched += 1
    return report
