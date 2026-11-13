"""Download raw sources: the YGOPRODeck card database and Yugipedia rulings pages.

Everything here touches the network. Results are cached as files under raw_dir so
that ingestion can run offline and be re-run deterministically.
"""

import json
import logging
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

Sleep = Callable[[float], None]


class FetchError(Exception):
    """A request failed for good (after retries, or with a non-retryable response)."""


@dataclass
class FetchReport:
    fetched: int = 0
    cached: int = 0
    missing: int = 0
    failed: list[str] = field(default_factory=list)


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


def _get_with_retry(
    client: httpx.Client,
    url: str,
    params: dict[str, str] | None,
    *,
    delay: float,
    sleep: Sleep,
) -> Any:
    """GET url and return parsed JSON. Retries 429, 5xx and network errors with backoff."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.get(url, params=params)
        except httpx.TransportError as exc:
            reason = f"network error: {exc}"
        else:
            status = response.status_code
            if status == 429 or status >= 500:
                reason = f"HTTP {status}"
            elif status >= 400:
                raise FetchError(f"HTTP {status} from {url}")
            else:
                try:
                    return response.json()
                except ValueError as exc:
                    raise FetchError(f"invalid JSON from {url}") from exc
        if attempt < MAX_RETRIES:
            wait = delay * 2**attempt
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
        return {
            "card": name,
            "page": page,
            "url": _page_url(page),
            "missing": True,
            "wikitext": "",
            "fetched_at": _now(),
        }
    parsed = data.get("parse")
    if not isinstance(parsed, dict) or not isinstance(parsed.get("wikitext"), str):
        raise FetchError(f"unexpected response for {page!r}: {str(data)[:200]}")
    title = str(parsed.get("title") or page)
    return {
        "card": name,
        "page": title,
        "url": _page_url(title),
        "missing": False,
        "wikitext": parsed["wikitext"],
        "fetched_at": _now(),
    }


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
