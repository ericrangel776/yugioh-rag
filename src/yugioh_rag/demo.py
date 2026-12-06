"""Web-demo helpers with no UI dependency: usage limits, input checks and source rendering.

`web.py` (Streamlit) wires these together; everything here is plain Python so it is tested
without a browser or a Streamlit runtime.
"""

import html
import ipaddress
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from yugioh_rag.retrieval.search import Hit

MAX_QUESTION_CHARS = 300
HOUR_SECONDS = 3600.0
DAY_SECONDS = 86400

Decision = Literal["ok", "client", "daily"]

BADGES: dict[str, tuple[str, str]] = {  # source -> (label, CSS class)
    "rulebook": ("RULEBOOK", "yr-rulebook"),
    "card_rulings": ("RULING", "yr-ruling"),
    "card_text": ("CARD", "yr-card"),
}


class UsageLimiter:
    """Caps LLM-backed questions per client per sliding hour and in total per UTC day.

    `acquire` counts a question up front so concurrent sessions can't overshoot the daily cap;
    `refund` gives it back when the LLM call fails, so failures are free. Thread-safe.
    Counts live in memory and reset when the process restarts.
    """

    def __init__(self, hourly: int, daily: int, clock: Callable[[], float] = time.time) -> None:
        if hourly < 1 or daily < 1:
            raise ValueError("limits must be at least 1")
        self._hourly = hourly
        self._daily = daily
        self._clock = clock
        self._lock = threading.Lock()
        self._recent: dict[str, deque[float]] = {}
        self._day = self._day_of(clock())
        self._used_today = 0

    @staticmethod
    def _day_of(now: float) -> int:
        return int(now // DAY_SECONDS)

    def _roll(self, now: float) -> None:
        """Start a new day's count at the UTC day boundary. Caller holds the lock."""
        day = self._day_of(now)
        if day != self._day:
            self._day = day
            self._used_today = 0

    def _window(self, client: str, now: float) -> deque[float]:
        """The client's timestamps within the last hour. Caller holds the lock."""
        stamps = self._recent.setdefault(client, deque())
        while stamps and stamps[0] <= now - HOUR_SECONDS:
            stamps.popleft()
        return stamps

    def acquire(self, client: str) -> Decision:
        """ "ok" (and counted), or which limit blocks the question (nothing counted)."""
        with self._lock:
            now = self._clock()
            self._roll(now)
            stamps = self._window(client, now)
            if self._used_today >= self._daily:
                return "daily"
            if len(stamps) >= self._hourly:
                return "client"
            stamps.append(now)
            self._used_today += 1
            return "ok"

    def refund(self, client: str) -> None:
        """Undo the latest `acquire` for this client (its LLM call failed)."""
        with self._lock:
            stamps = self._recent.get(client)
            if stamps:
                stamps.pop()
                if self._used_today > 0:
                    self._used_today -= 1

    def remaining_today(self) -> int:
        with self._lock:
            self._roll(self._clock())
            return max(self._daily - self._used_today, 0)


def _valid_ip(value: str | None) -> str | None:
    """The normalized address, or None when `value` is not an IP address."""
    if not value:
        return None
    try:
        return str(ipaddress.ip_address(value.strip()))
    except ValueError:
        return None


def client_key(
    headers: Mapping[str, str], ip: str | None, session_id: str, *, trusted_proxies: int = 1
) -> str:
    """Who to count a question against.

    With `trusted_proxies` proxies in front of the app, the entry at position
    `-trusted_proxies` of X-Forwarded-For is the address the outermost trusted proxy saw; the
    entries before it are whatever the client sent, so they are never trusted. Falls back to the
    connection IP, then the browser session. `trusted_proxies=0` ignores the header.
    """
    if trusted_proxies >= 1:
        for name, value in headers.items():
            if name.lower() == "x-forwarded-for":
                entries = [entry.strip() for entry in value.split(",") if entry.strip()]
                if len(entries) >= trusted_proxies:
                    forwarded = _valid_ip(entries[-trusted_proxies])
                    if forwarded:
                        return f"ip:{forwarded}"
                break
    connection = _valid_ip(ip)
    if connection:
        return f"ip:{connection}"
    return f"session:{session_id}"


def validate_question(text: str) -> str | None:
    """A message to show instead of answering, or None when the question is fine."""
    stripped = text.strip()
    if not stripped:
        return "Type a question first."
    if len(stripped) > MAX_QUESTION_CHARS:
        return (
            f"Questions are limited to {MAX_QUESTION_CHARS} characters "
            f"(yours has {len(stripped)}). Try a shorter one."
        )
    return None


def _where(hit: Hit) -> str:
    meta = hit.chunk.metadata
    if meta.get("printed_page"):
        return f"p. {meta['printed_page']}"
    if meta.get("page"):
        return f"page {meta['page']}"
    return ""


def _safe_url(url: str) -> str | None:
    return url if url.startswith(("https://", "http://")) else None


def source_line(n: int, hit: Hit, *, cited: bool) -> str:
    """One source as HTML: type badge, number, title (linked when it has a URL), page.

    Never includes chunk text. All text is escaped.
    """
    chunk = hit.chunk
    label, css = BADGES.get(chunk.source, (chunk.source.upper(), "yr-other"))
    title = html.escape(chunk.title)
    url = _safe_url(chunk.metadata.get("url", ""))
    if url:
        title = (
            f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener">{title}</a>'
        )
    where = _where(hit)
    parts = [
        f'<span class="yr-badge {css}">{label}</span>',
        f'<span class="yr-num">[{n}]</span>',
        title,
    ]
    if where:
        parts.append(f'<span class="yr-where">{html.escape(where)}</span>')
    if cited:
        parts.append('<span class="yr-cited">cited</span>')
    return f'<div class="yr-src">{" ".join(parts)}</div>'


def sources_html(hits: Sequence[Hit], cited: Sequence[int] = ()) -> str:
    """All sources in order, numbered from 1 like the answer's [n] citations."""
    marked = set(cited)
    return "\n".join(source_line(n, hit, cited=n in marked) for n, hit in enumerate(hits, start=1))


def limit_message(decision: Decision, hourly: int) -> str:
    if decision == "client":
        return (
            f"You've reached the demo limit of {hourly} questions per hour. "
            "Here are the sources a full answer would use."
        )
    return (
        "The demo has used today's question budget (it resets at midnight UTC). "
        "Here are the sources a full answer would use."
    )


LLM_UNAVAILABLE = (
    "The language model is unavailable right now. Here are the sources a full answer would use."
)
NO_KEY = "This copy of the demo has no LLM key configured, so it shows the retrieved sources only."
