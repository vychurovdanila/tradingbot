"""High-impact news and macro risk guard for the live trading bot.

:class:`NewsRiskGuard` polls two public, key-less feeds and turns them into
actionable :class:`NewsAlert` items:

* Public crypto RSS headlines (CoinDesk with a Cointelegraph fallback)
  filtered by the traded portfolio coins *and* crash/regulatory volatility
  keywords.
* The ForexFactory weekly calendar
  (``https://nfs.faireconomy.media/ff_calendar_thisweek.json``) filtered to
  ``USD`` ``High`` impact events that are about to print within the next
  :data:`MACRO_LOOKAHEAD_MINUTES` minutes.

Alerts are deduplicated through a ``seen_news`` SQLite table stored in the
existing live database (:attr:`bot.app.core.live_config.LiveConfig.db_path`),
so the same headline is reported exactly once and the table is pruned to a
week of history.

Network/transport failures are always swallowed: :meth:`NewsRiskGuard.poll_once`
logs a warning and returns an empty list so a feed outage can never crash the
trading loop. Russian text is used for the user-facing alert formatting helpers;
code, comments and log lines stay English (``AGENTS.md``).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import aiohttp
from loguru import logger

from bot.app.core.live_config import LiveConfig

__all__ = [
    "COIN_ALIASES",
    "MACRO_LOOKAHEAD_MINUTES",
    "PORTFOLIO_TAGS",
    "VOLATILITY_KEYWORDS",
    "NewsAlert",
    "NewsRiskGuard",
    "format_alert_ru",
]

# NOTE: ``_CRYPTO_NEWS_URL`` / ``_CRYPTO_NEWS_FALLBACK_URL`` are intentionally
# private module constants (not exported); the feed mock in
# ``tests/test_news_guard.py`` still addresses them as ``news_guard._CRYPTO_NEWS_URL``.


# --- Public feeds -----------------------------------------------------------
# Crypto headlines come from key-less public RSS feeds: CoinDesk first, with
# Cointelegraph as a fallback when the primary feed is unreachable or empty.
_CRYPTO_NEWS_URL: Final[str] = "https://www.coindesk.com/arc/outboundfeeds/rss/"
_CRYPTO_NEWS_FALLBACK_URL: Final[str] = "https://cointelegraph.com/rss"
_MACRO_CALENDAR_URL: Final[str] = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

# Per-request HTTP timeout (seconds) for the whole request/response cycle.
_HTTP_TIMEOUT: Final[int] = 30

# Portfolio symbols (Alpha-4 + BTC as the market driver) and the exchange tag.
# ``BYBIT`` is watched because an exchange-wide outage hits every position.
PORTFOLIO_TAGS: Final[frozenset[str]] = frozenset(
    {"ETH", "SOL", "DOGE", "XRP", "BTC", "BYBIT"}
)

# Headlines usually spell coins out ("Bitcoin", "Ethereum"), so each portfolio
# tag also matches its full name. The canonical tag is what ends up in
# ``NewsAlert.matched_tags``.
COIN_ALIASES: Final[dict[str, tuple[str, ...]]] = {
    "BTC": ("bitcoin",),
    "ETH": ("ethereum", "ether "),
    "SOL": ("solana",),
    "DOGE": ("dogecoin",),
    "XRP": ("ripple",),
    "BYBIT": (),
}

# Words that historically precede a volatility spike for the tracked coins.
VOLATILITY_KEYWORDS: Final[tuple[str, ...]] = (
    "hack",
    "exploit",
    "sec",
    "lawsuit",
    "etf",
    "ban",
    "outage",
    "halt",
    "liquidation",
    "delist",
    "emergency",
)

# Macro filter: only USD ``High`` impact events are considered.
_MACRO_CURRENCY: Final[str] = "USD"
_MACRO_IMPACT: Final[str] = "High"

# An event triggers the guard when it starts within this forward window ...
MACRO_LOOKAHEAD_MINUTES: Final[int] = 35

# ... and is still in the future (never re-alert an already started print).
_MACRO_MIN_MINUTES: Final[int] = 0

# Deduplication table and retention.
_SEEN_TABLE: Final[str] = "seen_news"
_CREATE_TABLE_SQL: Final[str] = f"""
CREATE TABLE IF NOT EXISTS {_SEEN_TABLE} (
    alert_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
)
"""
_SEEN_RETENTION_DAYS: Final[int] = 7

# Severity labels used by the alert formatter.
_SEVERITY_MACRO: Final[str] = "high"
_SEVERITY_CRYPTO: Final[str] = "medium"

# Attribution used when an RSS ``<channel>`` does not declare a title.
_CRYPTO_SOURCE_FALLBACK: Final[str] = "Crypto RSS"


@dataclass(frozen=True)
class NewsAlert:
    """A single deduplicated, high-impact notification.

    ``alert_id`` is a stable hash of the alert content so repeated polls of the
    same feed payload collapse into one alert. ``matched_tags`` lists the
    portfolio symbols and/or volatility keywords that fired, ``severity`` is
    ``"high"`` for macro prints and ``"medium"`` for crypto headlines.
    """

    alert_id: str
    title: str
    source: str
    url: str
    matched_tags: list[str] = field(default_factory=list)
    severity: str = _SEVERITY_CRYPTO


def _make_alert_id(kind: str, *parts: str) -> str:
    """Return a stable SHA-256 based alert id for ``kind`` and ``parts``."""
    payload = "|".join((kind, *parts)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_event_time(raw: str) -> datetime | None:
    """Parse an ISO-8601 calendar timestamp into an aware UTC datetime.

    Naive values are treated as UTC. Returns ``None`` for unparsable strings
    (the calendar uses placeholders such as ``"All Day"`` for some rows).
    """
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def format_alert_ru(alert: NewsAlert) -> str:
    """Render ``alert`` as a Russian HTML block ready for Telegram.

    Macro alerts expose the countdown in ``source``; crypto alerts list their
    matched tags so the operator sees *why* the headline fired.
    """
    if alert.severity == _SEVERITY_MACRO:
        header = "🚨 МАКРО-СОБЫТИЕ"
    else:
        header = "⚠️ НОВОСТЬ РЫНКА"
    tags = ", ".join(alert.matched_tags) if alert.matched_tags else "—"
    lines = [
        f"<b>{header}</b>",
        f"<b>{alert.title}</b>",
        f"Источник: {alert.source}",
        f"Теги: {tags}",
    ]
    if alert.url:
        lines.append(f'<a href="{alert.url}">Подробнее</a>')
    return "\n".join(lines)


class NewsRiskGuard:
    """Poll high-impact crypto news and macro events for the traded portfolio.

    The guard owns its own lazily created :class:`aiohttp.ClientSession` (reused
    across polls, optionally through ``proxy`` / ``config.telegram_proxy``) and
    a private SQLite connection for the :data:`_SEEN_TABLE` deduplication table.
    Call :meth:`close` on shutdown to release both resources.
    """

    def __init__(self, config: LiveConfig, proxy: str | None = None) -> None:
        self.config = config
        # ``proxy`` overrides the configured ``telegram_proxy`` when provided.
        self._proxy: str | None = proxy if proxy is not None else config.telegram_proxy
        self._session: aiohttp.ClientSession | None = None
        self._conn: sqlite3.Connection | None = None
        self._init_db()

    # --- lifecycle --------------------------------------------------------
    async def _get_session(self) -> aiohttp.ClientSession:
        """Return the shared HTTP session, creating it on first use."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=_HTTP_TIMEOUT)
            )
        return self._session

    async def close(self) -> None:
        """Close the HTTP session and the SQLite connection if open."""
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # --- persistence ------------------------------------------------------
    def _init_db(self) -> None:
        """Open (creating parent dirs) the SQLite DB and ensure the table."""
        path = Path(self.config.db_path)
        if path.parent and str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.execute(_CREATE_TABLE_SQL)
        self._conn.commit()

    def _prune_seen(self, now: datetime) -> None:
        """Delete deduplication rows older than :data:`_SEEN_RETENTION_DAYS`."""
        assert self._conn is not None
        cutoff = now - timedelta(days=_SEEN_RETENTION_DAYS)
        self._conn.execute(
            f"DELETE FROM {_SEEN_TABLE} WHERE created_at < ?",
            (cutoff.isoformat(),),
        )
        self._conn.commit()

    def _mark_seen(self, alert_id: str, now: datetime) -> bool:
        """Insert ``alert_id`` into the seen table; ``False`` if already there."""
        assert self._conn is not None
        cursor = self._conn.execute(
            f"INSERT OR IGNORE INTO {_SEEN_TABLE} (alert_id, created_at) VALUES (?, ?)",
            (alert_id, now.isoformat()),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    # --- HTTP -------------------------------------------------------------
    async def _fetch_json(self, url: str) -> Any:
        """GET ``url`` and return the decoded JSON payload.

        Transport errors and non-2xx responses propagate as exceptions; the
        caller (:meth:`collect_alerts`) converts them into a logged warning.
        """
        session = await self._get_session()
        kwargs: dict[str, Any] = {}
        if self._proxy:
            kwargs["proxy"] = self._proxy
        async with session.get(url, **kwargs) as response:
            if response.status != 200:
                raise aiohttp.ClientResponseError(
                    response.request_info,
                    response.history,
                    status=response.status,
                    message=f"unexpected status for {url}",
                )
            return await response.json(content_type=None)

    async def _fetch_text(self, url: str) -> str:
        """GET ``url`` and return the decoded response body as text.

        Used for the crypto RSS feeds, which return XML rather than JSON.
        Transport errors and non-2xx responses propagate as exceptions; the
        caller (:meth:`collect_alerts`) converts them into a logged warning.
        """
        session = await self._get_session()
        kwargs: dict[str, Any] = {}
        if self._proxy:
            kwargs["proxy"] = self._proxy
        async with session.get(url, **kwargs) as response:
            if response.status != 200:
                raise aiohttp.ClientResponseError(
                    response.request_info,
                    response.history,
                    status=response.status,
                    message=f"unexpected status for {url}",
                )
            return await response.text()

    # --- filtering --------------------------------------------------------
    @staticmethod
    def _parse_rss_items(xml_text: str) -> list[dict[str, Any]]:
        """Parse a standard RSS 2.0 document into plain news-item dicts.

        Every ``<item>`` is turned into ``{"title", "body", "link", "source"}``
        using the ``<title>``, ``<description>`` and ``<link>`` elements
        (``<pubDate>`` is part of the standard shape but unused for filtering);
        ``source`` is the channel-level ``<title>`` (e.g. ``"CoinDesk"``) with a
        neutral fallback when the feed omits it. Malformed XML is swallowed and
        yields an empty list so a broken feed can never break a poll cycle.
        """
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return []

        channel = root.find("channel")
        source = _CRYPTO_SOURCE_FALLBACK
        if channel is not None:
            source = (channel.findtext("title") or "").strip() or _CRYPTO_SOURCE_FALLBACK

        items: list[dict[str, Any]] = []
        for element in root.iter("item"):
            items.append(
                {
                    "title": (element.findtext("title") or "").strip(),
                    "body": (element.findtext("description") or "").strip(),
                    "link": (element.findtext("link") or "").strip(),
                    "source": source,
                }
            )
        return items

    @staticmethod
    def _crypto_items_to_alerts(items: list[dict[str, Any]]) -> list[NewsAlert]:
        """Convert RSS news items into alerts when they pass the filters.

        An item must mention at least one portfolio tag (ticker or coin name)
        *and* one volatility keyword; irrelevant altcoins and low-impact fluff
        are dropped. The resulting :class:`NewsAlert` uses exactly the same
        shape (title / source / url / matched tags / severity) as before.
        """
        alerts: list[NewsAlert] = []
        for item in items:
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            haystack = f"{title} {item.get('body') or ''}".lower()

            tags = sorted(
                tag
                for tag in PORTFOLIO_TAGS
                if tag.lower() in haystack
                or any(alias in haystack for alias in COIN_ALIASES.get(tag, ()))
            )
            if not tags:
                continue
            keywords = [word for word in VOLATILITY_KEYWORDS if word in haystack]
            if not keywords:
                continue

            source = str(item.get("source") or _CRYPTO_SOURCE_FALLBACK).strip()
            url = str(item.get("link") or item.get("url") or "")
            alerts.append(
                NewsAlert(
                    alert_id=_make_alert_id("crypto", title, source),
                    title=title,
                    source=source,
                    url=url,
                    matched_tags=[*tags, *keywords],
                    severity=_SEVERITY_CRYPTO,
                )
            )
        return alerts

    @staticmethod
    def _macro_to_alert(item: dict[str, Any], now: datetime) -> NewsAlert | None:
        """Convert a calendar event into an alert when it starts soon.

        Only ``USD`` ``High`` impact events inside the
        :data:`MACRO_LOOKAHEAD_MINUTES` forward window (and not yet started)
        are kept.
        """
        if str(item.get("country") or "").upper() != _MACRO_CURRENCY:
            return None
        if str(item.get("impact") or "").strip().lower() != _MACRO_IMPACT.lower():
            return None

        starts_at = _parse_event_time(str(item.get("date") or ""))
        if starts_at is None:
            return None
        minutes_left = (starts_at - now).total_seconds() / 60.0
        if not (_MACRO_MIN_MINUTES <= minutes_left <= MACRO_LOOKAHEAD_MINUTES):
            return None

        title = str(item.get("title") or "").strip()
        if not title:
            return None
        return NewsAlert(
            alert_id=_make_alert_id("macro", title, starts_at.isoformat()),
            title=title,
            source=f"USD · High · через {max(0, int(minutes_left))} мин",
            url="",
            matched_tags=[_MACRO_CURRENCY, _MACRO_IMPACT],
            severity=_SEVERITY_MACRO,
        )

    # --- orchestration ----------------------------------------------------
    async def _fetch_crypto_items(self) -> list[dict[str, Any]]:
        """Return crypto news items from the primary RSS feed or its fallback.

        CoinDesk is polled first; a transport error or an empty/malformed body
        falls through to Cointelegraph. If both feeds fail the last error is
        re-raised so :meth:`collect_alerts` logs it, otherwise an empty list is
        returned (which is itself a valid "no news" result).
        """
        last_error: Exception | None = None
        for feed_url in (_CRYPTO_NEWS_URL, _CRYPTO_NEWS_FALLBACK_URL):
            try:
                xml_text = await self._fetch_text(feed_url)
            except (TimeoutError, aiohttp.ClientError, OSError, ValueError) as exc:
                logger.warning("news guard: crypto RSS feed unavailable: {}", exc)
                last_error = exc
                continue
            items = self._parse_rss_items(xml_text)
            if items:
                return items
        if last_error is not None:
            raise last_error
        return []

    async def _fetch_macro_items(self) -> list[dict[str, Any]]:
        """Return the raw weekly calendar list (empty on unexpected shape)."""
        payload = await self._fetch_json(_MACRO_CALENDAR_URL)
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                return []
        if not isinstance(payload, list):
            return []
        return [item for item in payload if isinstance(item, dict)]

    async def collect_alerts(self) -> list[NewsAlert]:
        """Fetch both feeds and return every alert that passes the filters.

        No deduplication is applied here; a feed that fails (timeout, transport
        error, malformed body) is logged as a warning and treated as empty so
        the caller always receives a list.
        """
        now = datetime.now(UTC)
        try:
            crypto_items = await self._fetch_crypto_items()
        except (TimeoutError, aiohttp.ClientError, OSError, ValueError) as exc:
            logger.warning("news guard: crypto feed unavailable: {}", exc)
            crypto_items = []
        try:
            macro_items = await self._fetch_macro_items()
        except (TimeoutError, aiohttp.ClientError, OSError, ValueError) as exc:
            logger.warning("news guard: macro feed unavailable: {}", exc)
            macro_items = []

        alerts: list[NewsAlert] = []
        alerts.extend(self._crypto_items_to_alerts(crypto_items))
        for item in macro_items:
            macro_alert = self._macro_to_alert(item, now)
            if macro_alert is not None:
                alerts.append(macro_alert)
        return alerts

    async def poll_once(self) -> list[NewsAlert]:
        """Return newly seen high-impact alerts for the current poll cycle.

        Never raises: feed, transport and database errors are logged as
        warnings and result in an empty list. Alerts already stored in the
        ``seen_news`` table are dropped, and the table is pruned to the last
        7 days on every call.
        """
        now = datetime.now(UTC)
        try:
            alerts = await self.collect_alerts()
        except Exception as exc:  # noqa: BLE001 - a poll must never break the loop
            logger.warning("news guard: poll failed: {}", exc)
            return []

        fresh: list[NewsAlert] = []
        try:
            self._prune_seen(now)
            for alert in alerts:
                if self._mark_seen(alert.alert_id, now):
                    fresh.append(alert)
        except sqlite3.Error as exc:
            logger.warning("news guard: deduplication failed: {}", exc)
            return []

        if fresh:
            logger.info("news guard: {} new alert(s) after deduplication", len(fresh))
        return fresh
