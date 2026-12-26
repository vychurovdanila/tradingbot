"""High-impact news and macro risk guard with a GigaChat AI analyst.

:class:`NewsRiskGuard` polls two public, key-less feeds and turns them into
actionable :class:`NewsAlert` items:

* Public crypto RSS headlines (CoinDesk with a Cointelegraph fallback)
  filtered by the traded portfolio coins *and* crash/regulatory volatility
  keywords. Items older than :data:`NEWS_MAX_AGE` are dropped and duplicate
  stories covering the same event are suppressed by a token-overlap Jaccard
  check (:meth:`NewsRiskGuard._is_similar_headline`).
* The ForexFactory weekly calendar
  (``https://nfs.faireconomy.media/ff_calendar_thisweek.json``) filtered to
  ``USD`` ``High`` impact events that are about to print within the next
  :data:`MACRO_LOOKAHEAD_MINUTES` minutes.

Fresh crypto headlines are handed to the GigaChat AI analyst
(:meth:`NewsRiskGuard._analyze_with_gigachat`), which translates the story into
unique Russian and returns a structured JSON verdict (``risk_verdict``,
``affected_coins``, ``ru_title``, ``ru_tldr``, ``ru_market_impact``,
``ru_risk_comment``) attached to the alert. The client authenticates with
:envvar:`GIGACHAT_AUTH_KEY` / :envvar:`GIGACHAT_SCOPE` / :envvar:`GIGACHAT_MODEL`
(read strictly through :func:`os.getenv`), caching the OAuth token for
:data:`_GIGACHAT_TOKEN_TTL_SECONDS`. When :envvar:`GIGACHAT_AUTH_KEY` is unset
the AI step is skipped safely: non-critical RSS noise is dropped without ever
emitting English boilerplate.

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
import html
import json
import os
import re
import sqlite3
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Final
from uuid import uuid4

import aiohttp
from loguru import logger

from bot.app.core.live_config import LiveConfig

__all__ = [
    "COIN_ALIASES",
    "MACRO_LOOKAHEAD_MINUTES",
    "NEWS_MAX_AGE",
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

# --- Freshness & deduplication ---------------------------------------------
# Only headlines published within this window are considered live news; stale
# items (mirrored/archived stories) are dropped so the AI analyst never wastes a
# call on an old event.
NEWS_MAX_AGE: Final[timedelta] = timedelta(hours=2)

# Duplicate suppression: two headlines are treated as the same story when their
# token-set Jaccard overlap exceeds this threshold, checked against the titles
# seen in the last :data:`_SIMILARITY_LOOKBACK_HOURS` hours.
_SIMILARITY_THRESHOLD: Final[float] = 0.45
_SIMILARITY_LOOKBACK_HOURS: Final[int] = 24

# Minimum token count before the Jaccard overlap is trusted (very short
# headlines collapse to a handful of tokens and would over-match).
_SIMILARITY_MIN_TOKENS: Final[int] = 3

# --- GigaChat AI analyst ----------------------------------------------------
# OAuth2 endpoint issues short-lived bearer tokens; ``ngw`` sits on a private CA
# so certificate verification is disabled (``ssl=False``) per the Sber SDK.
_GIGACHAT_OAUTH_URL: Final[str] = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
_GIGACHAT_CHAT_URL: Final[str] = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
# Sber tokens live ~30 min; refresh a little early to stay ahead of expiry.
_GIGACHAT_TOKEN_TTL_SECONDS: Final[int] = 25 * 60
# ``temperature=0.2`` keeps the verdict deterministic, not chatty.
_GIGACHAT_TEMPERATURE: Final[float] = 0.2

# Stable punctuation/stop-word noise stripped before headline tokenisation.
_HEADLINE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+")
_HTML_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<[^>]+>")

# Words ignored by the duplicate-similarity token sets (English filler that
# carries no signal about *which* event a headline describes).
_HEADLINE_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "as",
        "at", "by", "is", "are", "was", "were", "be", "with", "from", "after",
        "over", "its", "it", "this", "that", "new", "says", "said", "amid",
        "up", "down", "out", "into", "will", "has", "have", "had", "not",
    }
)

# The only verdicts the analyst may return; anything else degrades to INFO_ONLY.
_RISK_VERDICTS: Final[frozenset[str]] = frozenset(
    {"PAUSE_PORTFOLIO", "PAUSE_COIN", "INFO_ONLY"}
)

# System prompt: frames GigaChat as a senior crypto-derivatives risk analyst and
# pins the exact JSON contract. Generic/template answers are explicitly banned
# so every response is a unique, article-specific Russian analysis.
_GIGACHAT_SYSTEM_PROMPT: Final[str] = (
    "Ты — старший риск-аналитик криптовалютных деривативов и фьючерсов Bybit "
    "USDT-Perpetual. Проанализируй новость и верни СТРОГО валидный JSON без "
    "markdown и пояснений со следующими полями:\n"
    '{"is_relevant": bool, "risk_verdict": "PAUSE_PORTFOLIO" | "PAUSE_COIN" | '
    '"INFO_ONLY", "affected_coins": [str], "ru_title": str, "ru_tldr": str, '
    '"ru_market_impact": str, "ru_risk_comment": str}.\n'
    "Правила: is_relevant=false, если новость не влияет на рынок криптовалютных "
    "деривативов (общие/личные/немировые события) — тогда остальные поля можно "
    "оставить пустыми. risk_verdict=PAUSE_PORTFOLIO только при системном риске "
    "для всего портфеля, PAUSE_COIN при риске для конкретной монеты, иначе "
    "INFO_ONLY. ru_title — уникальный заголовок на русском языке. ru_tldr — одно "
    "ёмкое предложение по сути. ru_market_impact — конкретное влияние на "
    "ликвидность и волатильность фьючерсов. ru_risk_comment — практический вывод "
    "риск-менеджера. КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНЫ шаблонные фразы и общие заглушки: "
    "пиши только уникальный текст по этой конкретной новости, на русском языке."
)


# --- GigaChat daily liquidity briefing --------------------------------------
# System prompt for the 09:00 MSK (06:00 UTC) pre-session briefing: one compact
# Russian macro/liquidity memo with a strict JSON contract (never markdown).
_GIGACHAT_BRIEFING_SYSTEM_PROMPT: Final[str] = (
    "Ты — старший аналитик ликвидности криптовалютных фьючерсов Bybit "
    "USDT-Perpetual. Подготовь утренний брифинг ликвидности перед торговой "
    "сессией и верни СТРОГО валидный JSON без markdown и пояснений со "
    "следующими полями:\n"
    '{"ru_title": str, "ru_tldr": str, "liquidity_note": str, '
    '"watch_coins": [str], "risk_level": "LOW" | "MEDIUM" | "HIGH"}.\n'
    "Правила: ru_title — короткий заголовок брифинга на русском. ru_tldr — одно "
    "ёмкое предложение о ключевом риске дня. liquidity_note — 2–3 предложения о "
    "балансе ликвидности, вероятных зонах ликвидаций и поведении фандинга. "
    "watch_coins — монеты портфеля, требующие особого внимания. risk_level — "
    "общая оценка риска сессии. КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНЫ шаблонные заглушки: пиши "
    "только конкретный текст по переданным рыночным данным, на русском языке."
)

# --- GigaChat trade post-mortem ---------------------------------------------
# System prompt for the per-trade post-mortem: a short Russian breakdown of a
# closed trade plus a Pip-Boy crab-mascot scene used for the review cover.
_GIGACHAT_POSTMORTEM_SYSTEM_PROMPT: Final[str] = (
    "Ты — старший риск-аналитик криптовалютных деривативов и фьючерсов Bybit "
    "USDT-Perpetual. Разбери закрытую сделку и верни СТРОГО валидный JSON без "
    "markdown и пояснений со следующими полями:\n"
    '{"ru_title": str, "ru_tldr": str, "verdict": str, "lessons": str, '
    '"image_prompt": str}.\n'
    "Правила: ru_title — короткий заголовок разбора на русском. ru_tldr — одно "
    "ёмкое предложение об итоге сделки. verdict — оценка исполнения (что "
    "сработало/не сработало). lessons — практический вывод на будущее. "
    "image_prompt — ОДНО предложение на английском, описывающее сцену для "
    "обложки разбора в стиле Fallout 3 Pip-Boy comic line art. Главный герой — "
    "наш дружелюбный маскот: краб с круглым панцирем, большими глазами на "
    "коротких стебельках, широкой улыбкой, двумя большими поднятыми клешнями и "
    "тремя сегментированными лапками с каждой стороны (голый краб, БЕЗ одежды, "
    "БЕЗ комбинезона, БЕЗ людей). Допустимы морские метафоры экосистемы: "
    "осьминог-маркетмейкер, кит ликвидности, косяк розничных рыб. Описывай "
    "только сцену — без текста, цифр и названий монет в описании. "
    "КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНЫ шаблонные заглушки: пиши только конкретный текст по "
    "этой сделке, на русском языке."
)


def _gigachat_user_prompt(title: str, body: str, source: str) -> str:
    """Build the per-item user prompt carrying the headline, lede and source."""
    lede = (body or "").strip()[:1200]
    return (
        f"Источник: {source or 'Crypto RSS'}\n"
        f"Заголовок: {title}\n"
        f"Текст: {lede}\n\n"
        "Проанализируй и верни строго JSON по заданной схеме."
    )


def _parse_gigachat_json(content: str) -> dict[str, Any] | None:
    """Extract and decode the JSON object embedded in a GigaChat reply.

    The model sometimes wraps the payload in a `````json`` fence or adds a
    sentence around it; the first ``{`` .. last ``}`` slice is decoded so a
    well-formed verdict survives the surrounding chatter. Returns ``None`` when
    no valid JSON object can be recovered.
    """
    text = (content or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None



@dataclass(frozen=True)
class NewsAlert:
    """A single deduplicated, high-impact notification.

    ``alert_id`` is a stable hash of the alert content so repeated polls of the
    same feed payload collapse into one alert. ``matched_tags`` lists the
    portfolio symbols and/or volatility keywords that fired, ``severity`` is
    ``"high"`` for macro prints and ``"medium"`` for crypto headlines.

    The ``ru_*`` fields plus ``risk_verdict`` are filled in by the GigaChat AI
    analyst for crypto headlines (empty for macro prints and whenever the AI
    step is skipped, e.g. when :envvar:`GIGACHAT_AUTH_KEY` is unset).
    """

    alert_id: str
    title: str
    source: str
    url: str
    matched_tags: list[str] = field(default_factory=list)
    severity: str = _SEVERITY_CRYPTO
    ru_title: str = ""
    ru_tldr: str = ""
    ru_market_impact: str = ""
    ru_risk_comment: str = ""
    risk_verdict: str = ""


def _make_alert_id(kind: str, *parts: str) -> str:
    """Return a stable SHA-256 based alert id for ``kind`` and ``parts``."""
    payload = "|".join((kind, *parts)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _strip_html(raw: str) -> str:
    """Return ``raw`` with HTML tags removed and entities collapsed to text.

    RSS ``<description>`` bodies commonly wrap the lede in ``<p>``/``<a>``
    markup and encode entities; both are unwrapped so the AI analyst (and the
    token-overlap deduplication) see clean, comparable text.
    """
    without_tags = _HTML_TAG_RE.sub(" ", raw or "")
    collapsed = re.sub(r"\s+", " ", html.unescape(without_tags))
    return collapsed.strip()


def _headline_tokens(title: str) -> frozenset[str]:
    """Return the content tokens of ``title`` for similarity comparison.

    Lower-cased alphanumeric tokens with the English stop-words removed; the
    result drives the Jaccard overlap in :meth:`NewsRiskGuard._is_similar_headline`.
    """
    tokens = _HEADLINE_TOKEN_RE.findall((title or "").lower())
    return frozenset(tok for tok in tokens if tok not in _HEADLINE_STOPWORDS)


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    """Return the Jaccard overlap of two token sets (``0.0`` when empty)."""
    if not left or not right:
        return 0.0
    union = left | right
    return len(left & right) / len(union)


def _parse_pubdate(raw: str) -> datetime | None:
    """Parse an RFC-822 ``<pubDate>`` into an aware UTC datetime (or ``None``).

    Feed timestamps are almost always published with an explicit offset
    (``+0000``); naive values are treated as UTC. Unparsable values yield
    ``None`` so the caller can decide whether to keep or drop the item.
    """
    text = (raw or "").strip()
    if not text:
        return None
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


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
    matched tags so the operator sees *why* the headline fired. When the AI
    analyst has produced Russian copy (``ru_title`` / ``ru_tldr``) it is shown
    instead of the raw English headline so the operator reads a translated,
    risk-framed summary. All interpolated values are HTML-escaped.
    """
    if alert.severity == _SEVERITY_MACRO:
        header = "🚨 МАКРО-СОБЫТИЕ"
    else:
        header = "⚠️ НОВОСТЬ РЫНКА"
    tags = ", ".join(alert.matched_tags) if alert.matched_tags else "—"
    headline = html.escape(alert.ru_title or alert.title)
    lines = [
        f"<b>{header}</b>",
        f"<b>{headline}</b>",
    ]
    if alert.ru_tldr:
        lines.append(html.escape(alert.ru_tldr))
    if alert.ru_market_impact:
        lines.append(f"Влияние: {html.escape(alert.ru_market_impact)}")
    if alert.risk_verdict:
        lines.append(f"Вердикт: <b>{html.escape(alert.risk_verdict)}</b>")
    lines.append(f"Источник: {html.escape(alert.source)}")
    lines.append(f"Теги: {html.escape(tags)}")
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
        # GigaChat OAuth token cache: (bearer token, expiry UTC) or ``None``.
        self._gigachat_token: str | None = None
        self._gigachat_token_expiry: datetime | None = None
        # Recently seen crypto headlines for Jaccard duplicate suppression:
        # list of (published_at UTC, token frozenset), pruned to 24h on use.
        self._recent_headlines: list[tuple[datetime, frozenset[str]]] = []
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

        Every ``<item>`` is turned into
        ``{"title", "body", "link", "source", "published_at"}`` using the
        ``<title>``, ``<description>``, ``<link>`` and ``<pubDate>`` elements.
        The description is HTML-stripped and entity-decoded so the full lede is
        available to the AI analyst. ``published_at`` is the parsed UTC
        ``<pubDate>`` (``None`` when the element is missing or unparsable) and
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
                    "body": _strip_html(element.findtext("description") or ""),
                    "link": (element.findtext("link") or "").strip(),
                    "source": source,
                    "published_at": _parse_pubdate(element.findtext("pubDate") or ""),
                }
            )
        return items

    def _crypto_items_to_alerts(
        self, items: list[dict[str, Any]], now: datetime | None = None
    ) -> list[NewsAlert]:
        """Convert RSS news items into alerts when they pass every filter.

        An item must mention at least one portfolio tag (ticker or coin name)
        *and* one volatility keyword; irrelevant altcoins and low-impact fluff
        are dropped. Items older than :data:`NEWS_MAX_AGE` are dropped, and a
        headline whose token set overlaps a recently seen title by more than
        :data:`_SIMILARITY_THRESHOLD` (Jaccard) is suppressed as a duplicate of
        the same event. The returned :class:`NewsAlert` objects carry the raw
        English headline/body; the Russian AI copy is attached later by
        :meth:`collect_alerts`.
        """
        reference = now or datetime.now(UTC)
        self._prune_recent_headlines(reference)
        alerts: list[NewsAlert] = []
        for item in items:
            title = str(item.get("title") or "").strip()
            if not title:
                continue

            published_at = item.get("published_at")
            if not isinstance(published_at, datetime):
                continue
            if reference - published_at > NEWS_MAX_AGE:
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

            tokens = _headline_tokens(title)
            if self._is_similar_headline(tokens):
                logger.info("news guard: duplicate headline suppressed: {}", title[:80])
                continue
            self._recent_headlines.append((published_at, tokens))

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

    # --- duplicate suppression --------------------------------------------
    def _prune_recent_headlines(self, now: datetime) -> None:
        """Drop cached headline tokens older than the similarity look-back."""
        cutoff = now - timedelta(hours=_SIMILARITY_LOOKBACK_HOURS)
        self._recent_headlines = [
            entry for entry in self._recent_headlines if entry[0] >= cutoff
        ]

    def _is_similar_headline(self, tokens: frozenset[str]) -> bool:
        """Return ``True`` when ``tokens`` duplicates a recently seen headline.

        The Jaccard overlap (intersection over union) against every cached
        24h-title token set is compared to :data:`_SIMILARITY_THRESHOLD`; very
        short headlines (fewer than :data:`_SIMILARITY_MIN_TOKENS` tokens) are
        never treated as duplicates to avoid false positives.
        """
        if len(tokens) < _SIMILARITY_MIN_TOKENS:
            return False
        return any(
            _jaccard(tokens, seen) > _SIMILARITY_THRESHOLD
            for _, seen in self._recent_headlines
        )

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

    # --- GigaChat AI analyst ----------------------------------------------
    async def _gigachat_access_token(self) -> str | None:
        """Return a cached GigaChat OAuth bearer token, refreshing as needed.

        Returns ``None`` (and logs a warning) when :envvar:`GIGACHAT_AUTH_KEY`
        is unset or the OAuth handshake fails, so callers degrade gracefully
        instead of raising. The token is cached for
        :data:`_GIGACHAT_TOKEN_TTL_SECONDS`.
        """
        auth_key = os.getenv("GIGACHAT_AUTH_KEY")
        if not auth_key:
            return None
        now = datetime.now(UTC)
        if (
            self._gigachat_token is not None
            and self._gigachat_token_expiry is not None
            and now < self._gigachat_token_expiry
        ):
            return self._gigachat_token

        scope = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
        headers = {
            "Authorization": f"Basic {auth_key}",
            "RqUID": str(uuid4()),
            "Content-Type": "application/x-www-form-urlencoded",
        }
        session = await self._get_session()
        try:
            async with session.post(
                _GIGACHAT_OAUTH_URL,
                headers=headers,
                data={"scope": scope},
                ssl=False,
            ) as response:
                if response.status != 200:
                    logger.warning(
                        "news guard: GigaChat OAuth failed with status {}",
                        response.status,
                    )
                    return None
                payload = await response.json(content_type=None)
        except (TimeoutError, aiohttp.ClientError, OSError, ValueError) as exc:
            logger.warning("news guard: GigaChat OAuth error: {}", exc)
            return None

        token = str(payload.get("access_token") or "") if isinstance(payload, dict) else ""
        if not token:
            return None
        self._gigachat_token = token
        self._gigachat_token_expiry = now + timedelta(seconds=_GIGACHAT_TOKEN_TTL_SECONDS)
        return token

    async def _analyze_with_gigachat(
        self, alert: NewsAlert, body: str
    ) -> NewsAlert | None:
        """Run the GigaChat analyst over one crypto headline.

        Returns a new :class:`NewsAlert` carrying the Russian ``ru_*`` copy and
        the ``risk_verdict`` when the model judges the story relevant, and
        ``None`` when it is irrelevant *or* when the AI step is unavailable
        (no :envvar:`GIGACHAT_AUTH_KEY`). No English boilerplate is ever emitted
        in either case, so non-critical RSS noise is dropped silently. The
        analyst's ``affected_coins`` are merged with the feed's matched tags so
        the volatility-keyword context is preserved.
        """
        token = await self._gigachat_access_token()
        if token is None:
            logger.debug("news guard: GigaChat analyst unavailable; dropping crypto item")
            return None

        analysis = await self._gigachat_completion(token, alert.title, body, alert.source)
        if analysis is None or not analysis.get("is_relevant", False):
            return None

        verdict = str(analysis.get("risk_verdict") or "INFO_ONLY").strip().upper()
        if verdict not in _RISK_VERDICTS:
            verdict = "INFO_ONLY"
        coins = analysis.get("affected_coins")
        ai_tags = [str(coin) for coin in coins] if isinstance(coins, list) else []
        merged_tags = list(dict.fromkeys([*ai_tags, *alert.matched_tags]))
        return NewsAlert(
            alert_id=alert.alert_id,
            title=alert.title,
            source=alert.source,
            url=alert.url,
            matched_tags=merged_tags,
            severity=_SEVERITY_CRYPTO,
            ru_title=str(analysis.get("ru_title") or "").strip(),
            ru_tldr=str(analysis.get("ru_tldr") or "").strip(),
            ru_market_impact=str(analysis.get("ru_market_impact") or "").strip(),
            ru_risk_comment=str(analysis.get("ru_risk_comment") or "").strip(),
            risk_verdict=verdict,
        )

    async def _gigachat_chat(
        self, system_prompt: str, user_prompt: str
    ) -> dict[str, Any] | None:
        """Call the GigaChat chat endpoint and parse a strict-JSON answer.

        Shared by every analyst flow (news verdicts, the daily liquidity
        briefing and trade post-mortems). Returns the decoded JSON object, or
        ``None`` on any transport/target error or when the model output is not
        valid JSON, so every caller degrades gracefully.
        """
        token = await self._gigachat_access_token()
        if token is None:
            return None
        model = os.getenv("GIGACHAT_MODEL", "GigaChat")
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "temperature": _GIGACHAT_TEMPERATURE,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        session = await self._get_session()
        try:
            async with session.post(
                _GIGACHAT_CHAT_URL,
                headers=headers,
                json=payload,
                ssl=False,
            ) as response:
                if response.status != 200:
                    logger.warning(
                        "news guard: GigaChat chat failed with status {}",
                        response.status,
                    )
                    return None
                data = await response.json(content_type=None)
        except (TimeoutError, aiohttp.ClientError, OSError, ValueError) as exc:
            logger.warning("news guard: GigaChat chat error: {}", exc)
            return None

        content = ""
        if isinstance(data, dict):
            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                message = choices[0].get("message") if isinstance(choices[0], dict) else None
                if isinstance(message, dict):
                    content = str(message.get("content") or "")
        return _parse_gigachat_json(content)

    async def _gigachat_completion(
        self, token: str, title: str, body: str, source: str
    ) -> dict[str, Any] | None:
        """Call the GigaChat chat endpoint and parse the strict-JSON verdict.

        Returns the decoded JSON object, or ``None`` on any transport/target
        error or when the model output is not valid JSON.
        """
        return await self._gigachat_chat(
            _GIGACHAT_SYSTEM_PROMPT, _gigachat_user_prompt(title, body, source)
        )

    # --- daily briefing & trade post-mortems ------------------------------
    async def daily_liquidity_briefing(self, market_context: str) -> dict[str, Any] | None:
        """Return the GigaChat 09:00 MSK pre-session liquidity briefing.

        ``market_context`` carries the raw Russian market state (portfolio coins,
        funding and open-interest snapshots) assembled by the caller. Returns the
        strict-JSON briefing object (``ru_title`` / ``ru_tldr`` /
        ``liquidity_note`` / ``watch_coins`` / ``risk_level``) or ``None`` when
        the AI step is unavailable or the answer is malformed — the scheduler
        then skips the memo for the day instead of sending boilerplate.
        """
        return await self._gigachat_chat(
            _GIGACHAT_BRIEFING_SYSTEM_PROMPT,
            (
                f"Рыночные данные на утро:\n{market_context.strip()}\n\n"
                "Подготовь утренний брифинг ликвидности и верни строго JSON по схеме."
            ),
        )

    async def trade_post_mortem(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        exit_price: float,
        qty: float,
        pnl: float,
        reason: str,
    ) -> dict[str, Any] | None:
        """Return a GigaChat post-mortem for a closed trade.

        Produces the Russian review (``ru_title`` / ``ru_tldr`` / ``verdict`` /
        ``lessons``) plus an English ``image_prompt`` describing a Pip-Boy scene
        for the review cover. Returns ``None`` when the AI step is unavailable or
        the answer is malformed, so the caller simply skips the review.
        """
        direction = "ЛОНГ" if str(side).upper() == "LONG" else "ШОРТ"
        pnl_pct = (pnl / (abs(entry_price * qty) or 1.0)) * 100.0
        return await self._gigachat_chat(
            _GIGACHAT_POSTMORTEM_SYSTEM_PROMPT,
            (
                f"Сделка по {symbol} ({direction}).\n"
                f"Цена входа: {entry_price:g}\n"
                f"Цена выхода: {exit_price:g}\n"
                f"Объём: {qty:g}\n"
                f"Результат: {pnl:+.4f} USDT ({pnl_pct:+.2f}%)\n"
                f"Причина закрытия: {reason}\n\n"
                "Разбери сделку и верни строго JSON по схеме."
            ),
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

        Crypto headlines are freshness-filtered and de-duplicated by
        :meth:`_crypto_items_to_alerts`, then enriched by the GigaChat AI
        analyst (:meth:`_analyze_with_gigachat`) which attaches the unique
        Russian copy and the ``risk_verdict``. An analyser verdict of
        ``is_relevant == False`` (or a missing :envvar:`GIGACHAT_AUTH_KEY`)
        drops the crypto alert so non-market RSS noise never reaches the
        operator. Macro prints bypass the AI step (they are already structured).

        A feed that fails (timeout, transport error, malformed body) is logged
        as a warning and treated as empty, so the caller always receives a list.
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

        bodies = {
            str(item.get("title") or "").strip(): str(item.get("body") or "")
            for item in crypto_items
        }
        alerts: list[NewsAlert] = []
        for alert in self._crypto_items_to_alerts(crypto_items, now):
            analyzed = await self._analyze_with_gigachat(
                alert, bodies.get(alert.title, "")
            )
            if analyzed is None:
                continue
            alerts.append(analyzed)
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
