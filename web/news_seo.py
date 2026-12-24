"""SQLite store and real 90-day historical market research generator for SEO/GEO.

The fourteen foundational articles live in ``web/seed_articles.json`` as
structured ``sections`` (``[[heading, body], ...]`` pairs). They are converted
into escaped ``<h2>``/``<p>`` HTML and upserted into the ``seo_articles`` table
with ``INSERT OR REPLACE`` so editing the JSON is enough to refresh the corpus.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

# The 7 perpetuals actually traded by Alpha-7 v5.2 (display labels only).
_PORTFOLIO_COINS: tuple[str, ...] = ("ETH", "SOL", "DOGE", "XRP", "ARB", "OP", "ADA")

# Research universe used for live alert tagging; ``BTC`` is tracked (it is the
# market bellwether) even though it is never traded by the portfolio.
_RESEARCH_UNIVERSE: tuple[str, ...] = ("BTC", "ETH", "SOL", "DOGE", "XRP", "ARB", "OP", "ADA")

# Full-name aliases used to detect duplicated ticker prefixes in RSS titles
# (e.g. ``"Bitcoin: BTC falls 5%"``), so the prefix can be stripped cleanly.
_COIN_ALIASES: dict[str, str] = {
    "BTC": "Bitcoin",
    "ETH": "Ethereum",
    "SOL": "Solana",
    "DOGE": "Dogecoin",
    "XRP": "XRP",
    "ARB": "Arbitrum",
    "OP": "Optimism",
    "ADA": "Cardano",
}

# JSON corpus holding the structured ``sections`` of every foundational article.
_SEED_JSON_PATH: Final[Path] = Path(__file__).resolve().parent / "seed_articles.json"

_CYR_TO_LAT: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}

# SQL snippet reused by both seeding (REPLACE) and ingestion (IGNORE).
_INSERT_SQL = """
INSERT OR {mode} INTO seo_articles (
    slug, title, summary_tldr, category, coin_tag, body_html, keywords, published_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""


def _slugify(text: str) -> str:
    """Return a deterministic URL-safe slug for ``text`` (Cyrillic translit)."""
    lowered = text.lower().strip()
    translit = "".join(_CYR_TO_LAT.get(ch, ch) for ch in lowered)
    cleaned = re.sub(r"[^a-z0-9]+", "-", translit).strip("-")
    if not cleaned:
        cleaned = "market-note-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return cleaned[:90].rstrip("-")


def _clean_source(source: str) -> str:
    """Normalise a raw RSS ``<source>`` label into a short display name.

    RSS feeds often append a verbose channel description to the ``<source>``
    tag (``"CoinDesk: Bitcoin, Ethereum, Crypto News and Price Data"``). Only
    the outlet name before the ``:``/``|``/``-`` separator is kept, and the
    most common crypto outlets are mapped to their canonical branding so the
    admin never sees noisy suffixes. Unknown outlets keep their short head.
    """
    head = re.split(r"\s*[:|–—]\s*|\s+-\s+", (source or "").strip(), maxsplit=1)[0].strip()
    if not head:
        return ""
    lowered = head.lower()
    if "coindesk" in lowered:
        return "CoinDesk"
    if "cointelegraph" in lowered:
        return "Cointelegraph"
    return head


def _clean_title(title: str, primary_coin: str) -> str:
    """Strip a duplicated ``"<COIN>: "`` prefix from a live RSS headline.

    Many feeds repeat the ticker (or its full name) as a category prefix
    (``"XRP: XRP falls 5%"``, ``"BITCOIN: Bitcoin slips"``). When the headline
    body already names the coin, the redundant prefix is dropped so the article
    title stays clean; any other headline is returned unchanged.
    """
    coin = primary_coin.upper()
    aliases = {coin, _COIN_ALIASES.get(coin, coin).upper()}
    head, sep, tail = title.partition(": ")
    if sep and head.strip().upper() in aliases:
        return tail.strip() or title
    return title


def _affected_coins(matched_tags: list[str]) -> list[str]:
    """Return the research-universe coins a live alert actually mentions."""
    upper = {t.upper() for t in matched_tags}
    found = [sym for sym in _RESEARCH_UNIVERSE if sym in upper]
    return found if found else list(_PORTFOLIO_COINS)

def _sections_to_html(sections: list[list[str]]) -> str:
    """Convert ``[[heading, body], ...]`` pairs into clean escaped HTML.

    Each heading becomes ``<h2>`` and each body ``<p>`` with the raw JSON text
    escaped first, so the corpus can never inject arbitrary markup.
    """
    parts: list[str] = []
    for section in sections:
        if len(section) < 2:
            continue
        heading, body = section[0], section[1]
        parts.append(f"<h2>{html.escape(str(heading).strip())}</h2>")
        parts.append(f"<p>{html.escape(str(body).strip())}</p>")
    return "".join(parts)


def _load_seed_articles() -> list[dict[str, str]]:
    """Load the 14 foundational articles from ``web/seed_articles.json``.

    A missing or unreadable corpus file degrades gracefully to an empty list so
    the portal still boots (the JSON ships with the app and is the source of
    truth for the historical 90-day research set).
    """
    try:
        raw = json.loads(_SEED_JSON_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    articles: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        sections = item.get("sections") or []
        articles.append(
            {
                "slug": str(item.get("slug", "")).strip(),
                "title": str(item.get("title", "")).strip(),
                "category": str(item.get("category", "")).strip().upper(),
                "coin_tag": str(item.get("coin_tag", "")).strip().upper(),
                "published_at": str(item.get("published_at", "")).strip(),
                "keywords": str(item.get("keywords", "")).strip(),
                "summary_tldr": str(item.get("summary_tldr", "")).strip(),
                "body_html": _sections_to_html(sections),
            }
        )
    return [article for article in articles if article["slug"]]


def _build_live_alert_html(
    title: str, source: str, coins: list[str], severity: str, summary_tldr: str
) -> str:
    """Build an objective Russian analysis body for a live NewsRiskGuard alert.

    The body stays purely analytical (market context, order-book impact and the
    risk-control protocol); it never embeds salesy calls-to-action.
    """
    safe_title = html.escape(title)
    safe_source = html.escape(source or "Market Wire")
    coins_str = ", ".join(coins)
    is_macro = severity.lower() in {"high", "critical"} or "USD" in title.upper()
    regime = "макроэкономический релиз высокой волатильности" if is_macro else "событийный триггер ликвидности"
    return (
        f"<h2>Контекст события ({safe_source})</h2>"
        f"<p>Информационный радар зафиксировал {regime}: <strong>{safe_title}</strong>. "
        f"{html.escape(summary_tldr)}</p>"
        f"<h2>Влияние на стакан и деривативы ({html.escape(coins_str)})</h2>"
        f"<p>В первые 15–30 минут после выхода подобных заголовков маркет-мейкеры расширяют спред на бессрочных "
        f"контрактах Bybit USDT-Perpetual, провоцируя каскадное срабатывание близких стопов по {html.escape(coins_str)}. "
        f"В этот период импульсные пробои без подтверждения реальным притоком Открытого Интереса несут повышенный риск ложного закола.</p>"
        f"<h2>Регламент контроля риска</h2>"
        f"<p>Модуль NewsRiskGuard переводит затронутые пары в режим повышенного контроля: новые входы приостанавливаются "
        f"до стабилизации спреда, а открытые позиции остаются под защитой биржевого Stop-Loss 2.5·ATR и суточного лимита потерь 4.0%.</p>"
    )


class SeoNewsStore:
    """SQLite-backed storage for SEO & GEO market intelligence articles."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._path))
        conn.row_factory = sqlite3.Row
        return conn

    def close(self) -> None:
        """No persistent connection is held; provided for API symmetry."""
        return

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seo_articles (
                    slug TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    summary_tldr TEXT NOT NULL,
                    category TEXT NOT NULL,
                    coin_tag TEXT NOT NULL,
                    body_html TEXT NOT NULL,
                    keywords TEXT NOT NULL,
                    published_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def seed_default_articles(self) -> int:
        """Upsert the 14 foundational 90-day articles via ``INSERT OR REPLACE``.

        Reads ``web/seed_articles.json`` and returns the number of upserted rows
        so callers (and tests) can assert the corpus size. Re-running refreshes
        every row from the JSON without creating duplicates.
        """
        articles = _load_seed_articles()
        with self._connect() as conn:
            for art in articles:
                conn.execute(
                    _INSERT_SQL.format(mode="REPLACE"),
                    (
                        art["slug"],
                        art["title"],
                        art["summary_tldr"],
                        art["category"],
                        art["coin_tag"],
                        art["body_html"],
                        art["keywords"],
                        art["published_at"],
                    ),
                )
            conn.commit()
        return len(articles)

    def ingest_from_news_alert(
        self,
        title: str,
        source: str,
        matched_tags: list[str],
        severity: str,
    ) -> str:
        """Convert a live NewsRiskGuard alert into a structured SEO article."""
        clean_title = title.strip() or "Событие повышенной волатильности на крипторынке"
        source = _clean_source(source)
        slug = _slugify(clean_title)
        coins = _affected_coins(matched_tags)
        primary_coin = coins[0] if len(coins) == 1 else ("MACRO" if "USD" in clean_title.upper() else coins[0])
        # A duplicated ticker prefix (``"XRP: XRP falls..."``) is dropped before
        # the coin label is prepended, so the title never repeats the ticker.
        display_title = _clean_title(clean_title, primary_coin)
        is_macro = severity.lower() in {"high", "critical"} or "USD" in clean_title.upper()
        category = "MACRO" if is_macro else "MARKET"
        coins_label = ", ".join(coins)
        summary_tldr = (
            f"Оперативный разбор события ({source or 'Market Wire'}): {display_title}. "
            f"Оценка влияния на ликвидность и фьючерсы Bybit USDT-Perpetual по {coins_label}."
        )
        article_title = f"{primary_coin}: {display_title} — разбор влияния на волатильность"
        body_html = _build_live_alert_html(display_title, source, coins, severity, summary_tldr)
        keywords = f"{coins_label}, волатильность Bybit, новости крипторынка, {primary_coin}USDT"
        published_at = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            conn.execute(
                _INSERT_SQL.format(mode="IGNORE"),
                (
                    slug,
                    article_title,
                    summary_tldr,
                    category,
                    primary_coin,
                    body_html,
                    keywords,
                    published_at,
                ),
            )
            conn.commit()
        return slug

    def list_articles(self, limit: int = 30) -> list[dict[str, Any]]:
        """Return up to ``limit`` articles, newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT slug, title, summary_tldr, category, coin_tag, body_html, keywords, published_at
                FROM seo_articles
                ORDER BY published_at DESC, slug ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_article(self, slug: str) -> dict[str, Any] | None:
        """Return a single article by ``slug`` or ``None`` when unknown."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT slug, title, summary_tldr, category, coin_tag, body_html, keywords, published_at
                FROM seo_articles
                WHERE slug = ?
                """,
                (slug,),
            ).fetchone()
        return dict(row) if row else None

