"""Unit tests for :mod:`bot.app.notifications.news_guard`.

The network is never touched: the guard's HTTP layer is replaced by a fake that
serves fixed feed payloads (crypto headlines as public RSS XML, macro events as
the ForexFactory JSON list), so the RSS parser, the portfolio/keyword filters,
the USD ``High`` impact macro window and the SQLite deduplication are verified
in isolation, mirroring the style of ``tests/test_risk_manager.py``.
"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from bot.app.core.live_config import LiveConfig
from bot.app.notifications import news_guard
from bot.app.notifications.news_guard import (
    MACRO_LOOKAHEAD_MINUTES,
    NewsAlert,
    NewsRiskGuard,
    format_alert_ru,
)
from bot.app.risk.manager import RiskManager

pytestmark = pytest.mark.filterwarnings(
    "ignore::pytest.PytestDeprecationWarning",
    "ignore::DeprecationWarning",
)


def _make_config(db_path: Path) -> LiveConfig:
    """Build a ``LiveConfig`` pointing the guard at a temporary SQLite file."""
    return LiveConfig(
        _env_file=None,
        bybit_api_key="test-key",
        bybit_api_secret="test-secret",
        telegram_bot_token="test-token",
        telegram_admin_id=1,
        db_path=str(db_path),
    )


def _news_item(
    title: str,
    body: str = "",
    source: str = "CoinDesk",
    url: str = "https://example.com/news",
) -> dict[str, Any]:
    """Return a news item as produced by the RSS parser (``title``/``body``/``link``)."""
    return {
        "title": title,
        "body": body,
        "link": url,
        "source": source,
    }


def _rss_document(
    news_items: list[dict[str, Any]],
    channel_title: str = "CoinDesk",
) -> str:
    """Render ``news_items`` as a standard RSS 2.0 document.

    ``title``, ``description``, ``link`` and ``pubDate`` mirror the element set
    emitted by CoinDesk and Cointelegraph, so the guard exercises its real
    ``xml.etree.ElementTree`` parsing path instead of a pre-parsed list.
    """
    published = datetime.now(UTC).strftime("%a, %d %b %Y %H:%M:%S +0000")
    items = "".join(
        (
            "<item>"
            f"<title>{item.get('title', '')}</title>"
            f"<description>{item.get('body', '')}</description>"
            f"<link>{item.get('link', '')}</link>"
            f"<pubDate>{published}</pubDate>"
            "</item>"
        )
        for item in news_items
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<rss version=\"2.0\">"
        "<channel>"
        f"<title>{channel_title}</title>"
        f"{items}"
        "</channel>"
        "</rss>"
    )


def _macro_item(
    title: str,
    hours_ahead: float,
    country: str = "USD",
    impact: str = "High",
) -> dict[str, Any]:
    """Return a ForexFactory-shaped calendar event starting ``hours_ahead`` from now."""
    starts_at = datetime.now(UTC) + timedelta(hours=hours_ahead)
    return {
        "title": title,
        "country": country,
        "impact": impact,
        "date": starts_at.isoformat(),
        "forecast": "",
        "previous": "",
    }


def _make_guard(
    db_path: Path,
    news_items: list[dict[str, Any]],
    macro_items: list[dict[str, Any]],
    *,
    news_xml: str | None = None,
) -> NewsRiskGuard:
    """Return a guard whose HTTP layer is a fake serving the given payloads.

    Crypto headlines are served as an RSS XML body through ``_fetch_text`` (the
    real parsing path); the macro calendar is served as JSON through
    ``_fetch_json``. ``news_xml`` overrides the rendered RSS document so a test
    can supply malformed XML.
    """
    document = news_xml if news_xml is not None else _rss_document(news_items)

    async def fake_fetch_text(url: str) -> str:
        if url in (news_guard._CRYPTO_NEWS_URL, news_guard._CRYPTO_NEWS_FALLBACK_URL):
            return document
        raise AssertionError(f"unexpected RSS URL: {url}")

    async def fake_fetch_json(url: str) -> Any:
        if url == news_guard._MACRO_CALENDAR_URL:
            return macro_items
        raise AssertionError(f"unexpected URL: {url}")

    guard = NewsRiskGuard(_make_config(db_path))
    guard._fetch_text = fake_fetch_text  # type: ignore[method-assign]
    guard._fetch_json = fake_fetch_json  # type: ignore[method-assign]
    return guard


def _run(guard: NewsRiskGuard) -> list[NewsAlert]:
    """Run a single ``poll_once`` cycle and always release guard resources."""

    async def runner() -> list[NewsAlert]:
        try:
            return await guard.poll_once()
        finally:
            await guard.close()

    return asyncio.run(runner())


def test_portfolio_and_keyword_filters(tmp_path: Path) -> None:
    """Only portfolio coins *and* volatility keywords may fire an alert."""
    news_items = [
        _news_item("SEC approves spot Ethereum ETF in landmark ruling"),
        _news_item("Solana network hit by major outage, validators halt blocks"),
        _news_item("Dogecoin holders celebrate meme anniversary"),  # keyword missing
        _news_item("Cardano hard fork scheduled next month"),  # not in portfolio
        _news_item("Analysts discuss Bitcoin ETF flows"),  # BTC + etf -> alert
        _news_item("Bybit emergency maintenance delayed withdrawals"),
    ]
    guard = _make_guard(tmp_path / "guard.sqlite3", news_items, [])

    alerts = _run(guard)

    titles = {alert.title for alert in alerts}
    assert titles == {
        "SEC approves spot Ethereum ETF in landmark ruling",
        "Solana network hit by major outage, validators halt blocks",
        "Analysts discuss Bitcoin ETF flows",
        "Bybit emergency maintenance delayed withdrawals",
    }
    for alert in alerts:
        assert alert.severity == "medium"
        assert alert.source == "CoinDesk"
        # Every crypto alert carries at least one portfolio coin and keyword.
        assert any(tag in news_guard.PORTFOLIO_TAGS for tag in alert.matched_tags)
        assert any(word in news_guard.VOLATILITY_KEYWORDS for word in alert.matched_tags)

    etf_alert = next(a for a in alerts if "Ethereum" in a.title)
    assert "ETH" in etf_alert.matched_tags
    assert "etf" in etf_alert.matched_tags
    assert etf_alert.url == "https://example.com/news"
    assert len(etf_alert.alert_id) == 64


def test_macro_high_impact_within_30_minutes(tmp_path: Path) -> None:
    """A USD ``High`` impact event 30 minutes away triggers; others do not."""
    macro_items = [
        _macro_item("FOMC Statement", hours_ahead=0.5),
        _macro_item("CPI m/m", hours_ahead=3.0),  # outside the 35-minute window
        _macro_item("Non-Farm Employment Change", hours_ahead=0.2, impact="Medium"),
        _macro_item("Retail Sales", hours_ahead=0.2, country="EUR"),  # not USD
        _macro_item("NFP Release", hours_ahead=-0.5),  # already started
    ]
    guard = _make_guard(tmp_path / "guard.sqlite3", [], macro_items)

    alerts = _run(guard)

    assert [alert.title for alert in alerts] == ["FOMC Statement"]
    macro_alert = alerts[0]
    assert macro_alert.severity == "high"
    assert macro_alert.matched_tags == ["USD", "High"]
    assert macro_alert.url == ""
    # ~30 minutes ahead -> the Russian countdown lands at 29-30 minutes left.
    assert macro_alert.source.startswith("USD · High · через ")
    minutes_left = int(macro_alert.source.rsplit(" ", 2)[1])
    assert 29 <= minutes_left <= 30
    rendered = format_alert_ru(macro_alert)
    assert "МАКРО-СОБЫТИЕ" in rendered
    assert "FOMC Statement" in rendered


def test_macro_window_boundary_respected(tmp_path: Path) -> None:
    """An event beyond :data:`MACRO_LOOKAHEAD_MINUTES` must be ignored."""
    just_inside = MACRO_LOOKAHEAD_MINUTES / 60.0 - 0.01
    just_outside = MACRO_LOOKAHEAD_MINUTES / 60.0 + 0.05
    macro_items = [
        _macro_item("CPI Release", hours_ahead=just_inside),
        _macro_item("FOMC Minutes", hours_ahead=just_outside),
    ]
    guard = _make_guard(tmp_path / "guard.sqlite3", [], macro_items)

    alerts = _run(guard)

    assert [alert.title for alert in alerts] == ["CPI Release"]


def test_sqlite_deduplication(tmp_path: Path) -> None:
    """An identical payload polled twice returns alerts only on the first call."""
    db_path = tmp_path / "guard.sqlite3"
    news_items = [_news_item("SEC opens probe into XRP listing rules")]
    macro_items = [_macro_item("FOMC Statement", hours_ahead=0.25)]

    first = _run(_make_guard(db_path, news_items, macro_items))
    assert len(first) == 2

    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute("SELECT alert_id, created_at FROM seen_news").fetchall()
    assert {row[0] for row in rows} == {alert.alert_id for alert in first}

    second = _run(_make_guard(db_path, news_items, macro_items))
    assert second == []


def test_stale_seen_rows_pruned(tmp_path: Path) -> None:
    """Seen rows older than 7 days are pruned so a repeat can alert again."""
    db_path = tmp_path / "guard.sqlite3"
    news_items = [_news_item("Bitcoin exchange hack drains hot wallets")]

    first = _run(_make_guard(db_path, news_items, []))
    assert [alert.title for alert in first] == ["Bitcoin exchange hack drains hot wallets"]

    stale = (datetime.now(UTC) - timedelta(days=8)).isoformat()
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("UPDATE seen_news SET created_at = ?", (stale,))
        conn.commit()

    again = _run(_make_guard(db_path, news_items, []))
    assert [alert.title for alert in again] == ["Bitcoin exchange hack drains hot wallets"]


def test_rss_parser_extracts_items_and_ignores_malformed_xml() -> None:
    """The RSS parser reads ``<item>`` children and tolerates broken XML."""
    document = _rss_document(
        [
            {
                "title": "Bitcoin ETF approved",
                "body": "The SEC greenlights the spot product",
                "link": "https://coindesk.com/bitcoin-etf",
            }
        ],
        channel_title="CoinDesk",
    )

    items = NewsRiskGuard._parse_rss_items(document)

    assert len(items) == 1
    item = items[0]
    assert item["title"] == "Bitcoin ETF approved"
    assert item["body"] == "The SEC greenlights the spot product"
    assert item["link"] == "https://coindesk.com/bitcoin-etf"
    # The channel-level <title> becomes the alert attribution.
    assert item["source"] == "CoinDesk"
    # A malformed document never raises; it degrades to "no news".
    assert NewsRiskGuard._parse_rss_items("<rss><channel><item>") == []


def test_network_errors_are_swallowed(tmp_path: Path) -> None:
    """A failing feed is logged and yields an empty list instead of raising."""
    db_path = tmp_path / "guard.sqlite3"

    async def failing_fetch_text(url: str) -> str:
        raise OSError("connection reset")

    guard = NewsRiskGuard(_make_config(db_path))
    guard._fetch_text = failing_fetch_text  # type: ignore[method-assign]

    assert _run(guard) == []

    with sqlite3.connect(str(db_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM seen_news").fetchone()[0]
    assert count == 0


def test_proxy_is_applied_and_close_releases_state(tmp_path: Path) -> None:
    """The optional proxy is stored and ``close`` clears session and connection."""
    guard = NewsRiskGuard(_make_config(tmp_path / "guard.sqlite3"), proxy="http://proxy:8080")
    assert guard._proxy == "http://proxy:8080"

    async def lifecycle() -> None:
        session = await guard._get_session()
        assert session is not None
        await guard.close()
        assert guard._session is None
        assert guard._conn is None

    asyncio.run(lifecycle())


# --- auto news-guard: per-symbol pause & auto-expiry -----------------------


def _risk_manager() -> RiskManager:
    """Return a ``RiskManager`` bound to a test config (no DB needed)."""
    return RiskManager(
        LiveConfig(
            _env_file=None,
            bybit_api_key="test-key",
            bybit_api_secret="test-secret",
            telegram_bot_token="test-token",
            telegram_admin_id=1,
        )
    )


def test_pause_symbol_for_blocks_only_that_symbol() -> None:
    """A coin-specific pause blocks the paused pair and nothing else."""
    manager = _risk_manager()
    manager.pause_symbol_for("XRP/USDT:USDT", 7200)

    assert manager.is_symbol_paused("XRP/USDT:USDT") is True
    assert manager.is_symbol_paused("ETH/USDT:USDT") is False

    allowed, reason = manager.can_open_trade(0, symbol="XRP/USDT:USDT")
    assert allowed is False
    assert "XRP" in reason

    allowed_other, _ = manager.can_open_trade(0, symbol="ETH/USDT:USDT")
    assert allowed_other is True


def test_resume_symbol_clears_pause() -> None:
    """``resume_symbol`` removes a coin-specific pause immediately."""
    manager = _risk_manager()
    manager.pause_symbol_for("XRP/USDT:USDT", 7200)
    manager.resume_symbol("XRP/USDT:USDT")

    assert manager.is_symbol_paused("XRP/USDT:USDT") is False
    allowed, _ = manager.can_open_trade(0, symbol="XRP/USDT:USDT")
    assert allowed is True


def test_symbol_pause_expires_automatically() -> None:
    """An expired symbol pause is lifted with no manual re-enable."""
    manager = _risk_manager()
    deadline = manager.pause_symbol_for("XRP/USDT:USDT", 7200)

    # Still paused one second before expiry, lifted one second after.
    assert manager.is_symbol_paused("XRP/USDT:USDT", now=deadline - 1) is True
    assert manager.is_symbol_paused("XRP/USDT:USDT", now=deadline + 1) is False
    assert manager.can_open_trade(0, symbol="XRP/USDT:USDT")[0] is True


def test_pop_expired_pauses_reports_symbol_and_portfolio() -> None:
    """Expired pauses surface once as labels; globals as ``весь портфель``."""
    manager = _risk_manager()
    manager.pause_for(7200)
    manager.pause_symbol_for("XRP/USDT:USDT", 7200)

    # Nothing expired yet.
    assert manager.pop_expired_pauses() == []

    # Force both deadlines into the past.
    assert manager.paused_until is not None
    assert manager._symbol_paused_until["XRP/USDT:USDT"] is not None
    past = 1.0
    manager.paused_until = past
    manager._symbol_paused_until["XRP/USDT:USDT"] = past

    labels = manager.pop_expired_pauses()
    assert sorted(labels) == ["XRP", "весь портфель"]
    # A second drain returns nothing (single notice per expiry).
    assert manager.pop_expired_pauses() == []
    assert manager.is_paused() is False
    assert manager.is_symbol_paused("XRP/USDT:USDT") is False


def test_global_pause_blocks_every_symbol_and_cleans_up() -> None:
    """A portfolio-wide pause blocks all symbols and auto-lifts on expiry."""
    manager = _risk_manager()
    deadline = manager.pause_for(7200)

    assert manager.is_symbol_paused("ETH/USDT:USDT", now=deadline - 1) is True
    assert manager.can_open_trade(0, symbol="ETH/USDT:USDT")[0] is False

    # After expiry the global pause is cleaned up and buffered for a notice.
    assert manager.is_paused(now=deadline + 1) is False
    assert manager.pop_expired_pauses() == ["весь портфель"]

