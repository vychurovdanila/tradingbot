"""Tests for the SEO/GEO article store (:mod:`web.news_seo`).

Covers idempotent seeding of the fourteen deeply written Russian articles,
single article lookup by slug, and ingestion of a live ``NewsRiskGuard`` alert
into an analytical SEO article with a TL;DR takeaway and a Russian HTML body.
Every test uses an isolated temporary SQLite file so the live portal database is
untouched.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from web.news_seo import SeoNewsStore

# Slugs of the fourteen foundational articles seeded by ``seed_default_articles``.
_EXPECTED_SEED_SLUGS: frozenset[str] = frozenset(
    {
        "torgovyi-bot-fyuchersy-bybit",
        "lovushki-market-meykerov-na-fyuchersah-sbor-stopov",
        "ii-i-mashinnoe-obuchenie-v-kriptotreydinge-pereobuchenie",
        "kak-chitat-otkrytyy-interes-i-obyem-na-bybit",
        "torgovlya-v-dni-fomc-i-cpi-modul-newsriskguard",
        "nekastodialnyy-algotreyding-pochemu-ne-peredavat-dengi",
        "timeframe-1h-protiv-skalpinga-komissii-taker",
        "torgovlya-volatilnostyu-eth-perpetual-bybit",
        "torgovlya-volatilnostyu-sol-perpetual-bybit",
        "torgovlya-volatilnostyu-doge-perpetual-bybit",
        "torgovlya-volatilnostyu-xrp-perpetual-bybit",
        "torgovlya-volatilnostyu-arb-perpetual-bybit",
        "torgovlya-volatilnostyu-op-perpetual-bybit",
        "torgovlya-volatilnostyu-ada-perpetual-bybit",
    }
)

# The seven altcoin perpetuals traded by the bot; ``BTC`` must never appear.
_PORTFOLIO_COINS: frozenset[str] = frozenset(
    {"ETH", "SOL", "DOGE", "XRP", "ARB", "OP", "ADA"}
)


@pytest.fixture()
def store(tmp_path: Path) -> SeoNewsStore:
    """Return an isolated :class:`SeoNewsStore` backed by a temporary DB."""
    news_store = SeoNewsStore(str(tmp_path / "seo" / "articles.db"))
    try:
        yield news_store
    finally:
        news_store.close()


# --- seeding --------------------------------------------------------------


def test_seed_default_articles_creates_fourteen(store: SeoNewsStore) -> None:
    """The first seed inserts exactly fourteen foundational articles."""
    seeded = store.seed_default_articles()
    assert seeded == 14

    articles = store.list_articles(limit=50)
    assert len(articles) == 14
    assert {article["slug"] for article in articles} == _EXPECTED_SEED_SLUGS


def test_seed_default_articles_is_idempotent(store: SeoNewsStore) -> None:
    """A second seed does not duplicate or overwrite existing articles."""
    store.seed_default_articles()
    first_pass = {article["slug"]: article for article in store.list_articles(50)}

    store.seed_default_articles()
    second_pass = {article["slug"]: article for article in store.list_articles(50)}

    assert len(second_pass) == 14
    # ``published_at`` is set once, so an unchanged value proves nothing was
    # re-inserted on the second pass.
    for slug, article in second_pass.items():
        assert article["published_at"] == first_pass[slug]["published_at"]


def test_seeded_article_has_russian_tldr_and_html(store: SeoNewsStore) -> None:
    """A seeded article exposes a TL;DR summary and a structured HTML body."""
    store.seed_default_articles()
    article = store.get_article("torgovlya-volatilnostyu-eth-perpetual-bybit")

    assert article is not None
    assert article["summary_tldr"].strip()
    assert "<h2>" in article["body_html"]
    assert "Bybit" in article["keywords"]


def test_seeded_articles_never_reference_btc_as_portfolio_coin(
    store: SeoNewsStore,
) -> None:
    """No seeded article lists ``BTC`` as a traded portfolio coin."""
    store.seed_default_articles()
    for article in store.list_articles(50):
        assert article["coin_tag"] != "BTC"
        assert "BTC" not in article["keywords"]


# --- lookup ---------------------------------------------------------------


def test_get_article_returns_none_for_unknown_slug(store: SeoNewsStore) -> None:
    """An unknown slug resolves to ``None`` instead of raising."""
    store.seed_default_articles()
    assert store.get_article("does-not-exist") is None
    assert store.get_article("") is None


# --- ingestion ------------------------------------------------------------


def test_ingest_from_news_alert_creates_article(store: SeoNewsStore) -> None:
    """A macro alert becomes a valid SEO article with a TL;DR and Russian body."""
    slug = store.ingest_from_news_alert(
        title="CPI m/m (USD)",
        source="USD · High · через 20 мин",
        matched_tags=["USD", "High"],
        severity="high",
    )

    assert slug  # deterministic, non-empty URL-safe slug

    article = store.get_article(slug)
    assert article is not None
    assert article["category"] == "Новости"
    assert article["summary_tldr"].strip()
    assert "Alpha-7 v5.2" in article["body_html"]
    # Russian HTML body must be structured and cite the affected portfolio.
    assert "<h2>" in article["body_html"]
    assert "<h3>" in article["body_html"]
    # A pure macro print exposes the whole portfolio, which excludes ``BTC``.
    assert "BTC" not in article["body_html"]
    assert "ETH" in article["body_html"]


def test_ingest_from_news_alert_is_idempotent(store: SeoNewsStore) -> None:
    """Re-ingesting the same alert returns the same slug without duplicating."""
    first = store.ingest_from_news_alert(
        title="SEC sues major exchange",
        source="CryptoCompare",
        matched_tags=["ETH", "SOL", "SEC"],
        severity="medium",
    )
    second = store.ingest_from_news_alert(
        title="SEC sues major exchange",
        source="CryptoCompare",
        matched_tags=["ETH", "SOL", "SEC"],
        severity="medium",
    )

    assert first == second
    ingested = [a for a in store.list_articles(50) if a["slug"] == first]
    assert len(ingested) == 1


def test_ingested_article_targets_matched_coins(store: SeoNewsStore) -> None:
    """The risk analysis names only the coins that actually fired the alert."""
    slug = store.ingest_from_news_alert(
        title="XRP ETF approved",
        source="CryptoCompare",
        matched_tags=["XRP", "ETF"],
        severity="medium",
    )

    article = store.get_article(slug)
    assert article is not None
    assert article["coin_tag"] == "XRP"
    assert "<b>XRP</b>" in article["body_html"]
    assert "<b>BTC</b>" not in article["body_html"]
