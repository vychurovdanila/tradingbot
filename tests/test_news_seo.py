"""Tests for the SEO/GEO article store (:mod:`web.news_seo`).

Covers the ``INSERT OR REPLACE`` seeding of the fourteen historical 90-day
research articles loaded from ``web/seed_articles.json``, single article lookup
by slug, and ingestion of a live ``NewsRiskGuard`` alert into an objective
analytical article. Every test uses an isolated temporary SQLite file so the
live portal database is untouched.

The Pip-Boy cover pipeline is exercised too: ``stylize_to_transparent_pipboy_png``
must only key out the outer dark backdrop (corner flood-fill) and never run any
edge detection over the finished FLUX crab-mascot line art.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image, ImageDraw

from web import pipboy_art
from web.news_seo import SeoNewsStore
from web.pipboy_art import (
    PIPBOY_PROMPT_PREFIX,
    QUOTA_FILE_NAME,
    build_scene_prompt,
    generate_hf_pipboy_cover,
    quota_remaining,
    stylize_to_transparent_pipboy_png,
)

# Slugs of the fourteen historical articles seeded from ``web/seed_articles.json``.
_EXPECTED_SEED_SLUGS: frozenset[str] = frozenset(
    {
        "btc-korrektsiya-87282-40769-uroki-likvidnosti-osen-zima-2026",
        "pochemu-setochnye-i-martingeyl-boty-slivayut-na-trende-2026",
        "fomc-i-cpi-kak-perezhit-dvustoronnie-skvizy-na-fyuchersah",
        "lovushki-market-meykerov-sbor-stopov-i-limitnyy-vkhod-atr",
        "open-interest-i-obyem-kak-otlichit-istinnyy-proboy-ot-skviza",
        "ii-i-pereobuchenie-v-algotreydinge-out-of-sample-validatsiya",
        "xrp-impuls-dekabrya-2026-razbor-sdelki-09038-08615",
        "arb-i-op-l2-sektor-osenyu-2026-razbor-synkhronnykh-proboev-19-noyabrya",
        "op-optimism-volatilnost-i-upravlenie-riskom-na-l2-kontraktakh",
        "eth-noyabrskiy-proboy-2026-razbor-sdelki-2231-2066-i-rol-etf-potokov",
        "sol-vysokaya-beta-i-skachki-oi-razbor-dvizheniya-7-noyabrya",
        "doge-impulsy-roznichnoy-likvidnosti-razbor-7-noyabrya-007138-006759",
        "ada-cardano-plavnye-trendy-razbor-oktyabrskogo-impulsa-022095-021291",
        "nekastodialnyy-algotreyding-i-komissii-1h-protiv-skalpinga",
    }
)

# The seven altcoin perpetuals traded by the bot; ``BTC`` is never traded even
# though it is tracked as a research/coin tag in the historical corpus.
_PORTFOLIO_COINS: frozenset[str] = frozenset(
    {"ETH", "SOL", "DOGE", "XRP", "ARB", "OP", "ADA"}
)

# A representative per-coin article slug seeded from the JSON corpus.
_SEEDED_COIN_SLUG = "eth-noyabrskiy-proboy-2026-razbor-sdelki-2231-2066-i-rol-etf-potokov"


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
    """The first seed inserts exactly fourteen historical articles."""
    seeded = store.seed_default_articles()
    assert seeded == 14

    articles = store.list_articles(limit=50)
    assert len(articles) == 14
    assert {article["slug"] for article in articles} == _EXPECTED_SEED_SLUGS


def test_seed_default_articles_converts_sections_to_clean_html(
    store: SeoNewsStore,
) -> None:
    """Each JSON ``sections`` pair becomes an ``<h2>`` heading + ``<p>`` body."""
    store.seed_default_articles()
    article = store.get_article(_SEEDED_COIN_SLUG)

    assert article is not None
    body = article["body_html"]
    # The corpus defines three sections per article → three headings + bodies.
    assert body.count("<h2>") == 3
    assert body.count("<p>") == 3
    assert "<h2>" in body


def test_seed_default_articles_is_idempotent(store: SeoNewsStore) -> None:
    """A second seed re-writes rows from the JSON without duplicating them."""
    store.seed_default_articles()
    first_pass = {article["slug"]: article for article in store.list_articles(50)}

    store.seed_default_articles()
    second_pass = {article["slug"]: article for article in store.list_articles(50)}

    assert len(second_pass) == 14
    # ``published_at`` comes straight from the JSON, so a stable value proves the
    # second ``INSERT OR REPLACE`` refresh did not duplicate or corrupt rows.
    for slug, article in second_pass.items():
        assert article["published_at"] == first_pass[slug]["published_at"]

def test_seed_default_articles_upserts_with_insert_or_replace(
    store: SeoNewsStore,
) -> None:
    """``INSERT OR REPLACE`` overwrites an existing row instead of ignoring it."""
    store.seed_default_articles()
    original = store.get_article(_SEEDED_COIN_SLUG)
    assert original is not None

    # Plant a stale sentinel row for an existing slug, then re-seed.
    with store._connect() as conn:
        conn.execute(
            "UPDATE seo_articles SET title = ?, body_html = ? WHERE slug = ?",
            ("УСТАРЕВШИЙ ЗАГОЛОВОК", "<p>stale</p>", _SEEDED_COIN_SLUG),
        )
        conn.commit()
    stale = store.get_article(_SEEDED_COIN_SLUG)
    assert stale is not None and stale["title"] == "УСТАРЕВШИЙ ЗАГОЛОВОК"

    store.seed_default_articles()
    refreshed = store.get_article(_SEEDED_COIN_SLUG)
    assert refreshed is not None
    assert refreshed["title"] != "УСТАРЕВШИЙ ЗАГОЛОВОК"
    assert refreshed["title"] == original["title"]
    assert refreshed["body_html"] == original["body_html"]

    # No duplicate rows are created by the REPLACE upsert.
    assert len(store.list_articles(50)) == 14


def test_seeded_article_has_russian_tldr_and_html(store: SeoNewsStore) -> None:
    """A seeded article exposes a TL;DR summary and a structured HTML body."""
    store.seed_default_articles()
    article = store.get_article(_SEEDED_COIN_SLUG)

    assert article is not None
    assert article["summary_tldr"].strip()
    assert "<h2>" in article["body_html"]
    assert "Bybit" in article["keywords"]


def test_seeded_coin_articles_never_tag_btc_as_portfolio_coin(
    store: SeoNewsStore,
) -> None:
    """No per-coin seeded article tags one of the traded coins as ``BTC``."""
    store.seed_default_articles()
    allowed_tags = _PORTFOLIO_COINS | {"BTC", "MACRO", "MARKET", "MM_TRAPS", "AI_QUANT", "COINS"}
    for article in store.list_articles(50):
        assert article["coin_tag"] in allowed_tags
        # ``BTC`` is tracked for research but never part of the traded portfolio.
        if article["coin_tag"] in _PORTFOLIO_COINS:
            assert "BTCUSDT" not in article["keywords"]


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
    assert article["category"] == "MACRO"
    assert article["summary_tldr"].strip()
    # The body is objective and structured, with a risk-control protocol.
    assert "<h2>" in article["body_html"]
    assert "NewsRiskGuard" in article["body_html"]
    # A pure macro print exposes the whole portfolio, which excludes ``BTC``.
    assert "BTC" not in article["body_html"]
    assert "ETH" in article["body_html"]
    # No salesy call-to-action leaks into the article body.
    assert "бесплатно" not in article["body_html"].lower()
    assert "подписк" not in article["body_html"].lower()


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
    assert "XRP" in article["body_html"]
    assert "BTC" not in article["body_html"]


# --- live RSS title/source normalisation (NewsRiskGuard alerts) -----------


def test_ingest_normalises_rss_source_label(store: SeoNewsStore) -> None:
    """A verbose RSS channel suffix collapses to the short outlet name."""
    slug = store.ingest_from_news_alert(
        title="Bitcoin slips below weekly support",
        source="CoinDesk: Bitcoin, Ethereum, Crypto News and Price Data",
        matched_tags=["BTC"],
        severity="medium",
    )

    article = store.get_article(slug)
    assert article is not None
    # Only the outlet name survives in the TL;DR and the body heading.
    assert "CoinDesk" in article["summary_tldr"]
    assert "Crypto News and Price Data" not in article["summary_tldr"]
    assert "Bitcoin, Ethereum" not in article["summary_tldr"]
    assert "<h2>Контекст события (CoinDesk)</h2>" in article["body_html"]

    telegraph = store.ingest_from_news_alert(
        title="Solana network upgrade ships",
        source="Cointelegraph | Crypto News",
        matched_tags=["SOL"],
        severity="low",
    )
    telegraph_article = store.get_article(telegraph)
    assert telegraph_article is not None
    assert "Cointelegraph" in telegraph_article["summary_tldr"]
    assert "Crypto News" not in telegraph_article["summary_tldr"]


def test_ingest_drops_duplicate_ticker_prefix(store: SeoNewsStore) -> None:
    """``"XRP: XRP falls..."`` never repeats the ticker in the article title."""
    slug = store.ingest_from_news_alert(
        title="XRP: XRP falls 5% after ETF decision",
        source="CoinDesk",
        matched_tags=["XRP"],
        severity="medium",
    )

    article = store.get_article(slug)
    assert article is not None
    assert article["coin_tag"] == "XRP"
    assert article["title"].startswith("XRP: XRP falls 5%")
    assert "XRP: XRP: " not in article["title"]
    assert article["title"].count("XRP falls") == 1
    # The full-name prefix alias is stripped as well.
    assert "Оперативный разбор события (CoinDesk): XRP falls 5%" in article["summary_tldr"]

    btc_slug = store.ingest_from_news_alert(
        title="BITCOIN: Bitcoin rebounds on ETF inflows",
        source="Cointelegraph",
        matched_tags=["BTC"],
        severity="low",
    )
    btc_article = store.get_article(btc_slug)
    assert btc_article is not None
    assert "BTC: BITCOIN: " not in btc_article["title"]
    assert btc_article["title"].startswith("BTC: Bitcoin rebounds")


# --- AI-driven Russian analytical articles (GigaChat fields) ---------------


def _ai_fields() -> dict[str, str]:
    """Return a representative set of GigaChat Russian analysis fields."""
    return {
        "ru_title": "Сбой в сети Solana остановил валидаторов",
        "ru_tldr": "Сеть Solana приостановила производство блоков на 40 минут.",
        "ru_market_impact": "Рост волатильности SOL и риск каскадных ликвидаций.",
        "ru_risk_comment": "Пауза по паре SOL до подтверждения на закрытой 1H-свече.",
        "risk_verdict": "PAUSE_COIN",
    }


def test_ingest_uses_ai_russian_copy_and_drops_boilerplate(
    store: SeoNewsStore,
) -> None:
    """The GigaChat Russian copy drives the article; no generic template remains."""
    fields = _ai_fields()
    slug = store.ingest_from_news_alert(
        title="Solana network outage halts validator blocks",
        source="CoinDesk",
        matched_tags=["SOL", "outage"],
        severity="medium",
        **fields,
    )

    article = store.get_article(slug)
    assert article is not None
    # Unique Russian headline from the analyst appears in the article title.
    assert "Сбой в сети Solana остановил валидаторов" in article["title"]
    # The TL;DR and body come straight from the AI fields.
    assert article["summary_tldr"] == fields["ru_tldr"]
    assert fields["ru_tldr"] in article["body_html"]
    assert fields["ru_market_impact"] in article["body_html"]
    assert fields["ru_risk_comment"] in article["body_html"]
    # The legacy boilerplate sentence is gone for good.
    assert "В первые 15" not in article["body_html"]
    assert "Информационный радар зафиксировал" not in article["body_html"]
    # The risk verdict is surfaced as a keyword for filtering/SEO.
    assert "PAUSE_COIN" in article["keywords"]


def test_ai_fields_produce_unique_slugs_per_event(store: SeoNewsStore) -> None:
    """Two different AI headlines for one source yield distinct slugs."""
    first = store.ingest_from_news_alert(
        title="Solana outage",
        source="CoinDesk",
        matched_tags=["SOL"],
        severity="medium",
        ru_title="Первый уникальный заголовок",
        ru_tldr="тлдр один",
        ru_market_impact="влияние один",
        ru_risk_comment="риск один",
    )
    second = store.ingest_from_news_alert(
        title="Solana outage",
        source="CoinDesk",
        matched_tags=["SOL"],
        severity="medium",
        ru_title="Второй уникальный заголовок",
        ru_tldr="тлдр два",
        ru_market_impact="влияние два",
        ru_risk_comment="риск два",
    )

    assert first != second
    assert len([a for a in store.list_articles(50) if a["slug"] in {first, second}]) == 2


def test_seed_purges_legacy_boilerplate_rows(store: SeoNewsStore) -> None:
    """A legacy boilerplate row is deleted by ``seed_default_articles``."""
    store.seed_default_articles()
    # Simulate a pre-AI live alert written with the generic boilerplate body.
    with store._connect() as conn:
        conn.execute(
            """
            INSERT INTO seo_articles
                (slug, title, summary_tldr, category, coin_tag, body_html, keywords, published_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-boilerplate-row",
                "Legacy: templated alert",
                "старый шаблонный разбор",
                "MARKET",
                "ETH",
                "<p>Информационный радар зафиксировал событийный триггер ликвидности: X.</p>",
                "legacy",
                "2024-01-01T00:00:00Z",
            ),
        )
        conn.commit()
    assert store.get_article("legacy-boilerplate-row") is not None

    seeded = store.seed_default_articles()

    assert seeded == 14
    assert store.get_article("legacy-boilerplate-row") is None
    for article in store.list_articles(50):
        assert "Информационный радар зафиксировал" not in article["body_html"]
        assert "В первые 15" not in article["body_html"]


# --- Pip-Boy cover prompts -------------------------------------------------


def test_seeded_articles_expose_unique_image_prompts(store: SeoNewsStore) -> None:
    """Every seeded article carries a non-empty, unique Pip-Boy cover prompt."""
    store.seed_default_articles()
    prompts = [article["image_prompt"] for article in store.list_articles(50)]

    assert len(prompts) == 14
    assert all(prompt.strip() for prompt in prompts)
    assert len(set(prompts)) == 14


def test_ingest_uses_ai_image_prompt(store: SeoNewsStore) -> None:
    """A GigaChat ``image_prompt`` is stored verbatim on the article."""
    scene = "a Vault-Boy trader surfing a giant SOL candlestick wave"
    slug = store.ingest_from_news_alert(
        title="Solana network outage halts validator blocks",
        source="CoinDesk",
        matched_tags=["SOL"],
        severity="medium",
        image_prompt=scene,
    )

    article = store.get_article(slug)
    assert article is not None
    assert article["image_prompt"] == scene


def test_seeded_articles_prompts_star_the_crab_mascot(store: SeoNewsStore) -> None:
    """Every seeded cover scene stars the bare crab mascot or a marine metaphor.

    The brand contract is a friendly round-shelled crab (or the octopus
    market-maker / liquidity whale / retail fish school) drawn in Pip-Boy comic
    line art — never a Vault-Boy human in a jumpsuit.
    """
    store.seed_default_articles()
    prompts = [article["image_prompt"].lower() for article in store.list_articles(50)]

    assert len(prompts) == 14
    for prompt in prompts:
        assert any(token in prompt for token in ("crab mascot", "fish", "octopus", "whale"))
        assert "vault-boy" not in prompt
        assert "jumpsuit" not in prompt


def test_cover_prompt_prefix_pins_the_crab_mascot_contract() -> None:
    """The FLUX prefix describes our bare crab and the emerald/black palette."""
    assert "friendly round-shelled crab mascot" in PIPBOY_PROMPT_PREFIX
    assert "pincer claws" in PIPBOY_PROMPT_PREFIX
    assert "no clothes" in PIPBOY_PROMPT_PREFIX
    assert "no jumpsuit" in PIPBOY_PROMPT_PREFIX
    assert "no humans" in PIPBOY_PROMPT_PREFIX
    assert "#34d399" in PIPBOY_PROMPT_PREFIX
    assert "#05080f" in PIPBOY_PROMPT_PREFIX
    assert "#000000" in PIPBOY_PROMPT_PREFIX

    prompt = build_scene_prompt("the crab mascot juggling two candlesticks")
    assert prompt.startswith(PIPBOY_PROMPT_PREFIX)
    assert prompt.endswith("the crab mascot juggling two candlesticks.")


def _flux_render(backdrop: tuple[int, int, int]) -> bytes:
    """Return a JPEG PNG-like FLUX render: emerald outline, dark fill, backdrop.

    The shell is drawn as a ``#34d399`` ring enclosing a ``#05080f`` fill, with a
    pincer line outside it, so a test can prove the flood-fill keeps both the
    emerald stroke and the dark interior while erasing only the outer backdrop.
    """
    source = Image.new("RGB", (512, 512), backdrop)
    draw = ImageDraw.Draw(source)
    draw.ellipse((150, 90, 362, 302), fill=(5, 8, 15), outline=(52, 211, 153), width=10)
    draw.line((236, 320, 120, 400), fill=(52, 211, 153), width=14)
    buffer = io.BytesIO()
    source.save(buffer, format="JPEG", quality=72)
    return buffer.getvalue()


@pytest.mark.parametrize("backdrop", [(0, 0, 0), (5, 8, 15)])
def test_stylize_keys_out_only_the_outer_backdrop(backdrop: tuple[int, int, int]) -> None:
    """Corner flood-fill erases the border but keeps every emerald line and fill."""
    png = stylize_to_transparent_pipboy_png(_flux_render(backdrop))
    cover = Image.open(io.BytesIO(png)).convert("RGBA")

    assert cover.size == (1024, 1024)
    alpha = cover.getchannel("A")
    # All four corners (and a far backdrop pixel) are fully transparent.
    for point in ((0, 0), (1023, 0), (0, 1023), (1023, 1023), (40, 40)):
        assert alpha.getpixel(point) == 0
    # The emerald shell stroke and the dark silhouette fill both survive.
    rim_alphas = [alpha.getpixel((512, y)) for y in range(172, 200)]
    assert max(rim_alphas) == 255
    assert alpha.getpixel((512, 420)) == 255
    # A pincer line away from the shell keeps its neon-emerald colour.
    r, g, _b, a = cover.getpixel((432, 659))
    assert a == 255 and g > 150 and g > r


def test_stylize_never_detects_edges_on_a_flat_emerald_render() -> None:
    """A finished line-art frame is preserved untouched: no inversion, no re-ink."""
    source = Image.new("RGB", (256, 256), (0, 0, 0))
    draw = ImageDraw.Draw(source)
    draw.rectangle((64, 64, 192, 192), outline=(52, 211, 153), width=8)
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")

    cover = Image.open(io.BytesIO(stylize_to_transparent_pipboy_png(buffer.getvalue())))
    cover = cover.convert("RGBA")
    # The backdrop stays transparent; the emerald stroke keeps exactly #34d399
    # (sampled at its centre — the 256 px render is centred and upscaled 4x, so
    # the hollow dark interior covers the middle of the cover).
    assert cover.getchannel("A").getpixel((5, 5)) == 0
    assert cover.getpixel((264, 400)) == (52, 211, 153, 255)
    # The dark interior enclosed by the outline is *not* keyed out.
    assert cover.getpixel((512, 512)) == (0, 0, 0, 255)


def test_ingest_derives_cover_prompt_without_ai(store: SeoNewsStore) -> None:
    """Without an AI prompt a coin-specific cover scene is derived."""
    slug = store.ingest_from_news_alert(
        title="Solana network outage halts validator blocks",
        source="CoinDesk",
        matched_tags=["SOL"],
        severity="medium",
    )

    article = store.get_article(slug)
    assert article is not None
    assert article["image_prompt"].strip()
    assert "SOL" in article["image_prompt"]


def test_image_prompt_column_migration_is_additive(tmp_path: Path) -> None:
    """An older ``seo_articles`` schema is upgraded in place on open."""
    import sqlite3

    db_path = tmp_path / "legacy" / "articles.db"
    db_path.parent.mkdir(parents=True)
    legacy = sqlite3.connect(str(db_path))
    legacy.execute(
        """
        CREATE TABLE seo_articles (
            slug TEXT PRIMARY KEY, title TEXT NOT NULL, summary_tldr TEXT NOT NULL,
            category TEXT NOT NULL, coin_tag TEXT NOT NULL, body_html TEXT NOT NULL,
            keywords TEXT NOT NULL, published_at TEXT NOT NULL
        )
        """
    )
    legacy.commit()
    legacy.close()

    store = SeoNewsStore(str(db_path))
    try:
        columns = {
            row[1]
            for row in store._connect().execute("PRAGMA table_info(seo_articles)")
        }
        assert "image_prompt" in columns
    finally:
        store.close()



# --- Pip-Boy daily quota accounting ----------------------------------------


def _seed_quota(out_dir: Path, spend: int) -> str:
    """Write a ledger that already spent ``spend`` covers today; return the day."""
    today = pipboy_art.datetime.now(pipboy_art.UTC).strftime("%Y-%m-%d")
    (out_dir / QUOTA_FILE_NAME).write_text(
        json.dumps({"date": today, "count": spend}), encoding="utf-8"
    )
    return today


def test_quota_remaining_reflects_spend(tmp_path: Path) -> None:
    """The remaining allowance is ``daily_limit`` minus today's spent count."""
    _seed_quota(tmp_path, 3)
    assert quota_remaining(tmp_path, daily_limit=15) == 12


@pytest.mark.asyncio
async def test_failed_hf_response_never_consumes_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``403``/failed Hugging Face response must not decrement the quota.

    The daily counter in ``.daily_quota.json`` is charged only after a cover is
    successfully downloaded, stylized and written to disk, so an unauthorized or
    transient HF failure leaves ``quota_remaining`` untouched.
    """
    monkeypatch.setenv("HF_TOKEN", "test-token")
    today = _seed_quota(tmp_path, spend=3)
    before = quota_remaining(tmp_path, daily_limit=15)
    assert before == 12

    # Simulate a 403: ``_request_image`` yields no bytes (just like a real
    # unauthorized router response). ``ClientSession`` is stubbed so no socket is
    # ever opened.
    async def _forbidden(*_args: object, **_kwargs: object) -> None:
        return None

    fake_session = AsyncMock()
    fake_session.__aenter__.return_value = fake_session
    fake_session.__aexit__.return_value = None
    monkeypatch.setattr(pipboy_art.aiohttp, "ClientSession", lambda *a, **k: fake_session)
    monkeypatch.setattr(pipboy_art, "_request_image", _forbidden)

    result = await generate_hf_pipboy_cover(
        "solana-outage-no-cover", "crab mascot on a broken chain", tmp_path, daily_limit=15
    )

    assert result is None
    # Quota is intact and the ledger still records exactly the pre-existing spend.
    assert quota_remaining(tmp_path, daily_limit=15) == before
    ledger = json.loads((tmp_path / QUOTA_FILE_NAME).read_text(encoding="utf-8"))
    assert ledger["date"] == today
    assert ledger["count"] == 3
    # No cover file was written either.
    assert not (tmp_path / "solana-outage-no-cover.png").exists()


@pytest.mark.asyncio
async def test_unauthorized_and_quota_guard_keep_network_calls_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the quota already exhausted the HF API is never called at all."""
    monkeypatch.setenv("HF_TOKEN", "test-token")
    _seed_quota(tmp_path, spend=15)
    assert quota_remaining(tmp_path, daily_limit=15) == 0

    called = {"hit": False}

    async def _spy(*_args: object, **_kwargs: object) -> bytes:
        called["hit"] = True
        return b"\x89PNG\r\n\x1a\n"

    monkeypatch.setattr(pipboy_art, "_request_image", _spy)

    result = await generate_hf_pipboy_cover(
        "exhausted-slug", "crab mascot", tmp_path, daily_limit=15
    )

    assert result is None
    assert called["hit"] is False
    assert quota_remaining(tmp_path, daily_limit=15) == 0


@pytest.mark.asyncio
async def test_http_410_falls_back_to_next_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``410 Gone`` on the primary model advances to the next candidate.

    ``FLUX.1-dev`` mirrors the retired ``FLUX.1-schnell`` behaviour and may
    answer ``410``; the renderer must transparently retry ``SDXL`` (the second
    candidate) instead of burning the daily quota, and the URL order proves the
    models are tried in the documented sequence.
    """
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.delenv("HF_IMAGE_MODEL", raising=False)

    requested: list[str] = []
    # A minimal, valid render for the fallback model to return.
    render = Image.new("RGB", (256, 256), (0, 0, 0))
    ImageDraw.Draw(render).rectangle(
        (64, 64, 192, 192), outline=(52, 211, 153), width=8
    )
    buffer = io.BytesIO()
    render.save(buffer, format="PNG")
    good_bytes = buffer.getvalue()

    async def _fake_post(
        _session: object,
        url: str,
        _payload: object,
        _headers: object,
        _timeout: object,
    ) -> tuple[bytes | None, int]:
        requested.append(url)
        if url.endswith("black-forest-labs/FLUX.1-dev"):
            return None, 410
        return good_bytes, 200

    monkeypatch.setattr(pipboy_art, "_post_image", _fake_post)

    result = await generate_hf_pipboy_cover(
        "fallen-model-slug", "crab mascot on a broken chain", tmp_path, daily_limit=15
    )

    assert result is not None
    assert result.exists()
    # The walk hit FLUX.1-dev first (410) then advanced to SDXL.
    assert requested == [
        "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-dev",
        "https://router.huggingface.co/hf-inference/models/stabilityai/stable-diffusion-xl-base-1.0",
    ]
    # The successful fallback consumed exactly one quota unit.
    assert quota_remaining(tmp_path, daily_limit=15) == 14

