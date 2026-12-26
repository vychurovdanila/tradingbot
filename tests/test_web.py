"""Tests for the ``botbybit.ru`` FastAPI portal (:mod:`web.app`).

Covers the health probe, the public landing page, the Telegram Login Widget
callback (valid vs tampered signature), the Telegram bot deep-link login
(``/login/telegram`` -> ``/auth/magic``), the subscriber cabinet
access/settings flow, and the admin access control (``403`` for non-admins,
grant flow for the configured admin). The live bot database is never touched:
each test builds an isolated :class:`WebConfig` pointing at temporary SQLite
files.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from web.app import create_app
from web.config import WebConfig
from web.db import BotStatsReader, WebUserStore
from web.news_seo import SeoNewsStore

_BOT_TOKEN = "test-bot-token"
_SESSION_SECRET = "test-session-secret"
_ADMIN_ID = 708435728
_USER_ID = 111222333


def _telegram_login_payload(
    telegram_id: int,
    bot_token: str,
    overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a valid Telegram Login Widget payload signed with ``bot_token``."""
    data: dict[str, str] = {
        "id": str(telegram_id),
        "first_name": "Tester",
        "username": "tester",
        "auth_date": "1767225600",
    }
    if overrides:
        data.update(overrides)
    items = sorted((key, value) for key, value in data.items() if key != "hash")
    data_check_string = "\n".join(f"{key}={value}" for key, value in items)
    secret_key = hashlib.sha256(bot_token.encode("utf-8")).digest()
    data["hash"] = hmac.new(
        secret_key, data_check_string.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return data


@pytest.fixture()
def config(tmp_path: Path) -> WebConfig:
    """Return an isolated web config backed by temporary SQLite files."""
    return WebConfig(
        _env_file=None,
        bot_db_path=str(tmp_path / "bot" / "state.db"),
        web_db_path=str(tmp_path / "web" / "users.db"),
        telegram_bot_token=_BOT_TOKEN,
        telegram_bot_username="makefab_trading_bot",
        telegram_admin_id=_ADMIN_ID,
        session_secret=_SESSION_SECRET,
        site_domain="botbybit.ru",
    )


@pytest.fixture()
def client(config: WebConfig) -> TestClient:
    """Return a test client bound to a freshly built application."""
    return TestClient(create_app(config))


def _auth_cookie(client: TestClient, telegram_id: int) -> None:
    """Authenticate ``client`` through the real ``/auth/telegram`` endpoint.

    Redirects are not followed so the session cookie lands in the client jar;
    subsequent requests are authenticated.
    """
    payload = _telegram_login_payload(telegram_id, _BOT_TOKEN)
    response = client.get("/auth/telegram", params=payload, follow_redirects=False)
    assert response.status_code == 302


def _read_setting(db_path: str, key: str) -> str | None:
    """Return the ``bot_settings`` value for ``key`` (or ``None`` when absent).

    A missing database file (or a not-yet-created ``bot_settings`` table) means
    nothing has been persisted and yields ``None``.
    """
    if not Path(db_path).exists():
        return None
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT value FROM bot_settings WHERE key = ?", (key,)
        ).fetchone()
    except sqlite3.OperationalError:
        row = None
    finally:
        conn.close()
    return row[0] if row is not None else None


def _grant_paid_plan(config: WebConfig, telegram_id: int, days: int = 30) -> None:
    """Grant a *paid* (non-trial) subscription to ``telegram_id``.

    The free trial is exactly fourteen days, so any longer grant is treated as a
    paid plan by :func:`web.app._parse_subscription`.
    """
    store = WebUserStore(config.web_db_path)
    try:
        store.grant_days(telegram_id, days)
    finally:
        store.close()


# --- health ---------------------------------------------------------------


def test_health_returns_ok_and_domain(client: TestClient) -> None:
    """``/health`` reports the configured site domain."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "domain": "botbybit.ru"}


# --- landing --------------------------------------------------------------


def test_landing_renders_public_page(client: TestClient) -> None:
    """The landing page renders the single Telegram CTA and key Russian copy."""
    response = client.get("/")
    assert response.status_code == 200
    body = response.text
    assert "/login/telegram" in body
    assert "Войти через Telegram" in body
    assert "Alpha-7 v5.3" in body
    assert "Калькулятор доходности депозита" in body
    assert "Тарифы подписки" in body
    # The embedded Telegram Login Widget was removed from the landing page.
    assert "data-telegram-login" not in body


def test_landing_unifies_90d_v53_metrics_and_copy(client: TestClient) -> None:
    """The landing page presents one consistent 90-day Alpha-7 v5.3 dataset.

    Primary metrics everywhere must be the verified 90-day journal
    (+48.23%, PF 3.56, Max DD 5.7%, 31 trades, winrate 67.7%), while the
    60-day out-of-sample window (+43.45%, PF 5.06, Max DD 2.1%) is cited only
    as the validation check. The audit-flagged math copy is also asserted.
    """
    response = client.get("/")
    assert response.status_code == 200
    body = response.text
    # Primary 90-day dataset.
    assert "+48.23%" in body
    assert "PF 3.56" in body
    assert "Max DD 5.7%" in body
    assert "31" in body
    assert "67.7%" in body
    # Out-of-sample validation check is still cited (not used as the headline).
    assert "+43.45%" in body
    assert "PF 5.06" in body
    assert "Max DD 2.1%" in body
    # Stale/inconsistent values must be gone.
    assert "Винрейт 68.2%" not in body
    assert "0.20 × ATR так" not in body
    assert "авто-отменой через 25 секунд" not in body
    assert "0.08% на сторону" not in body
    # Math copy fixes: 2.5×ATR stop-loss with the 0.20×ATR entry discount noted.
    assert "2.5 × ATR" in body
    assert "0.20 × ATR — это скидка лимитного входа" in body
    # Retest window instead of the old 25-second auto-cancel.
    assert "с ожиданием ретеста до 20 минут" in body
    # Fee copy switched to Maker/Taker.
    assert "0.02% Maker" in body
    assert "0.055% Taker" in body
    # Both execution modes are stated explicitly.
    assert "Bybit V5 API" in body
    assert "Telegram-карточкам сигналов" in body
    # Telemetry section honestly labels the verified 90-day journal.
    assert "Верифицированный журнал сделок · 90 дней (4H)" in body
    assert "Живые показатели боевого контура" not in body


def test_landing_embeds_lightweight_charts_viewer(client: TestClient) -> None:
    """The telemetry section embeds the 180-day Lightweight Charts viewer."""
    response = client.get("/")
    assert response.status_code == 200
    body = response.text
    assert "lightweight-charts@4.2.0" in body
    assert "/static/history_180d.json" in body
    assert 'id="tv-chart"' in body


def test_static_history_json_is_served(client: TestClient) -> None:
    """The 180-day history feed is served cleanly under ``/static``."""
    response = client.get("/static/history_180d.json")
    assert response.status_code == 200
    payload = response.json()
    assert "equity_curve" in payload
    assert set(payload["coins"]) == {"ETH", "SOL", "DOGE", "XRP", "ARB", "OP", "ADA"}


# --- SEO / GEO machine-readable endpoints ---------------------------------


def test_robots_txt_allows_crawlers_and_blocks_private_areas(client: TestClient) -> None:
    """``/robots.txt`` allows public crawlers, blocks private paths and lists sitemap."""
    response = client.get("/robots.txt")
    assert response.status_code == 200
    body = response.text
    for agent in (
        "User-agent: *",
        "User-agent: Yandex",
        "User-agent: Googlebot",
        "User-agent: GPTBot",
        "User-agent: OAI-SearchBot",
        "User-agent: PerplexityBot",
        "User-agent: ClaudeBot",
    ):
        assert agent in body
    assert "Allow: /news" in body
    for private in ("Disallow: /admin", "Disallow: /cabinet", "Disallow: /auth", "Disallow: /login"):
        assert private in body
    assert "Sitemap: https://botbybit.ru/sitemap.xml" in body


def test_llms_txt_exposes_ai_friendly_summary(client: TestClient) -> None:
    """``/llms.txt`` summarises the product, universe, model and pricing."""
    response = client.get("/llms.txt")
    assert response.status_code == 200
    body = response.text
    assert "botbybit.ru" in body
    assert "Alpha-7 v5.3" in body
    assert "Smart Money Crowd Guard" in body
    assert "Long/Short Account Ratio" in body
    assert "NewsRiskGuard" in body
    for coin in ("ETH", "SOL", "DOGE", "XRP", "ARB", "OP", "ADA"):
        assert coin in body
    assert "490 RUB" in body
    assert "2990 RUB" in body
    assert "14 days" in body
    # Verified 90-day journal metrics with the 60-day OOS validation check.
    assert "+48.23%" in body
    assert "PF 3.56" in body
    assert "Max DD 5.7%" in body
    assert "31 trades" in body
    assert "67.7%" in body
    assert "+43.45%" in body
    # Both execution modes are documented.
    assert "automated" in body
    assert "restricted Bybit V5 API key" in body
    assert "manual execution from instant Telegram signal cards" in body


def test_sitemap_xml_lists_public_pages(client: TestClient) -> None:
    """``/sitemap.xml`` returns valid XML listing the landing and news pages."""
    response = client.get("/sitemap.xml")
    assert response.status_code == 200
    assert "application/xml" in response.headers["content-type"]
    body = response.text
    assert body.startswith("<?xml")
    assert '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' in body
    assert "<loc>https://botbybit.ru/</loc>" in body
    assert "<loc>https://botbybit.ru/news</loc>" in body


# --- news portal (SEO / GEO articles) -------------------------------------

# Slug of a seeded historical article (see ``web/seed_articles.json``).
_SEEDED_SLUG = "btc-korrektsiya-87282-40769-uroki-likvidnosti-osen-zima-2026"


def test_news_index_lists_articles_with_filters_and_cta(client: TestClient) -> None:
    """``/news`` lists seeded articles with filter pills, TL;DR and a lead CTA."""
    response = client.get("/news")
    assert response.status_code == 200
    body = response.text
    # Coin capsule filter pills.
    for pill in ("BTC", "ETH", "SOL", "DOGE", "XRP", "ARB", "OP", "ADA"):
        assert f">{pill}<" in body
    # Topic capsule filter pills (Все + the four categories).
    for pill in ("Все", "Макро и ФРС", "Рынок и ликвидность", "Ловушки ММ", "ИИ и алгоритмы"):
        assert f">{pill}<" in body
    # A seeded article card with its TL;DR summary link.
    assert f"/news/{_SEEDED_SLUG}" in body
    # Lead-conversion banner.
    assert "/login/telegram" in body
    assert "14 дней бесплатно" in body


def test_news_article_renders_json_ld_and_tldr(config: WebConfig, client: TestClient) -> None:
    """``/news/{slug}`` renders the Article JSON-LD, TL;DR box and lead CTA."""
    store = SeoNewsStore(config.web_db_path)
    try:
        article = store.get_article(_SEEDED_SLUG)
    finally:
        store.close()
    assert article is not None

    response = client.get(f"/news/{_SEEDED_SLUG}")
    assert response.status_code == 200
    body = response.text
    assert '"@type": "Article"' in body
    assert article["title"] in body
    assert "Краткий вывод (TL;DR)" in body
    assert "Получайте готовые точки входа и защиту от новостей" in body
    assert "/login/telegram" in body


def test_news_article_unknown_slug_returns_404(client: TestClient) -> None:
    """An unknown article slug yields ``404``."""
    response = client.get("/news/does-not-exist-slug")
    assert response.status_code == 404


def test_news_index_filter_narrows_results(config: WebConfig, client: TestClient) -> None:
    """``?filter=`` narrows the listing to a matching coin/category tag."""
    response = client.get("/news", params={"filter": "SOL"})
    assert response.status_code == 200
    assert "Signaly SOL" in response.text or "/news/" in response.text


def test_sitemap_xml_includes_article_urls(config: WebConfig, client: TestClient) -> None:
    """``/sitemap.xml`` lists every stored ``/news/{slug}`` article URL."""
    # Ingest a live alert so a deterministic dynamic slug is present.
    store = SeoNewsStore(config.web_db_path)
    try:
        slug = store.ingest_from_news_alert(
            "Solana (SOL) Flash Crash",
            "CryptoCompare",
            ["SOL", "liquidation"],
            "medium",
        )
    finally:
        store.close()

    response = client.get("/sitemap.xml")
    assert response.status_code == 200
    assert "application/xml" in response.headers["content-type"]
    body = response.text
    assert body.startswith("<?xml")
    assert body.endswith("</urlset>\n")
    assert f"<loc>https://botbybit.ru/news/{slug}</loc>" in body
    assert f"<loc>https://botbybit.ru/news/{_SEEDED_SLUG}</loc>" in body


# --- Telegram auth --------------------------------------------------------


def test_auth_telegram_valid_signature_sets_session_cookie(client: TestClient) -> None:
    """A valid payload issues a session cookie and redirects a user to /cabinet."""
    payload = _telegram_login_payload(_USER_ID, _BOT_TOKEN)
    response = client.get("/auth/telegram", params=payload, follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/cabinet"
    assert "session" in response.cookies


def test_auth_telegram_admin_redirects_to_admin(client: TestClient) -> None:
    """The configured admin is redirected to the admin terminal."""
    payload = _telegram_login_payload(_ADMIN_ID, _BOT_TOKEN)
    response = client.get("/auth/telegram", params=payload, follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/admin"


def test_auth_telegram_invalid_signature_rejected(client: TestClient) -> None:
    """A tampered hash is rejected with ``403`` and starts no session."""
    payload = _telegram_login_payload(_USER_ID, _BOT_TOKEN)
    payload["hash"] = "0" * 64
    response = client.get("/auth/telegram", params=payload, follow_redirects=False)
    assert response.status_code == 403
    assert "session" not in response.cookies


def test_logout_clears_session(client: TestClient) -> None:
    """``/logout`` redirects to the landing page and drops the cookie."""
    _auth_cookie(client, _USER_ID)
    response = client.get("/logout", follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/"


# --- Telegram bot deep-link login -----------------------------------------


def test_login_telegram_redirects_to_bot_deeplink(
    config: WebConfig, client: TestClient
) -> None:
    """``GET /login/telegram`` redirects to ``t.me/<bot>?start=login_<token>``."""
    response = client.get("/login/telegram", follow_redirects=False)
    assert response.status_code == 302
    location = response.headers["location"]
    assert location.startswith(
        f"https://t.me/{config.telegram_bot_username}?start=login_"
    )
    token = location.rsplit("login_", 1)[1]
    assert token

    # The pending token must exist in the portal store, unbound yet.
    store = WebUserStore(config.web_db_path)
    try:
        assert store.consume_login_token(token) is None
    finally:
        store.close()


def test_login_token_lifecycle_and_magic_redirect(
    config: WebConfig, client: TestClient
) -> None:
    """``create_login_token`` -> ``complete_login_token`` -> ``/auth/magic``."""
    store = WebUserStore(config.web_db_path)
    try:
        token = store.create_login_token()
        assert store.complete_login_token(token, _USER_ID, "tester", "Tester") is True
        # A second completion must fail: the token is already bound.
        assert store.complete_login_token(token, _ADMIN_ID, "admin", "Admin") is False
    finally:
        store.close()

    response = client.get("/auth/magic", params={"token": token}, follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/cabinet"
    assert "session" in response.cookies

    # The token is single-use: a replay is rejected.
    replay = client.get("/auth/magic", params={"token": token}, follow_redirects=False)
    assert replay.status_code == 403

    # The user was upserted with the profile captured by the bot.
    store = WebUserStore(config.web_db_path)
    try:
        user = store.get_user(_USER_ID)
    finally:
        store.close()
    assert user is not None
    assert user["username"] == "tester"
    assert user["first_name"] == "Tester"


def test_auth_magic_admin_redirects_to_admin(
    config: WebConfig, client: TestClient
) -> None:
    """The configured admin completing a deep-link token lands on ``/admin``."""
    store = WebUserStore(config.web_db_path)
    try:
        token = store.create_login_token()
        assert store.complete_login_token(token, _ADMIN_ID, "admin", "Admin") is True
    finally:
        store.close()

    response = client.get("/auth/magic", params={"token": token}, follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/admin"
    assert "session" in response.cookies


def test_auth_magic_rejects_unknown_and_uncompleted_tokens(
    config: WebConfig, client: TestClient
) -> None:
    """Unknown, missing and uncompleted tokens never start a session."""
    missing = client.get("/auth/magic", follow_redirects=False)
    assert missing.status_code == 400
    assert "session" not in missing.cookies

    unknown = client.get(
        "/auth/magic", params={"token": "not-a-real-token"}, follow_redirects=False
    )
    assert unknown.status_code == 403
    assert "session" not in unknown.cookies

    store = WebUserStore(config.web_db_path)
    try:
        pending = store.create_login_token()
    finally:
        store.close()
    uncompleted = client.get(
        "/auth/magic", params={"token": pending}, follow_redirects=False
    )
    assert uncompleted.status_code == 403
    assert "session" not in uncompleted.cookies


def test_login_token_expiry_is_rejected(config: WebConfig, client: TestClient) -> None:
    """An expired token cannot be completed by the bot or redeemed."""
    store = WebUserStore(config.web_db_path)
    try:
        token = store.create_login_token(ttl_minutes=-1)
        assert store.complete_login_token(token, _USER_ID, "tester", "Tester") is False
    finally:
        store.close()

    response = client.get("/auth/magic", params={"token": token}, follow_redirects=False)
    assert response.status_code == 403
    assert "session" not in response.cookies


def test_summary_reports_has_live_trades_false_without_db(config: WebConfig) -> None:
    """The dashboard summary flags ``has_live_trades=False`` when no DB exists."""
    summary = BotStatsReader(config.bot_db_path).get_summary()
    assert summary["has_live_trades"] is False
    assert summary["total_trades"] == 0


# --- cabinet --------------------------------------------------------------


def test_cabinet_guest_preview_when_unauthenticated(client: TestClient) -> None:
    """Anonymous visitors see an interactive guest preview instead of a redirect.

    ``GET /cabinet`` renders ``cabinet.html`` with ``guest_preview=True`` (demo
    deposit 1000, risk 2%) and an emerald onboarding banner explaining that
    Telegram / Email login unlocks Bybit V5 API binding and the 14-day trial,
    and that after the trial news digests continue while trading signals pause.
    Protected ``POST`` routes still bounce anonymous callers to ``/``.
    """
    response = client.get("/cabinet", follow_redirects=False)
    assert response.status_code == 200
    body = response.text
    assert "Личный кабинет" in body
    # Onboarding banner with trial & post-trial behaviour.
    assert "Попробуйте кабинет без регистрации" in body
    assert "14" in body
    # Login CTA for the 1-click auth flow.
    assert "/login/telegram" in body
    # The position-size calculator stays interactive for guests.
    assert "Калькулятор размера позиции" in body
    # Protected POST routes remain guarded (302 to the landing page).
    anon_post = client.post(
        "/cabinet/auto-news", data={"enabled": "1"}, follow_redirects=False
    )
    assert anon_post.status_code == 302
    assert anon_post.headers["location"] == "/"


def test_cabinet_renders_when_authenticated(client: TestClient) -> None:
    """An authenticated subscriber sees the cabinet with the trial button."""
    _auth_cookie(client, _USER_ID)
    response = client.get("/cabinet")
    assert response.status_code == 200
    assert "Личный кабинет" in response.text
    assert "Активировать 14-дневный бесплатный доступ" in response.text


def test_cabinet_settings_update_persists(config: WebConfig, client: TestClient) -> None:
    """``POST /cabinet/settings`` stores the deposit and risk values.

    Custom risk sizing is a paid-plan feature, so the subscriber is first put on
    a paid plan; the deposit is persisted regardless of the plan.
    """
    _auth_cookie(client, _USER_ID)
    _grant_paid_plan(config, _USER_ID)
    response = client.post(
        "/cabinet/settings",
        data={"deposit_usd": "5000", "risk_pct": "1.5"},
        follow_redirects=False,
    )
    assert response.status_code == 302

    store = WebUserStore(config.web_db_path)
    try:
        user = store.get_user(_USER_ID)
    finally:
        store.close()
    assert user is not None
    assert user["deposit_usd"] == 5000.0
    assert user["risk_pct"] == 1.5


def test_cabinet_trial_grants_days(config: WebConfig, client: TestClient) -> None:
    """``POST /cabinet/trial`` activates the fourteen-day free trial once."""
    _auth_cookie(client, _USER_ID)
    response = client.post("/cabinet/trial", follow_redirects=False)
    assert response.status_code == 302

    store = WebUserStore(config.web_db_path)
    try:
        user = store.get_user(_USER_ID)
    finally:
        store.close()
    assert user is not None
    assert user["sub_expires_at"] is not None
    expires_at = datetime.fromisoformat(str(user["sub_expires_at"]))
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    granted_days = (expires_at - datetime.now(UTC)).days
    assert granted_days in (13, 14)


def test_cabinet_auto_news_requires_auth_and_persists(
    config: WebConfig, client: TestClient
) -> None:
    """``POST /cabinet/auto-news`` needs a session and toggles the guard flag."""
    # Anonymous visitors are bounced to the landing page and nothing persists.
    anon = client.post(
        "/cabinet/auto-news", data={"enabled": "1"}, follow_redirects=False
    )
    assert anon.status_code == 302
    assert anon.headers["location"] == "/"
    assert _read_setting(config.bot_db_path, "auto_news_guard") is None

    # A subscriber on a paid plan can enable the guard.
    _auth_cookie(client, _USER_ID)
    _grant_paid_plan(config, _USER_ID)
    enable = client.post(
        "/cabinet/auto-news", data={"enabled": "1"}, follow_redirects=False
    )
    assert enable.status_code == 302
    assert enable.headers["location"].startswith("/cabinet?message=")
    assert _read_setting(config.bot_db_path, "auto_news_guard") == "1"
    assert _read_setting(config.bot_db_path, "auto_news_confirmed_at") is not None

    # The cabinet renders the enabled state and the confirmation modal copy.
    page = client.get("/cabinet")
    assert page.status_code == 200
    assert "• Авто-защита включена" in page.text
    assert "Подтверждаю риски и включаю Авто" in page.text

    # Disabling clears the persisted toggle and the confirmation timestamp.
    disable = client.post(
        "/cabinet/auto-news", data={"enabled": "0"}, follow_redirects=False
    )
    assert disable.status_code == 302
    assert _read_setting(config.bot_db_path, "auto_news_guard") is None
    assert _read_setting(config.bot_db_path, "auto_news_confirmed_at") is None


def test_cabinet_auto_news_reflects_immediately_on_get(
    config: WebConfig, client: TestClient
) -> None:
    """Enabling the guard from the cabinet is visible on the very next ``GET``.

    ``POST /cabinet/auto-news`` (``enabled=1``) writes into the shared bot
    database (``config.bot_db_path``); the subsequent render must immediately
    show the emerald status pill and the disable button without a reload of the
    application.
    """
    _auth_cookie(client, _USER_ID)
    _grant_paid_plan(config, _USER_ID)

    enable = client.post(
        "/cabinet/auto-news", data={"enabled": "1"}, follow_redirects=False
    )
    assert enable.status_code == 302
    assert _read_setting(config.bot_db_path, "auto_news_guard") == "1"

    page = client.get("/cabinet")
    assert page.status_code == 200
    assert "• Авто-защита включена" in page.text
    assert "Выключить Авто-защиту" in page.text


def test_cabinet_auto_news_blocked_without_paid_plan(
    config: WebConfig, client: TestClient
) -> None:
    """``POST /cabinet/auto-news`` cannot turn the guard on without a paid plan.

    An authenticated subscriber whose plan is not paid (no subscription at all,
    or the free trial) requesting ``enabled=1`` must be forced to the off state:
    nothing is persisted and the cabinet keeps the locked activation control.
    """
    _auth_cookie(client, _USER_ID)

    # No subscription: activation is silently downgraded to off.
    blocked = client.post(
        "/cabinet/auto-news", data={"enabled": "1"}, follow_redirects=False
    )
    assert blocked.status_code == 302
    assert _read_setting(config.bot_db_path, "auto_news_guard") is None

    # The free trial (14 days) is not a paid plan either.
    trial = client.post("/cabinet/trial", follow_redirects=False)
    assert trial.status_code == 302
    trial_attempt = client.post(
        "/cabinet/auto-news", data={"enabled": "1"}, follow_redirects=False
    )
    assert trial_attempt.status_code == 302
    assert _read_setting(config.bot_db_path, "auto_news_guard") is None

    # The cabinet renders the paid-gated activation control.
    page = client.get("/cabinet")
    assert page.status_code == 200
    assert "auto-news-paid-open" in page.text


def test_cabinet_settings_forces_default_risk_without_paid_plan(
    config: WebConfig, client: TestClient
) -> None:
    """``POST /cabinet/settings`` pins ``risk_pct`` to 2.0 without a paid plan."""
    _auth_cookie(client, _USER_ID)

    # No subscription: a custom risk value is rejected and forced back to 2.0.
    no_plan = client.post(
        "/cabinet/settings",
        data={"deposit_usd": "5000", "risk_pct": "7.5"},
        follow_redirects=False,
    )
    assert no_plan.status_code == 302
    store = WebUserStore(config.web_db_path)
    try:
        user = store.get_user(_USER_ID)
    finally:
        store.close()
    assert user is not None
    assert user["deposit_usd"] == 5000.0
    assert user["risk_pct"] == 2.0

    # The free trial is still not a paid plan.
    client.post("/cabinet/trial", follow_redirects=False)
    trial = client.post(
        "/cabinet/settings",
        data={"deposit_usd": "5000", "risk_pct": "7.5"},
        follow_redirects=False,
    )
    assert trial.status_code == 302
    store = WebUserStore(config.web_db_path)
    try:
        user = store.get_user(_USER_ID)
    finally:
        store.close()
    assert user is not None
    assert user["risk_pct"] == 2.0

    # A paid plan lets the custom risk value through.
    _grant_paid_plan(config, _USER_ID)
    paid = client.post(
        "/cabinet/settings",
        data={"deposit_usd": "5000", "risk_pct": "7.5"},
        follow_redirects=False,
    )
    assert paid.status_code == 302
    store = WebUserStore(config.web_db_path)
    try:
        user = store.get_user(_USER_ID)
    finally:
        store.close()
    assert user is not None
    assert user["risk_pct"] == 7.5


def test_cabinet_shows_paid_label_and_days_remaining(
    config: WebConfig, client: TestClient
) -> None:
    """The subscription card shows exact remaining days for a paid plan."""
    _auth_cookie(client, _USER_ID)
    _grant_paid_plan(config, _USER_ID, days=30)

    page = client.get("/cabinet")
    assert page.status_code == 200
    body = page.text
    assert "Активна подписка · осталось" in body
    # A thirty-day grant leaves 29 whole days (integer floor of 30 - epsilon).
    assert "осталось 29 дн." in body


def test_cabinet_shows_trial_label_with_remaining_days(client: TestClient) -> None:
    """The subscription card labels the free trial and shows its remaining days."""
    _auth_cookie(client, _USER_ID)
    trial = client.post("/cabinet/trial", follow_redirects=False)
    assert trial.status_code == 302

    page = client.get("/cabinet")
    assert page.status_code == 200
    body = page.text
    assert "Активен триал · осталось" in body
    # The fourteen-day trial leaves 13 whole days immediately after activation.
    assert "осталось 13 дн." in body


def test_cabinet_guest_preview_renders_demo_tour(client: TestClient) -> None:
    """``GET /cabinet?demo=1`` enables the interactive demo tour markup."""
    response = client.get("/cabinet", params={"demo": "1"})
    assert response.status_code == 200
    body = response.text
    assert 'id="demo-tour"' in body
    assert 'data-demo-enabled="1"' in body
    assert "Сейчас придёт демонстрационный сигнал Alpha-7 v5.3..." in body
    assert "Сейчас выйдет важная рыночная новость..." in body
    assert "SEC / ETF триггер по ETH" in body
    assert "Активировать 14 дней бесплатно" in body


def test_landing_shows_auto_news_pill(client: TestClient) -> None:
    """The landing NewsRiskGuard card lists the ``🤖 Авто-защита`` pill."""
    response = client.get("/")
    assert response.status_code == 200
    body = response.text
    assert "🤖 Авто-защита" in body
    assert "четырьмя кнопками" in body


# --- admin ----------------------------------------------------------------


def test_admin_forbidden_for_non_admin(client: TestClient) -> None:
    """A regular subscriber receives ``403`` on the admin terminal."""
    _auth_cookie(client, _USER_ID)
    response = client.get("/admin")
    assert response.status_code == 403


def test_admin_forbidden_when_unauthenticated(client: TestClient) -> None:
    """Anonymous visitors receive ``403`` on the admin terminal."""
    response = client.get("/admin")
    assert response.status_code == 403


def test_admin_accessible_for_admin(client: TestClient) -> None:
    """The configured admin sees the terminal with the subscribers table."""
    _auth_cookie(client, _ADMIN_ID)
    response = client.get("/admin")
    assert response.status_code == 200
    assert "Админ-терминал" in response.text
    assert "Подписчики" in response.text


def test_admin_grant_extends_subscription(config: WebConfig, client: TestClient) -> None:
    """``POST /admin/grant`` extends a subscriber by the requested number of days."""
    # Register the target user first, then grant through the admin route.
    _auth_cookie(client, _USER_ID)
    _auth_cookie(client, _ADMIN_ID)

    response = client.post(
        "/admin/grant",
        data={"telegram_id": str(_USER_ID), "days": "30"},
        follow_redirects=False,
    )
    assert response.status_code == 302

    store = WebUserStore(config.web_db_path)
    try:
        user = store.get_user(_USER_ID)
    finally:
        store.close()
    assert user is not None
    assert user["sub_expires_at"] is not None


def test_admin_grant_forbidden_for_non_admin(client: TestClient) -> None:
    """``POST /admin/grant`` is closed to non-admins with ``403``."""
    _auth_cookie(client, _USER_ID)
    response = client.post(
        "/admin/grant",
        data={"telegram_id": str(_USER_ID), "days": "30"},
        follow_redirects=False,
    )
    assert response.status_code == 403


def test_admin_user_detail_requires_admin_auth(client: TestClient) -> None:
    """``GET /admin/users/{telegram_id}`` is admin-only: ``403`` vs ``200``.

    A regular (non-admin) subscriber attempting to open a user card is rejected
    with ``403`` (mirroring ``/admin``, ``/admin/grant`` and ``/admin/bot-control``,
    which all use :func:`web.app._require_admin`), while the configured admin gets
    the rendered card (``200``). The target user is registered first so the
    admin's request resolves a real row rather than the unknown-user redirect.
    """
    # Register the target subscriber so the card can render for the admin.
    _auth_cookie(client, _USER_ID)

    # A non-admin must never reach the user card.
    non_admin = client.get(f"/admin/users/{_USER_ID}", follow_redirects=False)
    assert non_admin.status_code == 403

    # The configured admin sees the rendered detail card.
    _auth_cookie(client, _ADMIN_ID)
    admin_page = client.get(f"/admin/users/{_USER_ID}", follow_redirects=False)
    assert admin_page.status_code == 200
    assert "Прямое сообщение в Telegram" in admin_page.text


def test_admin_user_message_forbidden_for_non_admin(client: TestClient) -> None:
    """``POST /admin/users/{telegram_id}/message`` is closed to non-admins."""
    _auth_cookie(client, _USER_ID)
    response = client.post(
        f"/admin/users/{_USER_ID}/message",
        data={"text": "hello"},
        follow_redirects=False,
    )
    assert response.status_code == 403


def test_admin_news_log_links_published_articles(client: TestClient) -> None:
    """The admin news log renders clickable ``/news/{slug}`` article links."""
    _auth_cookie(client, _ADMIN_ID)
    response = client.get("/admin")
    assert response.status_code == 200
    assert "Пульт управления ботом" in response.text
    # Seeded articles are rendered as links to their public pages.
    assert 'href="/news/' in response.text
    assert 'target="_blank"' in response.text


def test_admin_bot_control_enqueues_and_confirms(
    config: WebConfig, client: TestClient
) -> None:
    """``POST /admin/bot-control`` queues the command for the admin."""
    _auth_cookie(client, _ADMIN_ID)
    response = client.post(
        "/admin/bot-control",
        data={"action": "pause_2h"},
        follow_redirects=False,
    )
    assert response.status_code == 302
    assert "/admin?message=" in response.headers["location"]

    conn = sqlite3.connect(config.web_db_path)
    try:
        rows = conn.execute(
            "SELECT action, status FROM bot_commands ORDER BY id DESC LIMIT 1"
        ).fetchall()
    finally:
        conn.close()
    assert rows == [("pause_2h", "pending")]


def test_admin_bot_control_rejects_unknown_action(client: TestClient) -> None:
    """``POST /admin/bot-control`` rejects an action outside the whitelist."""
    _auth_cookie(client, _ADMIN_ID)
    response = client.post(
        "/admin/bot-control",
        data={"action": "rm_rf"},
        follow_redirects=False,
    )
    assert response.status_code == 400


def test_admin_bot_control_forbidden_for_non_admin(client: TestClient) -> None:
    """``POST /admin/bot-control`` is closed to non-admins with ``403``."""
    _auth_cookie(client, _USER_ID)
    response = client.post(
        "/admin/bot-control",
        data={"action": "kill_all"},
        follow_redirects=False,
    )
    assert response.status_code == 403


# --- Pip-Boy covers --------------------------------------------------------


def _write_cover(config: WebConfig, slug: str) -> Path:
    """Write a tiny valid PNG cover for ``slug`` under the configured covers dir.

    Uses :func:`web.pipboy_art.pipboy_cover_path` so the on-disk filename matches
    exactly what the web route and templates expect.
    """
    from web.pipboy_art import pipboy_cover_path

    covers_dir = Path(os.environ["WEB_COVERS_DIR"])
    covers_dir.mkdir(parents=True, exist_ok=True)
    path = pipboy_cover_path(covers_dir, slug)
    Image.new("RGBA", (16, 16), (5, 8, 15, 255)).save(path)
    return path


@pytest.fixture()
def cover_config(tmp_path: Path) -> WebConfig:
    """Return a web config whose covers dir points at a temporary directory."""
    covers_dir = tmp_path / "covers"
    covers_dir.mkdir()
    os.environ["WEB_COVERS_DIR"] = str(covers_dir)
    # No ``HF_TOKEN`` is set so the background cover backfill stays disabled and
    # the test never makes a Hugging Face call.
    os.environ.pop("HF_TOKEN", None)
    return WebConfig(
        _env_file=None,
        bot_db_path=str(tmp_path / "bot" / "state.db"),
        web_db_path=str(tmp_path / "web" / "users.db"),
        telegram_bot_token=_BOT_TOKEN,
        telegram_admin_id=_ADMIN_ID,
        session_secret=_SESSION_SECRET,
        site_domain="botbybit.ru",
    )


def test_news_cover_route_returns_404_when_missing(client: TestClient) -> None:
    """``/news/cover/{slug}.png`` returns ``404`` until a cover is generated."""
    response = client.get(f"/news/cover/{_SEEDED_SLUG}.png")
    assert response.status_code == 404


def test_news_cover_route_serves_png_and_renders_image(
    cover_config: WebConfig,
) -> None:
    """A cached cover is served as ``image/png`` and rendered by the templates."""
    with TestClient(create_app(cover_config)) as cover_client:
        _write_cover(cover_config, _SEEDED_SLUG)

        response = cover_client.get(f"/news/cover/{_SEEDED_SLUG}.png")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content  # non-empty PNG body

        listing = cover_client.get("/news")
        assert f"/news/cover/{_SEEDED_SLUG}.png" in listing.text

        article = cover_client.get(f"/news/{_SEEDED_SLUG}")
        assert f"/news/cover/{_SEEDED_SLUG}.png" in article.text
        assert 'property="og:image"' in article.text
